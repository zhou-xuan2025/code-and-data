"""Onion experiments. Validation objective is the equal-weight mean of MAP, NDCG and P at 10.
No test tag is accessed during search. All validation choices are serialized before test scoring.
"""
import sys,json,math,torch,pandas as pd,numpy as np
from content_features import t,va,te,folder,cache,seeds,normalize,root
from metrics import truth,summarize
from scipy.sparse import csr_matrix
torch.set_num_threads(4)
def dump(path,obj):path.write_text(json.dumps(obj,indent=2),encoding='utf8')
def truth_at(part):
 return truth([json.loads(s) for s in t.tags_json.iloc[part]])
def validate(sim,rel):
 idx=sim.clone();idx.fill_diagonal_(-torch.inf)
 rank=idx.topk(10,dim=1).indices.numpy()
 h=np.take_along_axis(rel,rank,1);cnt=rel.sum(1)
 k=np.arange(1,11);w=1/np.log2(k+1)
 a=((h.cumsum(1)*h/k).sum(1)/cnt.clip(1,10)).mean()
 b=((h*w).sum(1)/((cnt[:,None]>=k)*w).sum(1).clip(min=1)).mean()
 c=h.mean()
 return dict(map=float(a),ndcg=float(b),precision=float(c),objective=float((a+b+c)/3))
def measure(sim,rel,ids,p):
 # Stable ascending row index for cosine ties. Use the same evaluation convention as the previous round.
 p.mkdir(exist_ok=True,parents=True)
 sim=sim.numpy().copy();np.fill_diagonal(sim,-np.inf)
 r=np.argsort(-sim,axis=1,kind='stable')[:,:20].copy()
 scores=np.take_along_axis(sim,r,axis=1)
 h=np.take_along_axis(rel,r,1);cnt=rel.sum(1)
 k=np.arange(1,21);w=1/np.log2(k+1)
 prec=h.cumsum(1)/k;rec=h.cumsum(1)/cnt[:,None].clip(min=1)
 nd=(h*w).cumsum(1)/((cnt[:,None]>=k)*w).cumsum(1).clip(min=1)
 vals={'AP@10':(prec[:,:10]*h[:,:10]).sum(1)/cnt.clip(1,10)}
 for K in [5,10,20]:
  for prefix,x in [('NDCG',nd),('P',prec),('R',rec)]:vals[f'{prefix}@{K}']=x[:,K-1]
 metrics={('MAP@10' if key=='AP@10' else key):float(x.mean()) for key,x in vals.items()}
 metrics.update(queries=len(ids),zero=int((cnt==0).sum()))
 np.savez_compressed(p/'ranking.npz',track_ids=ids,indices=r.astype('int32'),cosine=scores,hits=h)
 pd.DataFrame(dict(track_id=ids,relevant=cnt,**vals)).to_csv(p/'queries.csv',index=False)
 pd.DataFrame(dict(k=k,ndcg=nd.mean(0))).to_csv(p/'ndcg.csv',index=False)
 dump(p/'metrics.json',metrics)
 return metrics
def gram(x):
 v=normalize(x);return v@v.T
def getdata(part):
 d=torch.load(cache/'content.pt',weights_only=True)
 assert d['ids']==t.track_id.iloc[np.r_[va,te]].tolist()
 ix=slice(None,len(va)) if part=='val' else slice(len(va),None)
 v={k:a[ix] for k,a in d['views'].items()}
 hidden={s:d['hidden'][s][ix] for s in seeds}
 v['pred_all']=sum(v[k] for k in v if k.startswith('pred_'))
 v['pred_sound']=sum(v['pred_'+k] for k in ['ivec','mfccbow','chroma','timbre'])
 v['pred_video']=v['pred_frame_mean']+v['pred_frame_max']
 return v,hidden
def normalize_weights(weights):
 return {k:v/sum(weights.values()) for k,v in weights.items() if v>0}
def make_content(views,hidden,weights):
 return torch.cat([normalize(hidden if k=='hidden' else views[k])*math.sqrt(f) for k,f in weights.items()],1)
def content_search():
 rv=truth_at(va)
 v,h=getdata('val')
 components=['ivec','timbre','chroma','mfccbow','lyrics','frame_max','frame_mean','pred_sound','pred_video','pred_all','pred_lyrics','hidden']
 sims={k:gram(v[k]) for k in components if k!='hidden'}
 sims['hidden']=sum(gram(z) for z in h.values())/len(h)
 weights={'ivec':.09375,'timbre':.09375,'chroma':.09375,'mfccbow':.09375,'frame_max':.1875,'frame_mean':.1875,'hidden':.25}
 current=sum(sims[k]*a for k,a in weights.items())
 history=[dict(step=0,component='previous',share=1.,**validate(current,rv))]
 for step,amount in enumerate([.45,.3,.2,.15,.1,.07,.04,.02],1):
  best=validate(current,rv)['objective'];winner=None
  for key in components:
   scores=validate(current.lerp(sims[key],amount),rv)
   history.append(dict(step=step,component=key,share=amount,**scores))
   if scores['objective']>best:
    best=scores['objective'];winner=key
  if winner is not None:
   current=current.lerp(sims[winner],amount)
   weights={k:w*(1-amount) for k,w in weights.items()}
   weights[winner]=weights.get(winner,0)+amount
  print(step,winner,best,flush=True)
 pd.DataFrame(history).to_csv(folder/'feature_search.csv',index=False)
 return normalize_weights(weights)
def extras(part,with_listening=False):
 idx=va if part=='val' else te
 mats={}
 for name,col in [('artist','artist_id'),('album','album_mbid')]:
  keys=t[col].iloc[idx].to_numpy();assert all(keys)
  mats[name]=torch.from_numpy((keys[:,None]==keys).astype('float32'))
 if with_listening:
  a=np.load(cache/f'listeners_{part}.npz')
  assert a['ids'].tolist()==t.track_id.iloc[idx].tolist()
  mats['listening']=torch.from_numpy(a['gram'])
 return mats
def add_signals(sim,mats,recipe):
 return (sim+sum(mats[k]*v for k,v in recipe.items()))/(1+sum(recipe.values()))
def search_signals(base,mats,rv,mode):
 if mode=='metadata':
  recipes=[dict(artist=a,album=b) for a in [0,.05,.1,.2,.4,.6,1.] for b in [0,.05,.15,.3,.6]]
 else:
  recipes=[dict(listening=l) for l in [0,.1,.25,.5,1.,1.5,2.,3.,5.,10.]]
  previous=json.loads((folder/'selection.json').read_text())['metadata']
  recipes.extend([dict(artist=previous['artist']*a,album=previous['album']*a,listening=l) for a in [.5,1,2,4] for l in [.25,.5,1.,2.,4.,8.]])
 rows=[]
 for recipe in recipes:
  s=add_signals(base,mats,recipe)
  rows.append(dict(recipe=recipe,**validate(s,rv)))
 dump(folder/(mode+'_search.json'),rows)
 return max(rows,key=lambda r:r['objective'])['recipe']
def main():
 more='--listening' in sys.argv
 if not more:weights=content_search()
 else:weights=json.loads((folder/'selection.json').read_text())['content']
 v,h=getdata('val')
 base=sum(gram(make_content(v,z,weights)) for z in h.values())/len(h)
 recipe=search_signals(base,extras('val',more),truth_at(va),'listening' if more else 'metadata')
 print('Selection',weights,recipe,flush=True)
 if more:
  dump(folder/'selection_listening.json',dict(content=weights,listening_auxiliary=recipe))
  branches={'listening_auxiliary':recipe}
 else:
  dump(folder/'selection.json',dict(content=weights,metadata=recipe))
  branches={'content':{},'metadata':recipe}
 del v,h,base
 v,h=getdata('test');mats=extras('test',more)
 ids=t.track_id.iloc[te].to_numpy(dtype=str);rt=truth_at(te)
 if not more:
  # Store the shared non-neural block only once.
  raw=make_content(v,None,{k:a for k,a in weights.items() if k!='hidden'})
  np.savez_compressed(folder/'content_blocks.npz',track_ids=ids,raw=raw.numpy(),**{f'seed_{s}':normalize(z).numpy() for s,z in h.items()})
  t.iloc[te][['track_id','artist_id','album_mbid','tags_json']].to_csv(folder/'fixed_test.csv',index=False)
 else:np.savez_compressed(folder/'listener_gram.npz',track_ids=ids,gram=mats['listening'].numpy())
 results={key:[] for key in branches}
 for seed in seeds:
  sim=gram(make_content(v,h[seed],weights))
  for key,params in branches.items():
   p=folder/key
   metrics=measure(add_signals(sim,mats,params),rt,ids,p/f'seed_{seed}')
   print(key,seed,metrics['MAP@10'],metrics['NDCG@10'],metrics['P@10'],flush=True)
   results[key].append(dict(seed=seed,**metrics))
   summarize(p,results[key])
if __name__=='__main__':main()
