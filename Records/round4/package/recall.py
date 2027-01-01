"""Recall-only search. Label definitions, splits, self-exclusion and gallery are fixed before tuning."""
import pandas as pd,numpy as np,torch,json,sys
from torch.nn.functional import normalize
from prepare import root,out,t,seeds,ix,tags,folder
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
torch.set_num_threads(4)
def relevance(mode,part):
 z=tags(mode,ix[part])
 voc={k:i for i,k in enumerate(sorted({v for r in z for v in r}))}
 bits=np.zeros((len(z),len(voc)),dtype=np.int16)
 for i,r in enumerate(z):
  assert len(r)==len(set(r)) and r
  for k in r:bits[i,voc[k]]=1
 s=csr_matrix(bits)
 n=bits.sum(1)
 a=np.array([r[0] for r in z])
 rel=(a[:,None]==a)&(3*(s@s.T).toarray()>=n[:,None]+n)
 np.fill_diagonal(rel,False)
 return torch.tensor(rel)
def gram(x):
 z=normalize(x)
 return z@z.T
def expand(S,k):
 a=S.clone();a.fill_diagonal_(-torch.inf)
 vals,idx=a.topk(k,dim=1)
 w=torch.zeros_like(a).scatter_(1,idx,(vals*6).softmax(1))
 w=.5*w+.5*torch.eye(len(w))
 h=(w@S)@w.T
 scale=h.diag().clamp_min(1e-7).rsqrt()
 return h*scale[:,None]*scale
def build(mode,part,seed=None):
 d=torch.load(out/'blocks.pt',weights_only=True)
 assert d['ids']==t.track_id.iloc[np.r_[ix['val'],ix['test']]].tolist()
 cut=len(ix['val'])
 sl=slice(0,cut) if part=='val' else slice(cut,None)
 a,l,v=[b[sl] for b in d['x']]
 q=dict(audio=gram(a),text=gram(l),cover=gram(v))
 p=slice(0,15) if mode=='fixed' else slice(15,None)
 ra,rl,rv,rg=[m[sl,p] for m in d['preds']]
 r=ra+rl+rv
 q['ridge']=gram(r)
 q['rare']=gram(r/d['prior'][p].clamp_min(.002).sqrt())
 feat=.25*q['audio']+.5*q['text']+.25*q['cover']
 q['raw']=feat
 used=seeds if seed is None else [seed]
 q['hidden']=sum(gram(d[s][0][sl]) for s in used)/len(used)
 q['baseline']=.75*feat+.25*q['hidden']
 q['post']=sum(gram((d[s][1][sl]/1.5).softmax(1)/d['prior'][:15].sqrt()) for s in used)/len(used)
 q['local']=expand(.5*feat+.5*q['hidden'],5)
 q['local_raw']=expand(feat,3)
 limited=list(q)
 f=t.iloc[ix[part]]
 for key,col in [('artist','artist_id'),('album','album_index')]:
  ids=f[col].to_numpy()
  q[key]=torch.tensor(ids[:,None]==ids,dtype=torch.float32)
 release=np.load(out/f'listen_{part}.npz')
 np.testing.assert_array_equal(release['ids'],f.track_id.to_numpy(str))
 q['listen']=torch.tensor(release['gram'])
 q['listen_sqrt']=q['listen'].clamp_min(0).sqrt()
 q['aa']=gram(d['artist_genres'][sl])
 q['artist_pred']=gram(r+rg)
 agg=normalize(q['artist'],p=1)
 q['artist_content']=gram(agg@r)
 k=agg@q['listen']@agg.T
 sd=k.diag().clamp_min(1e-7).rsqrt()
 q['artist_listen']=k*sd[:,None]*sd
 q['artist_mix']=.6*q['artist']+.15*q['album']+.25*q['baseline']
 q['aux_mix']=.25*q['artist']+.1*q['album']+.25*q['baseline']+.32*q['listen_sqrt']+.08*q['aa']
 from context import add
 return add(q,part),limited
def combine(q,w):
 score=sum(q[k]*v for k,v in w.items())
 score.fill_diagonal_(-torch.inf)
 return score
def stats(rel):
 count=rel.sum(1).numpy()
 return dict(queries=len(count),empty=int(sum(count==0)),mean=float(count.mean()),median=float(np.median(count)),max=int(count.max()),ceiling=float(np.mean(np.minimum(count,10)/count.clip(1))))
def tune(mode):
 rel=relevance(mode,'val');den=rel.sum(1).clamp_min(1).double()
 def val(s):
  s=s.clone();s.fill_diagonal_(-torch.inf)
  ix=s.topk(10,dim=1).indices
  return (rel.gather(1,ix).sum(1)/den).mean().item()
 q,content=build(mode,'val')
 print(mode,'validation',stats(rel),flush=True)
 weights={'baseline':1.}
 runs={}
 history=[]
 first=list(q)[:list(q).index('direct')]
 for branch,components in [('content',content),('expanded',first),('catalog',list(q))]:
  for step,fraction in enumerate([.8,.55,.35,.22,.13,.08,.04,.02]):
   current=combine(q,weights);best=val(current);pick=None
   for k in components:
    trial=val(current*(1-fraction)+fraction*q[k])
    history.append(dict(branch=branch,step=step,component=k,share=fraction,validation_R10=trial))
    if trial>best:best=trial;pick=k
   if pick:
    weights={k:v*(1-fraction) for k,v in weights.items()}
    weights[pick]=weights.get(pick,0)+fraction
   print(mode,branch,step,pick,round(best,7),flush=True)
  runs[branch]=dict(weights=dict(weights),validation_R10=val(combine(q,weights)))
 pd.DataFrame(history).to_csv(out/f'{mode}_search.csv',index=False)
 return runs
def test(mode,verify):
 cfg=json.loads((out/'selection.json').read_text())[mode]
 runs={'baseline':{'weights':{'baseline':1.}},**cfg}
 rel=relevance(mode,'test')
 ids=t.track_id.iloc[ix['test']].to_numpy(str)
 print(mode,'test',stats(rel),flush=True)
 records=[]
 for s in seeds:
  q,_=build(mode,'test',s)
  for name,r in runs.items():
   d=out/mode/name/f'seed_{s}'
   sc=combine(q,r['weights']).numpy()
   rank=np.argsort(-sc,axis=1,kind='stable')[:,:10].copy()
   if name=='baseline':
    old=np.load(folder/'mix'/f'seed_{s}'/'ranking.npz')
    np.testing.assert_array_equal(old['track_ids'],ids)
    prior=old['indices'][:,:10]
    np.testing.assert_allclose(np.take_along_axis(sc,prior,1),np.take_along_axis(sc,rank,1),atol=1e-5)
    rank=prior
   score=np.take_along_axis(sc,rank,1)
   hits=np.take_along_axis(rel.numpy(),rank,1)
   n=rel.numpy().sum(axis=1)
   rec=hits.sum(1)/n.clip(1)
   df=pd.DataFrame(dict(track_id=ids,relevant=n.astype(np.int64),hits=hits.sum(1,dtype=np.int64),R10=rec))
   if verify:
    f=np.load(d/'top10.npz')
    np.testing.assert_array_equal(f['ids'],ids)
    np.testing.assert_array_equal(f['indices'],rank)
    np.testing.assert_array_equal(f['hits'],hits)
    np.testing.assert_allclose(f['score'],score,atol=1e-6)
    pd.testing.assert_frame_equal(pd.read_csv(d/'queries.csv'),df)
   else:
    d.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(d/'top10.npz',ids=ids,indices=rank,hits=hits,score=score)
    df.to_csv(d/'queries.csv',index=False)
   if name=='baseline' and mode=='fixed':
    np.testing.assert_allclose(pd.read_csv(folder/'mix'/f'seed_{s}'/'queries.csv')['R@10'],rec,atol=1e-12)
   records.append(dict(mode=mode,branch=name,seed=s,R10=rec.mean(),**stats(rel)))
  print(mode,s,[round(r['R10'],6) for r in records[-4:]],flush=True)
  del q
 return records
if __name__=='__main__':
 with threadpool_limits(limits=4):
  if '--select' in sys.argv:
   cfg={k:tune(k) for k in ['fixed','supplementary']}
   (out/'selection.json').write_text(json.dumps(cfg,indent=2))
  else:
   verify='--verify' in sys.argv
   df=pd.DataFrame(test('fixed',verify)+test('supplementary',verify))
   if verify:pd.testing.assert_frame_equal(df,pd.read_csv(out/'seeds.csv'))
   else:df.to_csv(out/'seeds.csv',index=False)
   print(df.groupby(['mode','branch']).R10.agg(['mean','std']))


