"""Two-stage retrieval. Supervised pair training is disjoint by artist from encoder fitting."""
import sys, json, numpy as np, pandas as pd, torch, os, time
from aux_model import t,rows,folder,cache,seeds,normalize
from metrics import truth,summarize
from rank import validate,measure,dump
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
from threadpoolctl import threadpool_limits
torch.set_num_threads(4)
def sim(x):
 x=normalize(x)
 return x@x.T
def ids(p):return t.track_id.iloc[rows[p]].to_numpy(str)
def labels(p):return truth([json.loads(v) for v in t.tags_json.iloc[rows[p]]])
def raw(p,mode,export=False):
 ix=rows[p]
 if p=='test' and not export:
  v=torch.load(folder/'pair_inputs.pt',weights_only=True)
  assert v['ids']==ids(p).tolist()
  if mode=='side':v['listen']=torch.from_numpy(np.load(folder/'listener_gram.npz')['gram'])
 else:
  v=torch.load(cache/f'views_{p}.pt',weights_only=True)
  a=np.load(cache/f'pair_{p}.npz')
  np.testing.assert_array_equal(a['ids'],ids(p))
  v.update(ids=ids(p).tolist(),users=torch.tensor(a['users']).float(),plays=torch.tensor(a['plays']).float())
  if export:
   np.testing.assert_array_equal(a['gram'],np.load(folder/'listener_gram.npz')['gram'])
   torch.save(v,folder/'pair_inputs.pt')
  if mode=='side':v['listen']=torch.from_numpy(a['gram'])
 q={}
 for k,x in zip(['ivec','timbre','chroma','bow','lyrics','vmax','vmean'],v['content']):
  q[k]=sim(x)
 q['raw']=.32*q['ivec']+.08*q['timbre']+.05*q['chroma']+.05*q['bow']+.15*q['lyrics']+.1*q['vmax']+.25*q['vmean']
 extras={}
 if mode=='side':
  for k,b in zip(['artist','album'],[t.artist_id,t.album_mbid]):
   code=torch.tensor(pd.factorize(b.iloc[ix])[0])
   q[k]=(code[:,None]==code).float()
   extras[k+'_size']=q[k].sum(1)
  for k,x in zip(['artist_genre','album_genre','album_tags','bio'],v['aux']):
   q[k]=sim(x)
   extras[k+'_size']=(x!=0).sum(1).float()
  q['listen']=v['listen']
  for k in ['artist','album']:
   W=normalize(q[k],p=1)
   pool=W@q['listen']@W.T
   scale=pool.diag().clamp_min(1e-8).rsqrt()
   q[k+'_audience']=pool*scale[:,None]*scale
   q[k+'_sound']=W@q['raw']@W.T
  for k,x in v['fields'].items():
   if k in ['gender','kind','country']:
    code=torch.tensor(pd.factorize(np.asarray(x))[0])
    q[k]=(code[:,None]==code).float()
   else:extras['album_'+k]=torch.tensor(x).float()
  extras.update(users=v['users'],plays=v['plays'])
  q['prior']=.25*q['artist_genre']+.25*q['album_genre']+.35*q['album_tags']+.15*q['bio']
 return q,extras
def features(mode,p,seed,static):
 q,extras=static
 q=q.copy();extras=extras.copy()
 file=folder/mode/f'seed_{seed}'/'test_embeddings.npz' if p=='test' else cache/f'{mode}_{seed}_{p}.npz'
 a=np.load(file)
 np.testing.assert_array_equal(a['track_ids'],ids(p))
 z=torch.tensor(a['embeddings']);y=torch.tensor(a['probability'])
 q['hidden']=sim(z);q['post']=sim(y);q['mass']=y@y.T
 q['hellinger']=sim(y.sqrt())
 extras.update(strength=y.norm(dim=1),peak=y.max(1).values,energy=z.norm(dim=1))
 q['blend']=.52*q['raw']+.30*q['hidden']+.18*q['post']
 if mode=='side':
  q['blend']=q['blend']+.4*q['prior']+.8*q['listen']+.28*q['artist_audience']+.75*q['artist']+.5*q['album']
 n=len(y)
 choices=torch.zeros(n,n,dtype=torch.bool)
 # Two-stage search starts from the entire non-self gallery. Never use labels to choose candidates.
 for key,k in [('blend',64),('mass',20),('raw',16)]+([('prior',14),('listen',16)] if mode=='side' else []):
  s=q[key].clone();s.fill_diagonal_(-torch.inf)
  vv,ii=s.topk(k,1)
  valid=vv>0 if key in ['listen','prior'] else torch.ones_like(vv,dtype=torch.bool)
  rr=torch.arange(n)[:,None].expand_as(ii)
  choices[rr[valid],ii[valid]]=True
 if mode=='side':choices|=q['artist'].bool()
 choices.fill_diagonal_(False)
 i,j=torch.where(choices)
 feats={k:v[i,j] for k,v in q.items()}
 for k in ['raw','blend','hidden','mass','post']+(['listen','prior'] if mode=='side' else []):
  v=q[k].clone();v.fill_diagonal_(-torch.inf)
  top=v.topk(11,1).values
  extras[k+'_max']=top[:,0]
  extras[k+'_local']=top[:,-1]
  feats[k+'_margin']=feats[k]-top[j,-1]
 for k,x in extras.items():
  feats[k+'_q']=x[i]
  feats[k+'_c']=x[j]
  if k in ['album_year','album_pop','users','plays']:feats[k+'_diff']=(x[i]-x[j]).abs()
 X=torch.stack(list(feats.values()),1).numpy()
 assert np.isfinite(X).all()
 return i.numpy(),j.numpy(),X,list(feats)
def fit(mode):
 xs=[];ys=[]
 for p,seed in zip(['pair0','pair1'],seeds):
  i,j,x,keys=features(mode,p,seed,raw(p,mode))
  xs.append(x);ys.append(labels(p)[i,j])
  print(mode,p,x.shape,ys[-1].mean(),flush=True)
 X=np.vstack(xs);y=np.hstack(ys)
 del xs,ys
 cfg=dict(max_iter=95,learning_rate=.095,max_leaf_nodes=23,min_samples_leaf=120,l2_regularization=3.,early_stopping=False,random_state=2718)
 clf=HistGradientBoostingClassifier(**cfg).fit(X,y)
 d=folder/mode
 dump(d/'pair_config.json',dict(params=cfg,features=keys,train_pairs=len(y),positives=int(y.sum()),encoder_seeds=seeds[:2]))
 nodes=[stage[0].nodes for stage in clf._predictors]
 np.savez(d/'trees.npz',base=clf._baseline_prediction.ravel(),**{f'n{i}':a for i,a in enumerate(nodes)})
 np.testing.assert_allclose(clf.decision_function(X[:5000]),predict(mode,X[:5000],keys),atol=1e-8)
 print(mode,'ranker reloaded',flush=True)
def predict(mode,X,keys):
 d=folder/mode
 cfg=json.loads((d/'pair_config.json').read_text())
 assert keys==cfg['features']
 arrays=np.load(d/'trees.npz',allow_pickle=False)
 raw=np.full(len(X),arrays['base'][0])
 empty=np.zeros((0,8),dtype=np.uint32)
 x=X.astype('float64')
 for i in range(cfg['params']['max_iter']):
  tree=TreePredictor(arrays[f'n{i}'],empty,empty)
  raw+=tree.predict(x,empty,np.zeros(0,dtype=np.uint32),4)
 return raw
def scores(mode,p,seed,static):
 i,j,x,keys=features(mode,p,seed,static)
 s=torch.full((len(rows[p]),)*2,-torch.inf)
 s[i,j]=torch.from_numpy(predict(mode,x,keys)).float()
 assert torch.isfinite(s).sum(1).min()>=64
 return s
def main(mode):
 d=folder/mode
 if '--reuse' not in sys.argv:fit(mode)
 static=raw('val',mode);rv=labels('val')
 records=[]
 for seed in seeds:
  s=scores(mode,'val',seed,static)
  base=static[0]['raw']
  for weight in [0.,.5,1.,2.,4.]:
   records.append(dict(seed=seed,weight=weight,**validate(s+weight*base,rv)))
  print(mode,'val',seed,records[-5],flush=True)
 del static
 hist=pd.DataFrame(records);hist.to_csv(d/'validation.csv',index=False)
 w=float(hist.groupby('weight').objective.mean().idxmax())
 dump(d/'selection.json',dict(raw_weight=w,objective='mean of MAP@10, NDCG@10 and P@10 over all validation seeds'))
 print(mode,'selected',w,flush=True)
 static=raw('test',mode,export=not (folder/'pair_inputs.pt').exists());rt=labels('test')
 results=[]
 for seed in seeds:
  s=scores(mode,'test',seed,static)+w*static[0]['raw']
  path=d/f'seed_{seed}'
  met=measure(s,rt,ids('test'),path)
  with np.load(path/'ranking.npz') as f:arr={('score' if k=='cosine' else k):f[k] for k in f.files}
  np.savez_compressed(path/'ranking.npz',**arr)
  results.append(dict(seed=seed,**met))
  summarize(d,results)
  print(mode,seed,met['MAP@10'],met['NDCG@10'],met['P@10'],flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=4):main(sys.argv[1])



