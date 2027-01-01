"""Exploratory alternative after the compact runs. Select weights only on validation."""
from pathlib import Path
import json,sys,itertools
import numpy as np,pandas as pd,torch
from metrics import evaluation,truth
from collections import Counter
from torch.nn.functional import normalize
torch.set_num_threads(4)
d=Path(__file__).resolve().parent/'new_onion'
base=Path(sys.argv[1] if len(sys.argv)>1 else 'work')
p=d/'exploratory';p.mkdir(exist_ok=True)
t=pd.read_csv(d/'tracks.csv')
data=np.load(base/'inputs.npz')
assert list(data['ids'])==list(t.track_id)
x=[torch.from_numpy(data['x'+str(i)]) for i in range(3)]
train,val,test=[np.flatnonzero(t.split==s) for s in ['train','val','test']]
tags=t.tags_json.apply(json.loads).tolist()
rv=truth([tags[i] for i in val])
# Fixed baseline search on the validation split.
scores=[]
for a in range(5):
 for b in range(5-a):
  weights=[a/4,b/4,(4-a-b)/4]
  z=torch.cat([v[val]*w**.5 for v,w in zip(x,weights)],1)
  scores.append(dict(audio=weights[0],text=weights[1],video=weights[2],val_MAP10=evaluation(z,data['ids'][val],rv)['MAP@10']))
pd.DataFrame(scores).to_csv(p/'weights.csv',index=False)
best=max(scores,key=lambda x:x['val_MAP10'])
print(best,flush=True)
z=torch.cat([v*best[k]**.5 for k,v in zip(['audio','text','video'],x)],1)
# Train multi-output ridge on training labels only. No labels are used at inference.
features=torch.cat(x,1)
counts=Counter(v for i in train for v in tags[i])
vocab=sorted(counts,key=lambda k:(-counts[k],k))[:256]
cols={k:i for i,k in enumerate(vocab)}
Y=torch.zeros((len(train),len(cols)))
for i,j in enumerate(train):
 for k in tags[j]:
  if k in cols:Y[i,cols[k]]=1
mu=features[train].mean(0)
features-=mu
X=features[train]
Y-=Y.mean(0)
G=X.T@X
B=X.T@Y
runs=[];models={}
for reg in [1.,10.,100.]:
 W=torch.linalg.solve(G+reg*torch.eye(G.shape[0]),B)
 models[reg]=W
 pred=normalize(features[val]@W,dim=1)
 for fraction in [.25,.5,.75,1.]:
  embedding=torch.cat([z[val]*(1-fraction)**.5,pred*fraction**.5],1)
  score=evaluation(embedding,data['ids'][val],rv)['MAP@10']
  runs.append(dict(lambda_ridge=reg,ridge_share=fraction,val_MAP10=score))
pd.DataFrame(runs).to_csv(p/'ridge.csv',index=False)
sel=max(runs,key=lambda r:r['val_MAP10'])
print(sel,flush=True)
cfg=dict(weights=best,ridge=sel,vocab=vocab)
(p/'config.json').write_text(json.dumps(cfg,indent=2))
W=models[sel['lambda_ridge']]
torch.save(dict(mu=mu,W=W),p/'ridge.pt')
check=torch.load(p/'ridge.pt',weights_only=True)
f=sel['ridge_share']
pred=normalize(features[test]@check['W'],dim=1)
emb=torch.cat([z[test]*(1-f)**.5,pred*f**.5],1)
rt=truth([tags[i] for i in test])
for name,vec in [('weighted',z[test]),('ridge_mix',emb)]:
 metrics=evaluation(vec,data['ids'][test],rt,p/name)
 np.savez_compressed(p/name/'test_embeddings.npz',track_ids=data['ids'][test],embeddings=vec.numpy())
 print(name,metrics,flush=True)
