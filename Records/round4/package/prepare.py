"""Reconstruct frozen encoders, and add training-only ridge predictors for each label protocol."""
import torch,json,pandas as pd,numpy as np,sys
from torch.nn.functional import normalize
from freeze import root,out,digest
sys.path.insert(0,str(root/'refinement'))
from model import Fusion
from collections import Counter
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
seeds=[42,123,456,789,1011]
folder=root/'refinement/msdi'
t=pd.read_csv(folder/'alignment.csv')
tr=np.flatnonzero(t.in_fit)
ix={'val':np.flatnonzero(t.in_validation),'test':np.flatnonzero(t.split=='test')}
assert t.track_id.is_unique and t.groupby('artist_id').split.nunique().max()==1
annotation=pd.read_csv(out/'supplementary_annotations.csv')
assert annotation.public_track_id.equals(t.track_id)
def tags(mode,idx):
 return (t.cd2_genres if mode=='fixed' else annotation.effective_tags).iloc[idx].map(json.loads).tolist()
@torch.no_grad()
def main():
 verify='--verify' in sys.argv
 d=torch.load(root/'work/ref_msdi.pt',weights_only=True)
 assert d['ids']==t.track_id.tolist() and d['tr']==tr.tolist()
 x=d['inputs']
 idx=np.r_[ix['val'],ix['test']]
 data={'ids':t.track_id.iloc[idx].tolist(),'x':[a[idx] for a in x]}
 a=pd.read_csv(out/'auxiliary_artist.csv',keep_default_na=False).set_index('artist_id')
 voc=(out/'genre_vocabulary.txt').read_text(encoding='utf8').splitlines()
 v={s:i for i,s in enumerate(voc)}
 aux=torch.zeros(len(t),len(v))
 for i,s in enumerate(t.artist_id):
  for word in json.loads(a.loc[s,'artist_genres']):aux[i,v[word]]=1
 data['artist_genres']=normalize(aux[idx])
 y=[];cols=[]
 for name in ['fixed','supplementary']:
  labels=tags(name,tr)
  counts=Counter(s for z in labels for s in z)
  names=sorted(counts,key=lambda k:(-counts[k],k))[:256]
  cols.append(names)
  target=torch.zeros(len(tr),len(names))
  col={k:j for j,k in enumerate(names)}
  for i,z in enumerate(labels):
   for j,k in enumerate(z):
    if k in col:target[i,col[k]]=1 if j==0 else .5
  y.append(target)
 Y=torch.cat(y,1)
 data['names']=cols;data['prior']=Y.mean(0)
 Y=Y-Y.mean(0)
 preds=[]
 weights={}
 for key,block in zip(['audio','text','cover','artist'],x+[normalize(aux)]):
  X=block[tr];mu=X.mean(0);X=X-mu
  g=X.T@X
  W=torch.cholesky_solve(X.T@Y,torch.linalg.cholesky(g+3*torch.eye(g.size(0))))
  preds.append((block[idx]-mu)@W)
  weights[key]=(mu,W)
  print(key,flush=True)
 data['preds']=preds
 if not verify:torch.save(weights,out/'ridge.pt')
 else:
  saved=torch.load(out/'ridge.pt',weights_only=True)
  for key in weights:torch.testing.assert_close(weights[key],saved[key])
 for s in seeds:
  p=folder/f'seed_{s}'
  state=torch.load(p/'best.pt',weights_only=True)
  config=json.loads((p/'config.json').read_text())
  assert state['representation']=='hidden' and config['vocabulary']==cols[0]
  net=Fusion(config['dims'],len(cols[0]));net.load_state_dict(state['net']);net.eval()
  emb=[];log=[]
  for i in ix.values():
   batches=[net([a[j] for a in x]) for j in np.array_split(i,(len(i)+255)//256)]
   emb.append(torch.cat([b[2] for b in batches]));log.append(torch.cat([b[0] for b in batches]))
  old=np.load(p/'test_embeddings.npz')
  np.testing.assert_array_equal(old['track_ids'],t.track_id.iloc[ix['test']].to_numpy(str))
  np.testing.assert_allclose(old['embeddings'],emb[-1].numpy(),atol=1e-6)
  data[s]=(normalize(torch.cat(emb)),torch.cat(log))
  print('reload',s,flush=True)
 f=out/'blocks.pt'
 if verify:
  old=torch.load(f,weights_only=True)
  torch.testing.assert_close({k:v for k,v in data.items() if k not in ['ids','names']},{k:v for k,v in old.items() if k not in ['ids','names']})
  assert old['ids']==data['ids'] and old['names']==data['names']
 else:torch.save(data,f)
if __name__=='__main__':main()
