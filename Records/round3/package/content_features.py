"""Fit only on round-2 training IDs and verify old checkpoints, no evaluation tags used here."""
import torch,numpy as np,pandas as pd,json,sys
from pathlib import Path
from torch.nn.functional import normalize
from freeze import root,out,digest
from model import Fusion
from collections import Counter
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
seeds=[42,123,456,789,1011]
cache=root/'round3/cache'
folder=out/'onion'
folder.mkdir(exist_ok=True)
manifest=root/'verification/new_onion/tracks.csv'
assert digest(manifest)=='b111fec265b9f3a7c1ce01865dca9e03e90f741b6c42a617056bf7ee7dee7fdb'
t=pd.read_csv(manifest,keep_default_na=False)
assert t.track_id.is_unique and t.groupby('artist_id').split.nunique().max()==1
va,te=[np.flatnonzero(t.split==s) for s in ['val','test']]
def prepare():
 verify='--verify' in sys.argv
 d=torch.load(root/'work/ref_onion.pt',weights_only=True)
 assert d['ids']==t.track_id.tolist()
 train=np.array(d['tr'])
 assert set(t.iloc[train].split)=={'train'}
 x=d['inputs'];I=np.r_[va,te]
 tags=[json.loads(k) for k in t.tags_json.iloc[train]]
 counts=Counter(v for ts in tags for v in ts)
 vocab=sorted(counts,key=lambda k:(-counts[k],k))[:512]
 m={v:i for i,v in enumerate(vocab)}
 y=torch.zeros(len(train),len(m))
 for j,ts in enumerate(tags):
  for v in ts:
   if v in m:y[j,m[v]]=1
 y-=y.mean(0)
 # Separate models keep view weights tunable. Sparse and dense channels have different scales.
 raw={'ivec':x[0][:,:100],'timbre':x[0][:,100:204],'chroma':x[0][:,204:704],'mfccbow':x[0][:,704:],'lyrics':x[1],'frame_max':x[2][:,:2048],'frame_mean':x[2][:,2048:]}
 views={};projection_file=folder/'ridge.pt'
 if verify:state=torch.load(projection_file,weights_only=True)
 else:state={'vocab':vocab,'training_rows':len(train)}
 for key,b in raw.items():
  print(key,flush=True)
  views[key]=normalize(b[I])
  if not verify:
   X=normalize(b[train])
   mu=X.mean(0);X-=mu
   G=X.T@X;B=X.T@y
   W=torch.cholesky_solve(B,torch.linalg.cholesky(G+10*torch.eye(G.size(0))))
   state[key]=(mu,W)
  mu,W=state[key]
  views['pred_'+key]=(views[key]-mu)@W
 if not verify:torch.save(state,projection_file)
 seeds_z={}
 source=[]
 for seed in seeds:
  p=root/'refinement/onion'/f'seed_{seed}'
  state=torch.load(p/'best.pt',weights_only=True)
  assert state['representation']=='hidden'
  net=Fusion([a.shape[1] for a in x],512)
  net.load_state_dict(state['net']);net.eval()
  blocks=[]
  with torch.no_grad():
   for idx in [va,te]:
    pieces=[net([a[sl] for a in x])[2] for sl in np.array_split(idx,(len(idx)+255)//256)]
    blocks.append(torch.cat(pieces))
  saved=np.load(p/'test_embeddings.npz')
  np.testing.assert_allclose(saved['embeddings'],blocks[1].numpy(),atol=1e-6)
  assert saved['track_ids'].tolist()==t.track_id.iloc[te].tolist()
  seeds_z[seed]=normalize(torch.cat(blocks))
  source.append({'seed':seed,'path':str((p/'best.pt').relative_to(root).as_posix()),'sha256':digest(p/'best.pt'),'epoch':state['epoch']})
 payload=dict(views=views,hidden=seeds_z,ids=t.track_id.iloc[I].tolist())
 fn=cache/'content.pt'
 if verify:
  old=torch.load(fn,weights_only=True)
  for k in ['views','hidden']:
   for j,v in payload[k].items():torch.testing.assert_close(v,old[k][j])
  print('projection and checkpoint replay passed')
 else:
  torch.save(payload,fn)
  pd.DataFrame(source).to_csv(folder/'checkpoint_sources.csv',index=False)
  print('all five original round-2 model embeddings independently reloaded',flush=True)
if __name__=='__main__':prepare()
