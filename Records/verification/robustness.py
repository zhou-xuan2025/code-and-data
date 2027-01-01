"""Inference-time perturbations of new compact Onion runs only."""
from pathlib import Path
import torch,numpy as np,pandas as pd,json,sys,time
from metrics import truth,evaluation
from onion import Compact
root=Path(sys.argv[1] if len(sys.argv)>1 else 'work')
out=Path(__file__).resolve().parent/'new_onion'
torch.set_num_threads(4)
table=pd.read_csv(out/'tracks.csv')
data=np.load(root/'inputs.npz')
assert list(data['ids'])==list(table.track_id)
test=np.flatnonzero(table.split=='test')
x=[torch.from_numpy(data['x'+str(i)][test]) for i in range(3)]
ids=data['ids'][test]
rel=truth(table.tags_json.iloc[test].apply(json.loads).tolist())
res=[]
with torch.no_grad():
 for seed in [42,123,456,789,1011]:
  p=out/f'seed_{seed}'
  net=Compact();net.load_state_dict(torch.load(p/'best.pt',weights_only=True)['net']);net.eval()
  batch=[v[:128] for v in x]
  for _ in range(10):net(batch)
  times=[]
  for _ in range(100):
   start=time.perf_counter_ns();net(batch);times.append((time.perf_counter_ns()-start)/1e6)
  pd.DataFrame({'cpu_forward_ms_per_128':times}).to_csv(p/'cpu_timing.csv',index=False)
  for mode in ['full','drop_audio','drop_text','drop_video','random_p0.2','noise_sd0.3']:
   torch.manual_seed(seed)
   output=[]
   for j in np.array_split(np.arange(len(test)),(len(test)+255)//256):
    v,tok=net.encode([a[j] for a in x])
    t=torch.stack(tok,1)
    if mode.startswith('drop'):
     t[:,['drop_audio','drop_text','drop_video'].index(mode)]=0
    if mode.startswith('random'):t*=torch.rand(len(t),3,1,1)>=.2
    if mode.startswith('noise'):t+=.3*torch.randn_like(t)
    z,_=net._fuse(t.mean(2),t.unbind(1),torch.ones(len(t),2,dtype=torch.bool))
    output.append(z)
   metrics=evaluation(torch.cat(output),ids,rel)
   if mode=='full':assert metrics==json.loads((p/'metrics.json').read_text())
   res.append(dict(seed=seed,mode=mode,**metrics))
pd.DataFrame(res).to_csv(out/'perturbations.csv',index=False)

