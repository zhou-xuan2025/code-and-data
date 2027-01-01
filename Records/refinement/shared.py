import sys,torch,numpy as np,json,pandas as pd,time
from pathlib import Path
from metrics import evaluation,truth,summarize
from torch.nn.functional import normalize
from audit_data import sha,base,root,work,rowid
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
seeds=[42,123,456,789,1011]
verify="--verify" in sys.argv
def dump(p,obj):
 p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
def setup(name):
 out=root/name
 info=json.loads((out/'audit.json').read_text())
 src=base/info['source']
 assert sha(src)==info['sha256']
 df=pd.read_csv(src,keep_default_na=False)
 df=df[df.split!=''].reset_index(drop=True)
 frozen=pd.read_csv(out/'frozen_ids.csv')
 assert frozen.equals(df[frozen.columns])
 return out,df,[np.flatnonzero(df.split==s) for s in ['train','val','test']]
def sanitize(out,t,tr,va,te,keys):
 keep=np.ones(len(t),bool); facts=pd.DataFrame({'track_id':t.track_id.iloc[tr].values})
 for k,hashes in keys.items():
  h=pd.Series(hashes); conflict=h.iloc[tr].isin(h.iloc[np.r_[va,te]]).values
  facts[k+'_duplicate']=conflict
  keep[tr[conflict]]=False
 facts['retained_train']=keep[tr]
 if not verify:facts.to_csv(out/'training_filter.csv',index=False)
 else:assert facts.equals(pd.read_csv(out/'training_filter.csv'))
 return tr[keep[tr]]
def valmap(z,rel):
 # Use exact brute force. Validation uses torch topk with a deterministic CPU tie order.
 x=normalize(z.float()); n=rel.sum(1).clip(1,10); total=0
 for j in range(0,len(x),512):
  s=x[j:j+512]@x.T
  s[:,j:].fill_diagonal_(-torch.inf)
  r=s.topk(10,dim=1).indices.numpy()
  hits=np.take_along_axis(rel[j:j+512],r,axis=1)
  total+=(((hits.cumsum(1)*hits)/np.arange(1,11)).sum(1)/n[j:j+512]).sum()
 return float(total/len(n))
def save_run(p,z,ids,rt,extra=None):
 z=z.detach().cpu().numpy().astype(np.float32)
 if verify:
  a=np.load(p/'test_embeddings.npz')
  assert np.array_equal(ids,a['track_ids'])
  np.testing.assert_allclose(z,a['embeddings'],rtol=1e-5,atol=1e-6)
  for k,v in (extra or {}).items():np.testing.assert_allclose(a[k],v,rtol=1e-5,atol=1e-6)
  met=evaluation(z,ids,rt)
  old=json.loads((p/'metrics.json').read_text())
  assert all(abs(met[k]-old[k])<1e-9 for k in old)
  print(p.name,'reloaded and verified',flush=True)
 else:
  np.savez_compressed(p/'test_embeddings.npz',track_ids=ids,embeddings=z,**(extra or {}))
  met=evaluation(z,ids,rt,p)
 return met
def bench(fn):
 with torch.no_grad():
  for _ in range(10):fn()
  times=[]
  for _ in range(100):
   a=time.perf_counter_ns();fn();times.append((time.perf_counter_ns()-a)/1e6)
 return pd.DataFrame({'ms_per_128_cpu':times})
