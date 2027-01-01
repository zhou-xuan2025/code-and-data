"""Separate transductive co-listener experiment. Cache aggregate affinities only in package, no user histories."""
import pandas as pd,numpy as np,json,hashlib,sys,time
from pathlib import Path
from scipy.sparse import coo_matrix
from sklearn.preprocessing import normalize
from freeze import root,out,digest
cache=root/'round3/cache'
raw=cache/'userid_trackid_count.tsv.bz2'
if '--wait' in sys.argv:
 for _ in range(180):
  if raw.exists():break
  time.sleep(5)
spec=next(f for f in json.loads((root/'work/onion.json').read_text(encoding='utf8'))['files'] if f['key']==raw.name)
assert raw.stat().st_size==spec['size'] and hashlib.file_digest(raw.open('rb'),'md5').hexdigest()==spec['checksum'][4:]
t=pd.read_csv(root/'verification/new_onion/tracks.csv',keep_default_na=False)
parts=[t.track_id[t.split==s].tolist() for s in ['val','test']]
index=pd.Index(parts[0]+parts[1])
u=[];i=[];v=[];n=0
for frame in pd.read_csv(raw,sep='\t',keep_default_na=False,chunksize=500000,dtype={'track_id':str,'user_id':np.int32,'count':np.int32}):
 loc=index.get_indexer(frame.track_id)
 mask=loc>=0
 u.append(frame.user_id.values[mask]);i.append(loc[mask].astype(np.int32));v.append(frame['count'].values[mask])
 n+=len(frame)
 if n%5000000==0:print(n,flush=True)
users=np.concatenate(u);counts=np.concatenate(v)
assert min(counts)>0 and min(users)>=0
M=coo_matrix((counts.astype(np.float32),(np.concatenate(i),pd.factorize(users)[0])),shape=(len(index),len(np.unique(users)))).tocsr()
M.sum_duplicates()
meta=dict(file=spec['key'],zenodo_md5=spec['checksum'],sha256=digest(raw),url=spec['links']['self'],rows=n,matched=len(users))
for s,ids,start in [('val',parts[0],0),('test',parts[1],len(parts[0]))]:
 mat=M[start:start+len(ids)].copy()
 meta[s]={'tracks':len(ids),'positive_profile':int((mat.getnnz(axis=1)>0).sum()),'pairs':int(mat.nnz)}
 mat.data=np.log1p(mat.data)
 size=mat.getnnz(axis=0)
 mat=normalize(mat.multiply(1/np.sqrt(size.clip(min=1))).astype(np.float32).tocsr())
 a=(mat@mat.T).toarray()
 np.fill_diagonal(a,1.)
 print(s,meta[s],flush=True)
 np.savez_compressed(cache/f'listeners_{s}.npz',ids=np.asarray(ids),gram=a)
(out/'onion/listening_coverage.json').write_text(json.dumps(meta,indent=2))
