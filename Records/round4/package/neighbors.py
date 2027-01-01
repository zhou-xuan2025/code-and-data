"""Aggregate Last.fm similar-track data only. Do not load any tags into retrieval."""
import fetch_labels as fetch
from freeze import root,out,digest
from concurrent.futures import ThreadPoolExecutor
import zipfile, json,numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
t=pd.read_csv(root/'refinement/msdi/alignment.csv')
ids=set(t.track_id);records={};meta={}
for fold,size in [('test',138366470),('train',1078326185)]:
 base=root/f'round4/cache/lastfm_{fold}'
 base.mkdir(exist_ok=True,parents=True)
 name=f'lastfm_{fold}.zip'
 file=base/name
 fetch.n=size;fetch.base=base
 url=f'http://millionsongdataset.com/sites/default/files/lastfm/{name}'
 fetch.urls=[url,url]
 if not file.exists():
  chunks=list(range((fetch.n+fetch.block-1)//fetch.block))
  with ThreadPoolExecutor(max_workers=7) as pool:
   for j,_ in enumerate(pool.map(fetch.fetch,chunks)):
    if j%40==0:print(fold,j,flush=True)
  with file.open('wb') as f:
   for i in chunks:f.write((base/f'block_{i:03d}').read_bytes())
 assert file.stat().st_size==size
 meta[fold]={'url':url,'sha256':digest(file)}
 with zipfile.ZipFile(file) as z:
  for f in z.namelist():
   k=f.rsplit('/',1)[-1].split('.')[0]
   if k not in ids or not f.endswith('.json'):continue
   entry=json.loads(z.read(f))
   assert k==entry.get('track_id',k) and k not in records
   records[k]=[(u,float(v)) for u,v in entry['similars'] if float(v)>0 and u!=k]
 print(fold,len(records),flush=True)
for part,idx in [('val',t.in_validation),('test',t.split=='test')]:
 keys=t.track_id[idx].to_numpy(str)
 vocab={key:i for i,key in enumerate(keys)}
 r=[];c=[];w=[]
 for i,key in enumerate(keys):
  for word,val in records.get(key,[]):
   r.append(i);c.append(vocab.setdefault(word,len(vocab)));w.append(val)
 mat=csr_matrix((np.array(w,dtype='float32'),(r,c)),shape=(len(keys),len(vocab)))
 direct=mat[:,:len(keys)].toarray()
 direct=np.maximum(direct,direct.T)
 mat.data=mat.data**.33
 b=normalize(mat)
 sim=(b@b.T).toarray()
 np.savez_compressed(out/f'neighborhood_{part}.npz',ids=keys,direct=direct,cosine=sim)
 meta[part+'_features']=dict(positive=int((mat.getnnz(axis=1)>0).sum()),direct_pairs=int((direct>0).sum()//2))
 print(part,meta[part+'_features'],flush=True)
(out/'neighborhood_source.json').write_text(json.dumps(meta,indent=2))
