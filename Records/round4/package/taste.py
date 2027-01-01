"""Public Taste Profile plays by exact song ID. No raw listener IDs in the research package."""
import fetch_labels as fetch
from freeze import root,out,digest
import numpy as np,pandas as pd,json,zipfile,re,requests
from scipy.sparse import coo_matrix
from sklearn.preprocessing import normalize
from concurrent.futures import ThreadPoolExecutor
base=root/'round4/cache/taste'
base.mkdir(exist_ok=True,parents=True)
fetch.base=base
fetch.urls=['http://labrosa.ee.columbia.edu/~dpwe/tmp/train_triplets.txt.zip','http://millionsongdataset.com/sites/default/files/challenge/train_triplets.txt.zip']
fetch.n=512137572
file=base/'train_triplets.txt.zip'
if not file.exists():
 chunks=list(range((fetch.n+fetch.block-1)//fetch.block))
 with ThreadPoolExecutor(max_workers=8) as pool:
  for j,_ in enumerate(pool.map(fetch.fetch,chunks)):
   if j%20==0:print(j,flush=True)
 with file.open('wb') as f:
  for i in chunks:f.write((base/f'block_{i:03d}').read_bytes())
assert file.stat().st_size==fetch.n
url='http://millionsongdataset.com/sites/default/files/tasteprofile/sid_mismatches.txt'
bad=base/'sid_mismatches.txt'
if not bad.exists():
 resp=requests.get(url,timeout=60);resp.raise_for_status()
 bad.write_bytes(resp.content)
blocked=set(re.findall(b'<(SO[A-Z0-9]{16}) ',bad.read_bytes()))
print('blocked',len(blocked),flush=True)
assert len(blocked)>10000
df=pd.read_csv(root/'refinement/msdi/alignment.csv')
assert df.song_id.is_unique
idx={s.encode():i for i,s in enumerate(df.song_id) if s.encode() not in blocked}
users=[];songs=[];counts=[]
with zipfile.ZipFile(file) as z, z.open('train_triplets.txt') as fp:
 for n,line in enumerate(fp,1):
  j=idx.get(line[41:59])
  if j is not None:
   assert line[40:41]==line[59:60]==b'\t'
   users.append(line[:40]);songs.append(j);counts.append(int(line[60:]))
  if n%10000000==0:print(n,len(songs),flush=True)
assert n==48373586
uc=pd.factorize(np.array(users,dtype='S40'))[0]
a=coo_matrix((np.log1p(np.array(counts,dtype='float32')),(songs,uc)),shape=(len(df),uc.max()+1)).tocsr()
del users,songs,counts
deg=a.getnnz(axis=0)
b=normalize(a.multiply(1/np.sqrt(deg.clip(min=1))).astype('float32').tocsr())
metadata=dict(urls=fetch.urls,sha256=digest(file),mismatch_url=url,mismatch_sha256=digest(bad),excluded_songs=len(blocked),cohort_excluded=int(df.song_id.str.encode('utf8').isin(blocked).sum()),rows=n)
for name,mask in [('val',df.in_validation),('test',df.split=='test')]:
 i=np.flatnonzero(mask)
 x=b[i]
 m=(x@x.T).toarray()
 metadata[name]=dict(n=len(i),with_users=int((x.getnnz(axis=1)>0).sum()),pairs=int(x.nnz))
 np.savez_compressed(out/f'listen_{name}.npz',ids=df.track_id.iloc[i].to_numpy(str),gram=m)
 print(name,metadata[name],flush=True)
(out/'listening_source.json').write_text(json.dumps(metadata,indent=2))
