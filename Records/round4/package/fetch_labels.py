"""Download the two official MSD mirrors in bounded ranges, validate the SQLite payload."""
from freeze import root,out,digest
import requests,concurrent.futures,time,sqlite3,json
base=root/'round4/cache'
base.mkdir(exist_ok=True,parents=True)
urls=['http://labrosa.ee.columbia.edu/~dpwe/tmp/lastfm_tags.db','http://millionsongdataset.com/sites/default/files/lastfm/lastfm_tags.db']
n=594083840
block=4*1024**2
dest=base/'tags.db'
def fetch(i):
 l=i*block;r=min(n,l+block)-1
 f=base/f'block_{i:03d}'
 if f.exists() and f.stat().st_size==r-l+1:return
 for retry in range(5):
  try:
   res=requests.get(urls[(i+retry)%2],headers={'Range':f'bytes={l}-{r}'},timeout=(10,35))
   assert res.status_code==206 and res.headers['Content-Range']==f'bytes {l}-{r}/{n}' and len(res.content)==r-l+1
   f.write_bytes(res.content);return
  except Exception as e:
   print(i,retry,str(e)[:100],flush=True);time.sleep(2)
 raise RuntimeError(i)
if __name__=='__main__':
 chunks=list(range((n+block-1)//block))
 if not dest.exists():
  start=time.time()
  with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
   for j,_ in enumerate(pool.map(fetch,chunks)):
    if j%10==0:print(j,round(time.time()-start,2),flush=True)
  with dest.open('wb') as f:
   for i in chunks:f.write((base/f'block_{i:03d}').read_bytes())
 assert dest.stat().st_size==n
 con=sqlite3.connect(dest.as_uri()+'?mode=ro',uri=True)
 print(con.execute('select sql from sqlite_master').fetchall(),flush=True)
 assert con.execute('pragma integrity_check').fetchall()==[('ok',)]
 print('integrity passed',digest(dest))
 (out/'source.json').write_text(json.dumps(dict(urls=urls,bytes=n,sha256=digest(dest),source='http://millionsongdataset.com/lastfm/',integrity='ok'),indent=2))
