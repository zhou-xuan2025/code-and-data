"""Extract features in bounded memory. Does not read legacy labels."""
from pathlib import Path
import bz2,sys,csv,numpy as np, hashlib,json,time
root=Path(sys.argv[1] if len(sys.argv)>1 else 'work')
out=Path(__file__).resolve().parent
with (out/'provenance/onion_aa.csv').open(encoding='utf8') as f:
 rows={r['track_id']:r for r in csv.DictReader(f) if r['artist_mbid'] and r['album_mbid'] and int(r['normalized_tags'])>=5}
ids=sorted(rows)
idx={k:i for i,k in enumerate(ids)}
for name,dim in [('ivec256',100),('lyrics_tf-idf',1000),('resnet',4096)]:
 fn='id_'+name+'.tsv.bz2'
 cache=root/(name+'.npz')
 if cache.exists():continue
 p=root/fn
 if not p.exists():
  print('Pending',fn,flush=True);continue
 expected=next(f['checksum'][4:] for f in json.loads((root/'onion.json').read_text(encoding='utf8'))['files'] if f['key']==fn)
 assert hashlib.file_digest(p.open('rb'),'md5').hexdigest()==expected
 arr=np.zeros((len(ids),dim),np.float32)
 found=np.zeros(len(ids),bool)
 with bz2.open(p,'rb') as f:
  assert len(next(f).split(b'\t'))==dim+1
  for i,l in enumerate(f):
   tid,s=l.split(b'\t',1)
   j=idx.get(tid.decode())
   if j is None or found[j]:continue
   x=np.fromstring(s,dtype=np.float32,sep='\t')
   if len(x)!=dim: raise ValueError(tid)
   if np.isfinite(x).all() and np.linalg.norm(x)>0:
    arr[j]=x
    found[j]=True
 print(fn,found.sum(),flush=True)
 np.savez(cache,ids=ids,x=arr,found=found)
if all((root/(k+'.npz')).exists() for k in ['ivec256','lyrics_tf-idf','resnet']):
 import pandas as pd
 data=[np.load(root/(k+'.npz')) for k in ['ivec256','lyrics_tf-idf','resnet']]
 assert all(list(d['ids'])==ids for d in data)
 keep=np.logical_and.reduce([d['found'] for d in data])
 tab=pd.DataFrame([rows[tid] for tid in ids])[['track_id','artist_mbid','album_mbid','top_tags_json']]
 for name,d in zip(['audio','text','video'],data):tab[name+'_valid']=d['found']
 t=tab.loc[keep].copy()
 artists=sorted(set(t.artist_mbid),key=lambda a:hashlib.sha256(('split42/'+a).encode()).digest())
 splits={a:('train' if i<int(.8*len(artists)) else 'val' if i<int(.9*len(artists)) else 'test') for i,a in enumerate(artists)}
 t['split']=t.artist_mbid.map(splits)
 dest=out/'new_onion'
 dest.mkdir(exist_ok=True)
 tab['split']=t['split']
 tab.to_csv(dest/'alignment.csv',index=False)
 t[['artist_mbid','split']].drop_duplicates().to_csv(dest/'artists.csv',index=False)
 t=t[['track_id','artist_mbid','album_mbid','top_tags_json','split']].rename(columns={'artist_mbid':'artist_id','top_tags_json':'tags_json'})
 t.to_csv(dest/'tracks.csv',index=False)
 print(t.groupby('split').agg({'artist_id':'nunique','track_id':'size'}))
 train=t.split.values=='train'
 # Compact video descriptors by averaging adjacent channel groups in max and mean halves.
 inputs={}
 for i,d in enumerate(data):
  x=d['x'][keep]
  if i==2:x=x.reshape(len(t),512,8).mean(-1)
  mu=x[train].mean(0); sd=x[train].std(0).clip(1e-5)
  x=np.clip((x-mu)/sd,-5,5)
  inputs['x'+str(i)]=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
  inputs['mean'+str(i)]=mu
  inputs['sd'+str(i)]=sd
 np.savez(root/'inputs.npz',ids=t.track_id.values.astype(str),**inputs)
