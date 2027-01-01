"""Auxiliary catalog context. Exclude the full MSD-I pool and same songs, releases or titles."""
import fetch_labels as fetch
from freeze import root,out,digest
from concurrent.futures import ThreadPoolExecutor
import json,sqlite3,numpy as np,pandas as pd, unicodedata
from annotations import normal
from sklearn.preprocessing import normalize
base=root/'round4/cache/catalog'
base.mkdir(exist_ok=True,parents=True)
file=base/'track_metadata.db'
fetch.n=746180608;fetch.base=base
url='http://millionsongdataset.com/sites/default/files/AdditionalFiles/track_metadata.db'
fetch.urls=[url,url]
if not file.exists():
 chunks=list(range((fetch.n+fetch.block-1)//fetch.block))
 with ThreadPoolExecutor(max_workers=5) as pool:
  for j,_ in enumerate(pool.map(fetch.fetch,chunks)):
   if j%40==0:print(j,flush=True)
 with file.open('wb') as f:
  for i in chunks:f.write((base/f'block_{i:03d}').read_bytes())
assert file.stat().st_size==fetch.n
con=sqlite3.connect(file.as_uri()+'?mode=ro',uri=True)
print(con.execute('pragma table_info(songs)').fetchall(),flush=True)
def clean(s):
 return ''.join(c for c in unicodedata.normalize('NFKC',s or '').casefold().split('(')[0].split('[')[0] if c.isalnum())
t=pd.read_csv(root/'refinement/msdi/alignment.csv')
full=set(pd.read_csv(root/'work/MSD-I_dataset.tsv',sep='\t').msd_track_id)
artists=set(t.artist_id)
songs=set(t.song_id); titles=set(); releases=set();other=[]
for tid,sid,artist,title,release in con.execute('SELECT track_id,song_id,artist_id,title,release FROM songs'):
 if artist not in artists and tid not in full:continue
 if tid in full or sid in songs:
  songs.add(sid);titles.add(clean(title));releases.add((artist,clean(release)))
 else:other.append((tid,sid,artist,clean(title),clean(release)))
tags=sqlite3.connect((root/'round4/cache/tags.db').as_uri()+'?mode=ro',uri=True)
voc={s:i for i,s in enumerate((out/'genre_vocabulary.txt').read_text(encoding='utf8').splitlines())}
aid={s:i for i,s in enumerate(sorted(artists))}
scores=np.zeros((len(aid),len(voc)),dtype='float32')
refs=[]
for tid,sid,artist,title,release in other:
 if sid in songs or title in titles or not title or not release or (artist,release) in releases:continue
 ls=tags.execute('SELECT g.tag,m.val FROM tids t JOIN tid_tag m ON t.rowid=m.tid JOIN tags g ON g.rowid=m.tag WHERE t.tid=? ORDER BY m.val DESC,g.tag',(tid,))
 raw={}
 for k,v in ls:
  word=normal(k)
  if word in voc and v>0:raw[word]=max(raw.get(word,0),v)
 if not raw:continue
 refs.append((tid,sid,artist))
 for word,val in raw.items():scores[aid[artist],voc[word]]+=val/100
assert not (full&set(row[0] for row in refs)) and not (set(t.song_id)&set(row[1] for row in refs))
pd.DataFrame(refs,columns=['track_id','song_id','artist_id']).to_csv(out/'external_references.csv.gz',index=False)
meta=dict(url=url,sha256=digest(file),external_tracks=len(refs),artists=int((scores.sum(1)>0).sum()),excluded_msd_i=len(full))
print(meta,flush=True)
np.savez_compressed(out/'catalog.npz',artists=np.array(list(aid)),scores=scores)
(out/'catalog_source.json').write_text(json.dumps(meta,indent=2))
