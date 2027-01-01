"""Partial new MSD join. Neither audio availability nor cover availability inferred."""
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
import hashlib,json,csv,sys
import pandas as pd
import numpy as np
from scipy import sparse
root=Path(sys.argv[1] if len(sys.argv)>1 else 'work')
out=Path(__file__).resolve().parent/'new_msd'
out.mkdir(exist_ok=True)
genres={}
with ZipFile(root/'genre.zip') as z:
 for row in z.read('msd_tagtraum_cd2.cls').decode().splitlines():
  if row.startswith('TR'):
   tid,*tags=row.strip().split('\t')
   assert tid not in genres
   genres[tid]=tags
artist=defaultdict(set)
with (root/'unique_artists.txt').open(encoding='utf8') as f:
 for line in f:
  aid,_,_,name=line.rstrip('\r\n').split('<SEP>',3)
  artist[name].add(aid)
assert sum(map(len,artist.values()))==44745
tracks={}
for source in ['train','test']:
 with ZipFile(root/f'mxm_dataset_{source}.txt.zip') as z:
  with z.open(z.namelist()[0]) as f:
   for l in f:
    if not l.startswith(b'TR'):continue
    tid,mxm,bow=l.decode().strip().split(',',2)
    assert tid not in tracks
    tracks[tid]=(source,mxm,bow)
assert len(tracks)==237662
meta={}
unique=root/'unique_tracks.txt'
if not unique.exists():unique=root/'uniq2.txt'
with unique.open(encoding='utf8') as f:
 for i,line in enumerate(f):
  tid,sid,name,_=line.rstrip('\r\n').split('<SEP>',3)
  if tid in tracks:
   matches=artist.get(name,set())
   meta[tid]=(sid,next(iter(matches)) if len(matches)==1 else '',len(matches))
assert i+1==1000000
seen=set(); records=[]
for tid,(source,mxm,_) in tracks.items():
 sid,aid,matches=meta.get(tid,('','',0))
 genre=genres.get(tid,[])
 if not sid:reason='missing_song'
 elif not genre:reason='no_CD2'
 elif not aid:reason='artist_ambiguous' if matches else 'artist_unmatched'
 elif sid in seen:reason='duplicate_song'
 else:reason='retained_partial';seen.add(sid)
 records.append((tid,mxm,source,sid,aid,matches,json.dumps(genre),reason))
df=pd.DataFrame(records,columns='track_id mxm_id mxm_file song_id artist_id_via_name artist_matches cd2_genres status'.split())
kept=df.status=='retained_partial'
artists=sorted(set(df.loc[kept,'artist_id_via_name']),key=lambda a:hashlib.sha256(('split42/'+a).encode()).digest())
splits={a:('train' if i<int(.8*len(artists)) else 'val' if i<int(.9*len(artists)) else 'test') for i,a in enumerate(artists)}
df.loc[kept,'split']=df.loc[kept,'artist_id_via_name'].map(splits)
df.to_csv(out/'alignment.csv',index=False)
t=df.loc[kept].reset_index(drop=True)
t[['artist_id_via_name','split']].drop_duplicates().to_csv(out/'artists.csv',index=False)
assert t.track_id.is_unique and t.song_id.is_unique and t.groupby('artist_id_via_name').split.nunique().max()==1
print(df.status.value_counts(),t.groupby('split').agg({'artist_id_via_name':'nunique','track_id':'size'}),flush=True)
summary={'mxm':len(tracks),'CD2_overlap':len(tracks.keys()&genres.keys()),'status':df.status.value_counts().to_dict(),'split':t.groupby('split').agg({'artist_id_via_name':'nunique','track_id':'size'}).to_dict()}
(out/'counts.json').write_text(json.dumps(summary,indent=2))
ind=[];vals=[];ptr=[0]
for tid in t.track_id:
 for token in tracks[tid][-1].split(','):
  k,v=map(int,token.split(':'))
  ind.append(k-1);vals.append(v)
 ptr.append(len(ind))
x=sparse.csr_matrix((np.array(vals,np.float32),ind,ptr),shape=(len(t),5000))
sparse.save_npz(root/'bow.npz',x)
