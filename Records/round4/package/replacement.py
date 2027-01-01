"""Issue a new ID namespace for the current public experiment and reconstruct tags from source."""
from freeze import root,out,digest
import pandas as pd,numpy as np,json,ast,bz2,unicodedata,csv
new=root/'verification/new_onion/tracks.csv'
old=root/'work/Music4All_DMFF/manifests/tracks.csv'
source=root/'verification/provenance'
t=pd.read_csv(new,keep_default_na=False)
prior=pd.read_csv(old,keep_default_na=False)
cross=pd.read_csv(source/'onion_aa.csv',keep_default_na=False).set_index('track_id').loc[t.track_id]
assert t.track_id.is_unique and (cross.artist_matches==1).all() and (cross.album_matches==1).all()
assert t.artist_id.tolist()==cross.artist_mbid.tolist() and t.album_mbid.tolist()==cross.album_mbid.tolist()
def alias(values,prefix):
 keys={k:f'R4{prefix}{j:06d}' for j,k in enumerate(sorted(set(values)),1)}
 return values.map(keys)
def norm(s):return ' '.join(unicodedata.normalize('NFC',s).casefold().split())
target=set(t.track_id)
raw={};ordered={}
rawfile=source/'id_tags_dict.tsv.bz2'
with bz2.open(rawfile,'rt',encoding='utf8') as f:
 next(f)
 for line in f:
  key,body=line.rstrip('\r\n').split('\t',1)
  if key not in target:continue
  if key in raw:
   assert raw[key]==body
   continue
  raw[key]=body
  scores={}
  for s,v in ast.literal_eval(body).items():
   name=norm(s)
   if name:scores[name]=max(v,scores.get(name,0))
  ordered[key]=[(s,scores[s]) for s in sorted(scores,key=lambda s:(-scores[s],s))[:5]]
assert set(ordered)==target
assert all([k for k,v in ordered[i]]==json.loads(j) for i,j in zip(t.track_id,t.tags_json))
r=pd.DataFrame(dict(new_track_id=alias(t.track_id,'T'),public_track_id=t.track_id,new_artist_id=alias(t.artist_id,'A'),artist_mbid=t.artist_id,new_album_id=alias(t.album_mbid,'L'),album_mbid=t.album_mbid,split=t.split))
r['top5_with_weights']=[json.dumps(ordered[i],ensure_ascii=False) for i in t.track_id]
assert not set(r.new_track_id)&set(prior.track_id) and not set(r.new_artist_id)&set(prior.artist_id)
assert r.groupby('new_artist_id').split.nunique().max()==1
dest=out/'replacement'
dest.mkdir(exist_ok=True)
r.to_csv(dest/'new_crosswalk.csv.gz',index=False,compression={'method':'gzip','mtime':0})
summary={'new_tracks':len(t),'new_artists':r.new_artist_id.nunique(),'new_albums':r.new_album_id.nunique(),'splits':t.split.value_counts().to_dict(),'unresolved_historical_tracks':len(prior),'historical_aliases_used':0,'new_tags_verified':len(r),'dictionary_sha256':digest(rawfile),'cohort_sha256':digest(new)}
print(summary)
(dest/'checks.json').write_text(json.dumps(summary,indent=2))
ledger=[
 ['E1','191473 original aligned tracks','not recovered','refinement/msdi/alignment.csv','14750 linked tracks, effective 10295 fit / 2292 validation / 2112 test','new MSD-I cohort'],
 ['E1','historical seed records','not recovered','refinement/msdi/ and round3/package/msdi_missing/','new models, ablations and controls','round 2 and round 3 archives'],
 ['E2','0.618 run / 10691 queries','historical training evidence unavailable','round3/package/onion/descriptors/','4245 queries, content reranking, use actual scores','new experimental method'],
 ['E2','additional context study','separate analysis','round3/package/onion/side/','4245 queries, extended semantic and behavioral inputs','not historical DMFF'],
 ['E3','T/A/L legacy pseudonyms','no verified crosswalk','round4/package/replacement/new_crosswalk.csv.gz','new R4T/R4A/R4L namespace only','public track ID plus unique A+A MBIDs'],
 ['E3','legacy tags','creation process unknown','verification/provenance/id_tags_dict.tsv.bz2','raw public weights normalized and top five extracted for new cohort','replacement.py']]
with (dest/'evidence.csv').open('w',newline='',encoding='utf8') as fp:
 w=csv.writer(fp);w.writerow(['editor_item','requested','historical_status','current_path','scope','note']);w.writerows(ledger)
