"""Check only directly supported identities and label structure, never a nearest-ID join."""
from freeze import root,out,digest
import json,pandas as pd,itertools,collections
src=root/'work/Music4All_DMFF/manifests'
old=pd.read_csv(src/'tracks.csv',keep_default_na=False)
aligned=pd.read_csv(src/'alignment.csv',keep_default_na=False)
pub=pd.read_csv(root/'verification/provenance/onion_aa.csv',keep_default_na=False)
now=pd.read_csv(root/'verification/new_onion/tracks.csv',keep_default_na=False)
assert aligned.track_id.is_unique and old.track_id.is_unique and pub.track_id.is_unique
a=aligned[aligned.status=='retained'].drop(columns='status').set_index('track_id').sort_index()
b=old.drop(columns='tags_json').set_index('track_id').sort_index()
assert a.equals(b[a.columns])
mapped=pub.set_index('track_id').loc[now.track_id].reset_index()
assert (mapped.artist_matches==1).all() and (mapped.album_matches==1).all()
assert now.artist_id.equals(mapped.artist_mbid) and now.album_mbid.equals(mapped.album_mbid)
assert all(json.loads(u)==json.loads(v) for u,v in zip(now.tags_json,mapped.top_tags_json))
def structure(series):
 tags=list(map(json.loads,series))
 assert all(len(set(x))==5 for x in tags)
 sets=list(map(set,zip(*tags)))
 return dict(rows=len(tags),ordered_lists=len(set(map(tuple,tags))),unordered_sets=len(set(map(frozenset,tags))),
             vocabulary=len(set.union(*sets)),vocabulary_by_position=list(map(len,sets)),
             words_in_multiple_positions=len(set.union(*(a&b for a,b in itertools.combinations(sets,2)))))
stats=dict(archive_sha256=digest(src/'tracks.csv'),alignment_sha256=digest(src/'alignment.csv'),public_join_sha256=digest(root/'verification/provenance/onion_aa.csv'),
           retained_rows_identical_on_common_fields=len(a),verified_new_joins=len(now),legacy_candidate_literal_matches=len(set(aligned.track_id)&set(pub.track_id)),
           former_artist_ids_overlapping_public_mbids=len(set(old.artist_id)&set(pub.artist_mbid)),
           former_album_ids_overlapping_public_mbids=len(set(old.album_id)&set(pub.album_mbid)),
           archive=structure(old.tags_json),new_public=structure(now.tags_json))
print(json.dumps(stats,indent=2))
(out/'identity.json').write_text(json.dumps(stats,indent=2))
# Compact identifier-level issue log, no heuristic candidates.
report=old[['track_id','artist_id','album_id','split']].copy()
report['public_track_id']=''
report['public_artist_mbid']=''
report['status']='unresolved'
assert stats['legacy_candidate_literal_matches']==stats['former_artist_ids_overlapping_public_mbids']==0
report.to_csv(out/'unresolved.csv.gz',index=False,compression={'method':'gzip','mtime':0})
