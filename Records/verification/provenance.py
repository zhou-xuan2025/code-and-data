"""Join public keys only. Never infer a crosswalk from tag similarity."""
from pathlib import Path
import ast, bz2, csv, json, zipfile, unicodedata, collections, sys
base=Path(sys.argv[1] if len(sys.argv)>1 else 'work')
out=Path(__file__).resolve().parent/'provenance'
out.mkdir(exist_ok=True)
def links(name):
 d=collections.defaultdict(set)
 with zipfile.ZipFile(base/(name+'_json.zip')) as z:
  for f in z.namelist():
   item=json.loads(z.read(f))
   key='music4all_onion_id' if 'music4all_onion_id' in item else 'music4all_id'
   for t in item[key]:
    d[t].add((item['mbid'],key))
 return {k:sorted(v) for k,v in d.items()}
a,b=links('artists'),links('album')
freq=collections.Counter()
catalog={}; seen={}; duplicates=0
ordered=set()
unordered=set()
def norm(s):
 return ' '.join(unicodedata.normalize('NFC',s).casefold().split())
with bz2.open(base/'id_tags_dict.tsv.bz2','rt',encoding='utf8') as fp:
 next(fp)
 for line in fp:
  tid,raw=line.rstrip('\r\n').split('\t',1)
  if tid in seen:
   assert raw==seen[tid]
   duplicates+=1
   continue
  seen[tid]=raw
  pairs=ast.literal_eval(raw)
  assert isinstance(pairs,dict)
  x={}
  for k,v in pairs.items():
   key=norm(k)
   assert isinstance(v,(float,int)) and v>=0
   if key:x[key]=max(v,x.get(key,0))
  tags=tuple(sorted(x,key=lambda k:(-x[k],k))[:5])
  freq[len(tags)]+=1
  if len(tags)==5:
   ordered.add(tags)
   unordered.add(tuple(sorted(tags)))
  catalog[tid]=(len(pairs),len(x),tags)
with open(out/'onion_aa.csv','w',newline='',encoding='utf8') as f:
 w=csv.writer(f)
 w.writerow(['track_id','artist_mbid','artist_field','album_mbid','album_field','artist_matches','album_matches','source_tags','normalized_tags','top_tags_json'])
 for k,(n,m,tags) in sorted(catalog.items()):
  fields=lambda d:d[k][0] if len(d.get(k,[]))==1 else ('','')
  w.writerow([k,*fields(a),*fields(b),len(a.get(k,[])),len(b.get(k,[])),n,m,json.dumps(tags,ensure_ascii=False)])
summary={'weighted_tag_rows':len(catalog)+duplicates,'unique_track_ids':len(catalog),'duplicate_rows':duplicates,'top_tag_counts_capped_at_5':dict(freq),'artist_linked_ids':len(a),'album_linked_ids':len(b),'unique_artist_and_album_with_5_tags':sum(len(a.get(k,[]))==len(b.get(k,[]))==1 and n>=5 for k,(_,n,_) in catalog.items())}
old=base/'Music4All_DMFF/manifests/tracks.csv'
if old.exists():
 with old.open(encoding='utf-8-sig',newline='') as f:
  rows=list(csv.DictReader(f))
 labels=[tuple(map(norm,json.loads(r['tags_json']))) for r in rows]
 summary.update(archive_rows=len(rows),literal_track_matches=sum(r['track_id'] in catalog for r in rows),literal_artist_mbid_matches=len({r['artist_id'] for r in rows}&{x[0] for l in a.values() for x in l}),archive_vocabulary=len(set().union(*labels)),archive_ordered_tag_matches=sum(t in ordered for t in labels),archive_set_tag_matches=sum(tuple(sorted(t)) in unordered for t in labels))
print(summary)
(out/'coverage.json').write_text(json.dumps(summary,indent=2))

