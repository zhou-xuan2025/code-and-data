"""Upper bound on links possible from any reordering within each raw tag dictionary."""
import bz2,ast,csv,sys,json,unicodedata,collections
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else 'work')
out=Path(__file__).resolve().parent/'provenance'
norm=lambda s:' '.join(unicodedata.normalize('NFC',s).casefold().replace('-',' ').split())
with (root/'Music4All_DMFF/manifests/tracks.csv').open(encoding='utf-8-sig',newline='') as f:
 labels=collections.Counter(tuple(sorted(map(norm,json.loads(r['tags_json'])))) for r in csv.DictReader(f))
vocab=set().union(*labels)
bylabel={k:bytearray(14000) for k in vocab}
seen=set()
tieorder=set()
with bz2.open(root/'id_tags_dict.tsv.bz2','rt',encoding='utf8') as f:
 next(f)
 for l in f:
  tid,raw=l.rstrip('\r\n').split('\t',1)
  if tid in seen:continue
  i=len(seen); seen.add(tid)
  w={}
  for k,v in ast.literal_eval(raw).items():
   k=norm(k)
   if not k:continue
   w[k]=max(w.get(k,0),v)
   if k in vocab:bylabel[k][i//8]|=1<<(i%8)
  if len(w)>=5:tieorder.add(tuple(sorted(sorted(w,key=lambda k:-w[k])[:5])))
bits={k:int.from_bytes(v,'little') for k,v in bylabel.items()}
counts=collections.Counter()
for tags,n in labels.items():
 v=bits[tags[0]]
 for k in tags[1:]:v&=bits[k]
 counts[v.bit_count()]+=n
result=dict(archive_unique_sets=len(labels),source_order_top5_matching_rows=sum(n for k,n in labels.items() if k in tieorder),archive_rows_by_number_of_raw_tracks_containing_all_5=dict(counts),absent_tokens=sorted(k for k,v in bits.items() if not v))
(out/'hyphen_check.json').write_text(json.dumps(result,indent=2))
print(result)

