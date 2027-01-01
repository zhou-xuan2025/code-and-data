"""Check vocabulary only, no claim of TF-IDF row matching."""
import bz2,json,sys,unicodedata,csv
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else 'work')
out=Path(__file__).resolve().parent/'provenance'
norm=lambda s:' '.join(unicodedata.normalize('NFC',s).casefold().split())
with bz2.open(root/'id_tags_tf-idf.tsv.bz2','rt',encoding='utf8') as f:
 names=next(f).rstrip('\r\n').split('\t')[1:]
vocab={norm(t) for t in names}
with (root/'Music4All_DMFF/manifests/tracks.csv').open(encoding='utf-8-sig',newline='') as f:
 old=[set(map(norm,json.loads(r['tags_json']))) for r in csv.DictReader(f)]
result=dict(tfidf_columns=len(names),rows_with_absent_token=sum(bool(t-vocab) for t in old),absent_tokens=sorted(set().union(*old)-vocab))
print(result)
(out/'tfidf_header.json').write_text(json.dumps(result,indent=2))
