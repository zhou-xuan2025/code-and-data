"""Stream every public TF-IDF row. Report possible label-set matches, never assign an ID."""
import bz2,io,hashlib,csv,json,collections,unicodedata,time
import numpy as np
from freeze import root,out,digest
raw=root/'work/id_tags_tf-idf.tsv.bz2'
f=next(v for v in json.loads((root/'work/onion.json').read_text(encoding='utf8'))['files'] if v['key']==raw.name)
assert hashlib.file_digest(raw.open('rb'),'md5').hexdigest()==f['checksum'][4:]
def norm(s):return ' '.join(unicodedata.normalize('NFC',s).casefold().split())
def key(tags):return tuple(sorted(map(norm,tags)))
old=root/'work/Music4All_DMFF/manifests/tracks.csv'
archive=collections.Counter(key(json.loads(r['tags_json'])) for r in csv.DictReader(old.open(encoding='utf-8-sig')))
counts=collections.Counter()
data={'url':f['links']['self'],'sha256':digest(raw),'old_sha256':digest(old),'archive_rows':sum(archive.values()),'distinct_sets':len(archive)}
start=time.time()
# Skip runs of literal zero cells. Check widths and compare the parser against a direct split periodically.
def sparse(b):
 x=np.frombuffer(b,'uint8')
 pos=np.flatnonzero((x!=9)&(x!=48))
 i=j=0
 fields=[]
 for k in pos:
  if k<i:continue
  left=b.rfind(b'\t',i,k)+1
  if left==0:left=i
  right=b.find(b'\t',k)
  if right<0:right=len(b)
  assert (left-i)%2==0
  j+=(left-i)//2
  v=float(b[left:right])
  if v:fields.append((j,v))
  i=right+1;j+=1
 assert j+(len(b)+1-i)//2==len(header)
 return fields
seen=set()
with io.BufferedReader(bz2.BZ2File(raw),buffer_size=4*1024**2) as stream:
 header=list(map(norm,next(stream).decode('utf8').rstrip('\r\n').split('\t')[1:]))
 for n,line in enumerate(stream,1):
  tid,b=line.rstrip(b'\r\n').split(b'\t',1)
  seen.add(tid)
  fields=sparse(b)
  if n<=10 or n%2000==0:
   full=b.split(b'\t')
   assert len(full)==len(header) and fields==[(i,float(s)) for i,s in enumerate(full) if float(s)]
  scores={}
  for j,v in fields:
   counts['positive' if v>0 else 'negative']+=1
   s=header[j]
   if s:scores[s]=max(abs(v),scores.get(s,0))
  if len(scores)>=5:
   counts['eligible_rows']+=1
   best=key(sorted(scores,key=lambda s:(-scores[s],s))[:5])
   if best in archive:counts[best]+=1
  if n%5000==0:print(n,round(time.time()-start,1),flush=True)
data.update(columns=len(header),rows=n,unique_ids=len(seen),negative_entries=counts['negative'],positive_entries=counts['positive'],eligible_rows=counts['eligible_rows'],matched_archive_rows=sum(v for k,v in archive.items() if counts[k]),matched_public_rows=sum(counts[k] for k in archive),matched_sets=sum(counts[k]>0 for k in archive))
print(data)
(out/'tfidf_check.json').write_text(json.dumps(data,indent=2))
with (out/'old_set_support.csv').open('w',encoding='utf8',newline='') as fp:
 w=csv.writer(fp);w.writerow(['archived_tags_sorted','archive_rows','public_top5_by_absolute_tfidf_rows'])
 for k,v in sorted(archive.items()):w.writerow([json.dumps(k),v,counts[k]])
