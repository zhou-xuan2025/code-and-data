"""Download public research features, annotations and identifiers. Verify SHA-256."""
import csv,hashlib,sys,time,shutil,urllib.request
from pathlib import Path
base=Path(__file__).resolve().parent
root=Path(sys.argv[1] if len(sys.argv)>1 else 'work')
root.mkdir(exist_ok=True,parents=True)
def valid(p,record):
 return p.is_file() and p.stat().st_size==int(record['bytes']) and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==record['sha256']
with (base/'sources.csv').open() as f:
 for r in csv.DictReader(f):
  p=root/r['file']
  if valid(p,r):continue
  if p.exists():raise ValueError(f'Different local file at {p}. Choose a fresh directory.')
  if '--check' in sys.argv:raise FileNotFoundError(p)
  tmp=p.with_suffix(p.suffix+'.download')
  for attempt in range(4):
   try:
    print('Downloading',p,flush=True)
    with urllib.request.urlopen(r['url'],timeout=180) as response,tmp.open('wb') as stream:
     shutil.copyfileobj(response,stream)
    if not valid(tmp,r):raise ValueError(f'SHA-256 mismatch {p}')
    tmp.replace(p)
    break
   except OSError:
    if attempt==3:raise
    time.sleep(30*(attempt+1))
  time.sleep(8)
print('All source checks passed.')
