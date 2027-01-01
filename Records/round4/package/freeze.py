from pathlib import Path
import hashlib,csv,sys
root=Path(__file__).resolve().parents[2]
out=root/'round4/package'
def digest(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def fingerprint():
 return {f.relative_to(root).as_posix():digest(f) for f in sorted(root.rglob('*')) if f.is_file() and f.relative_to(root).parts[0]!='round4'}
if __name__=='__main__':
 dest=out/'protected_files.csv'
 if '--check' in sys.argv:
  old=dict(list(csv.reader(dest.open(encoding='utf8')))[1:])
  now=fingerprint()
  changes=[p for p in set(old)|set(now) if old.get(p)!=now.get(p)]
  print(len(old),'frozen files, changes:',changes)
  assert not changes
 else:
  with dest.open('x',newline='',encoding='utf8') as f:
   w=csv.writer(f);w.writerow(['relative_path','sha256']);w.writerows(fingerprint().items())

