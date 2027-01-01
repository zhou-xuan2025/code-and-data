from pathlib import Path
import hashlib,json,time,subprocess
r=json.loads(Path('work/onion.json').read_text(encoding='utf8'))
f=next(f for f in r['files'] if f['key']=='userid_trackid_count.tsv.bz2')
p=Path('round3/cache')/f['key']
for url in [f"https://zenodo.org/records/6609677/files/{p.name}",f['links']['self'],f"https://zenodo.org/records/6609677/files/{p.name}?download=1"]:
 if p.exists():break
 tmp=p.with_suffix('.partial')
 ret=subprocess.run(['curl.exe','-fLsS','--connect-timeout','20','--speed-limit','2000','--speed-time','75','--max-time','750',url,'-o',str(tmp)])
 if ret.returncode==0 and tmp.stat().st_size==f['size'] and hashlib.file_digest(tmp.open('rb'),'md5').hexdigest()==f['checksum'][4:]:
  tmp.replace(p);print('OK',p);break
 time.sleep(45)

