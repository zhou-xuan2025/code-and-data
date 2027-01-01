"""Independent preparation of supplementary features for the frozen cohort."""
from shared import *
import bz2,hashlib,gc
out,t,(tr,va,te)=setup('onion')
ids=t.track_id.to_numpy(dtype=str)
blocks=[]; keys={}
def public(k):
 file=work/('id_'+k+'.tsv.bz2')
 spec=next(f for f in json.loads((work/'onion.json').read_text(encoding='utf8'))['files'] if f['key']==file.name)
 assert hashlib.file_digest(file.open('rb'),'md5').hexdigest()==spec['checksum'][4:]
 d={v:i for i,v in enumerate(ids)}
 with bz2.open(file) as f:
  header=next(f).rstrip().split(b'\t')
  arr=np.zeros((len(t),len(header)-1),dtype='float32')
  seen=set()
  for l in f:
   tid,r=l.split(b'\t',1); idx=d.get(tid.decode())
   if idx is None or idx in seen:continue
   x=np.fromstring(r,dtype='float32',sep='\t')
   if len(x)==arr.shape[1] and np.isfinite(x).all() and np.any(x):
    arr[idx]=x;seen.add(idx)
 print(k,arr.shape,len(seen),flush=True)
 assert len(seen)>=.98*len(ids)
 return arr
def cached(k):
 a=np.load(work/(k+'.npz'))
 indices=pd.Index(a['ids']).get_indexer(ids)
 assert min(indices)>=0 and a['found'][indices].all()
 return a['x'][indices]
a=cached('ivec256')
l=cached('lyrics_tf-idf')
v=cached('resnet')
for name,arr in zip(['audio','text','video'],[a,l,v]):keys[name]=[rowid(x) for x in arr]
tr=sanitize(out,t,tr,va,te,keys)
params={}
def transform(k,arr,mode='standard'):
 x=torch.from_numpy(arr)
 valid=x.abs().sum(1)>0
 params[k+'_zero']=int((~valid).sum())
 if mode=='sqrt':
  assert x.min()>=-1e-6
  x=x.clamp_min(0).sqrt()
 if mode!='tfidf':
  train=x[tr];mu=train.mean(0);sd=train.std(0,unbiased=False).clamp_min(1e-6)
  x=((x-mu)/sd).clamp(-5,5)
  x[~valid]=0
  params[k+'_mean']=mu;params[k+'_sd']=sd
 return normalize(x)
# Do not average unrelated CNN channels. Separate mean and max statistics before scaling.
video=normalize(torch.cat([transform('max',v[:,:2048],'sqrt'),transform('mean',v[:,2048:],'sqrt')],1))
del v
lyric=transform('text',l,'tfidf')
acoustic=[transform('ivec',a)]
for k in ['mfcc_stats','chroma_bow','mfcc_bow']:
 arr=public(k)
 acoustic.append(transform(k,arr,'standard' if k=='mfcc_stats' else 'sqrt'))
audio=normalize(torch.cat(acoustic,1))
torch.save(params,out/'normalization.pt')
torch.save(dict(tr=tr.tolist(),ids=ids.tolist(),inputs=[audio,lyric,video],audio_blocks=[r.shape[1] for r in acoustic]),work/'ref_onion.pt')
print('Prepared',len(tr),[r.shape for r in [audio,lyric,video]])
