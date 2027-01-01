"""Independent MSD-I supplement. Preserve its published folds, never train on held-out artist IDs."""
from shared import *
from sklearn.feature_extraction.text import TfidfTransformer
from zipfile import ZipFile
import tarfile,io,hashlib
from scipy.sparse import csr_matrix
out=root/'msdi'
out.mkdir(exist_ok=True)
src=json.loads((work/'msdi.json').read_text(encoding='utf8'))
for f in src['files']:
 assert hashlib.file_digest((work/f['key']).open('rb'),'md5').hexdigest()==f['checksum'][4:]
t=pd.read_csv(work/'MSD-I_dataset.tsv',sep='\t',keep_default_na=False)
assert t.msd_track_id.is_unique
_,old,_=setup('msd')
allold=pd.read_csv(base/'verification/new_msd/alignment.csv',keep_default_na=False)
df=t.merge(allold[['track_id','mxm_id','song_id','artist_id_via_name','cd2_genres','status']],left_on='msd_track_id',right_on='track_id',how='inner',validate='one_to_one').rename(columns={'set':'split','msd_artist_id':'artist_id'})
assert (df.msd_track_id==df.track_id).all() and df.song_id.is_unique
assert df.groupby('artist_id').split.nunique().max()==1
assert all(json.loads(s)[0]==g for s,g in zip(df.cd2_genres,df.genre))
df['comparison_to_name_join']=np.select([df.artist_id_via_name.isna()|(df.artist_id_via_name==''),df.artist_id_via_name==df.artist_id],['unresolved_by_name','agrees'],default='disagrees')
print(df.comparison_to_name_join.value_counts(),flush=True)
# Use published ID lists in the feature archive. Require agreement across modalities.
tables={};vectors={}
with tarfile.open(work/'msdi-data.tar.gz','r|gz') as archive:
 for m in archive:
  if not m.isfile():continue
  n=Path(m.name).name
  if n.startswith('items_index'):
   tables[n]=archive.extractfile(m).read().decode().strip().splitlines()
  if n.startswith('X_') and ('_audio_' in n or '_visual_' in n):
   vectors[n]=np.load(io.BytesIO(archive.extractfile(m).read()),allow_pickle=False).astype(np.float32)
print(list(tables),{k:v.shape for k,v in vectors.items()},flush=True)
inputs=[]
for name in ['audio','visual']:
 chunks=[]
 for s in ['train','val','test']:
  ids=tables[f'items_index_{s}_MSD-I.tsv']
  key=f'items_index_{s}_{name}_MSD-I.tsv'
  if key in tables:ids=tables[key]
  assert set(ids)==set(t.msd_track_id[t.set==s])
  x=vectors[f'X_{s}_{name}_MSD-I.npy']
  assert len(x)==len(ids)
  chunks.append(pd.DataFrame(x,index=ids))
 data=pd.concat(chunks).loc[df.track_id].to_numpy()
 assert np.isfinite(data).all()
 inputs.append(torch.from_numpy(data.copy()))
tr,va,te=[np.flatnonzero(df.split==s) for s in ['train','val','test']]
wanted=set(df.track_id);lookup={}
for s in ['train','test']:
 with ZipFile(work/f'mxm_dataset_{s}.txt.zip') as z:
  for row in z.open(z.namelist()[0]):
   if not row.startswith(b'TR'):continue
   tid,_,bow=row.decode().strip().split(',',2)
   if tid in wanted:lookup[tid]=bow
ptr=[0];ind=[];vals=[]
for tid in df.track_id:
 for w in lookup[tid].split(','):
  k,v=map(int,w.split(':'));ind.append(k-1);vals.append(v)
 ptr.append(len(ind))
x=csr_matrix((np.array(vals,np.float32),ind,ptr),shape=(len(df),5000));x.sort_indices()
keys={'bow':[hashlib.sha256(x.indices[i:j].tobytes()+x.data[i:j].tobytes()).hexdigest() for i,j in zip(x.indptr[:-1],x.indptr[1:])]}
for k,v in zip(['audio','visual'],inputs):
 keys[k]=[rowid(r) for r in v.numpy()]
keys['album']=df.album_index.tolist();keys['cover']=df.image_url.tolist()
tr=sanitize(out,df,tr,va,te,keys)
df['in_validation']=df.split=='val'
for vals in keys.values():
 s=pd.Series(vals);df.loc[s.isin(s.iloc[te]),'in_validation']=False
tf=TfidfTransformer(sublinear_tf=True).fit(x[tr])
pars={'idf':torch.tensor(tf.idf_)}
for i,v in enumerate(inputs):
 mu=v[tr].mean(0);sd=v[tr].std(0,unbiased=False).clamp_min(1e-6)
 pars[str(i)+'_mean']=mu;pars[str(i)+'_sd']=sd
 inputs[i]=normalize(((v-mu)/sd).clamp(-5,5))
inputs.insert(1,torch.from_numpy(tf.transform(x).toarray()))
df['in_fit']=False;df.loc[tr,'in_fit']=True
df.to_csv(out/'alignment.csv',index=False)
df[['artist_id','split']].drop_duplicates().to_csv(out/'artists.csv',index=False)
torch.save(pars,out/'normalization.pt')
torch.save(dict(tr=tr.tolist(),ids=df.track_id.tolist(),inputs=inputs),work/'ref_msdi.pt')
print(df.groupby('split').agg({'artist_id':'nunique','track_id':'size','in_fit':'sum'}),flush=True)

