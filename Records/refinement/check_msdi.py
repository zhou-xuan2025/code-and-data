import numpy as np,pandas as pd,tarfile,io,json
from audit_data import work,root,rowid
mapping=pd.read_csv(work/'MSD-I_dataset.tsv',sep='\t').set_index('msd_track_id')
d={}
with tarfile.open(work/'msdi-data.tar.gz','r|gz') as tar:
 for m in tar:
  if not m.isfile():continue
  name=m.name.split('/')[-1]
  if name.endswith('tsv'):
   d[name]=tar.extractfile(m).read().decode().splitlines()
  elif name.startswith('y_') or '_visual_' in name:
   d[name]=np.load(io.BytesIO(tar.extractfile(m).read()),allow_pickle=False)
genres=np.array(d['genre_labels_MSD-I.tsv'])
info={}
for s in ['train','val','test']:
 ids=d[f'items_index_{s}_MSD-I.tsv']
 audio=d.get(f'items_index_{s}_audio_MSD-I.tsv')
 a=mapping.loc[ids]
 actual=genres[d[f'y_{s}_class_15_MSD-I.npy'].argmax(1)]
 img=d[f'X_{s}_visual_MSD-I.npy']
 code=[rowid(x) for x in img]
 same=pd.DataFrame({'code':code,'url':a.image_url.to_numpy()}).groupby('url').code.agg(['size','nunique'])
 info[s]={'items':len(ids),'mismatch_label':int((actual!=a.genre.to_numpy()).sum()),'audio_order_diff':int((np.array(ids)!=np.array(audio)).sum()) if audio else 'no separate index','repeated_urls':int((same['size']>1).sum()),'same_url_multiple_vectors':int((same['nunique']>1).sum())}
print(info)
(root/'msdi/archive_checks.json').write_text(json.dumps(info,indent=2))
