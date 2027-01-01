from pathlib import Path
import hashlib,json,pandas as pd,numpy as np,sys
from scipy.sparse import load_npz
root=Path(__file__).resolve().parent
base=root.parent
work=base/'work'
def sha(p):
 return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def rowid(x):
 return hashlib.sha256(x.tobytes()).hexdigest()
def main():
 for key,file in [('onion','tracks.csv'),('msd','alignment.csv')]:
  source=base/'verification'/('new_'+key)/file
  t=pd.read_csv(source,keep_default_na=False)
  t=t[t.split!=''].reset_index(drop=True)
  out=root/key
  out.mkdir(exist_ok=True)
  idcol='artist_id' if key=='onion' else 'artist_id_via_name'
  s={'source':str(source.relative_to(base).as_posix()),'sha256':sha(source),'unique_ids':t.track_id.nunique(),'artist_overlap':int((t.groupby(idcol).split.nunique()>1).sum()),'splits':t.groupby('split').agg({'track_id':'size',idcol:'nunique'}).to_dict()}
  assert t.track_id.is_unique and not s['artist_overlap']
  if key=='onion':
   s['albums_in_multiple_splits']=int((t.groupby('album_mbid').split.nunique()>1).sum())
   a=pd.read_csv(source.parent/'alignment.csv')
   s['missing_or_zero']={k:int((~a[k+'_valid']).sum()) for k in ['audio','text','video']}
   for name in ['ivec256','lyrics_tf-idf','resnet']:
    cache=np.load(work/(name+'.npz'))
    idx=pd.Index(cache['ids']).get_indexer(t.track_id)
    assert min(idx)>=0
    arr=cache['x'][idx]; assert np.isfinite(arr).all()
    t[name]=[rowid(r) for r in arr]
    del arr
   cols=['ivec256','lyrics_tf-idf','resnet']
  else:
   x=load_npz(work/'bow.npz')
   x.sort_indices()
   t['bow']=[hashlib.sha256(x.indices[i:j].tobytes()+x.data[i:j].tobytes()).hexdigest() for i,j in zip(x.indptr[:-1],x.indptr[1:])]
   cols=['bow']
   s['songs_in_multiple_splits']=int((t.groupby('song_id').split.nunique()>1).sum())
  s['exact_duplicates']={}
  for c in cols+(['combined'] if len(cols)>1 else []):
   code=t.groupby(cols if c=='combined' else [c]).ngroup()
   cross=code.groupby(code).transform('size')>1
   held=code[t.split!='train']
   conflict=(t.split=='train') & code.isin(held)
   s['exact_duplicates'][c]={'rows_in_duplicate_groups':int(cross.sum()),'train_matching_heldout':int(conflict.sum()),'test_matching_val':int(code[t.split=='test'].isin(code[t.split=='val']).sum())}
  t[['track_id',idcol,'split']].to_csv(out/'frozen_ids.csv',index=False)
  (out/'audit.json').write_text(json.dumps(s,indent=2))
  print(s)
if __name__=='__main__':main()
