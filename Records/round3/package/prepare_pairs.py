"""Build artist-disjoint ranking partitions and aggregate per-track statistics, without track tags."""
import numpy as np, pandas as pd, json, zipfile
from scipy.sparse import coo_matrix
from sklearn.preprocessing import normalize
from freeze import root,out,digest
cache=root/'round3/cache'
folder=out/'onion'
def main():
 t=pd.read_csv(root/'verification/new_onion/tracks.csv',usecols=['track_id','artist_id','album_mbid','split'])
 keep=pd.read_csv(root/'refinement/onion/training_filter.csv')
 tr=t.track_id.isin(keep.track_id[keep.retained_train])
 assert tr.sum()==32253 and (t.split[tr]=='train').all()
 artists=np.random.default_rng(31415).permutation(t.artist_id[tr].unique())
 split=dict(zip(artists,np.arange(len(artists))%8))
 t.loc[~tr & (t.split=='train'),'split']='excluded'
 for s in range(2):
  t.loc[tr & (t.artist_id.map(split)==s),'split']='pair'+str(s)
 assert t[t.split!='excluded'].groupby('artist_id').split.nunique().max()==1
 print(t.split.value_counts(),flush=True)
 t[['track_id','split']].to_csv(folder/'pair_partitions.csv',index=False)
 raw=cache/'userid_trackid_count.tsv.bz2'
 assert digest(raw)==json.loads((folder/'listening_coverage.json').read_text())['sha256']
 parts=['pair0','pair1','val','test']
 idx=pd.Index([i for p in parts for i in t.track_id[t.split==p]])
 blocks=[]
 for f in pd.read_csv(raw,sep='\t',keep_default_na=False,chunksize=500000,dtype={'track_id':str,'user_id':np.int32,'count':np.int32}):
  ii=idx.get_indexer(f.track_id)
  mask=ii>=0
  blocks.append(np.stack([ii[mask],f.user_id.values[mask],f['count'].values[mask]]).astype(np.int32))
 ii,uu,vv=np.hstack(blocks)
 del blocks
 m=coo_matrix((vv.astype('float32'),(ii,pd.factorize(uu)[0])),shape=(len(idx),len(np.unique(uu)))).tocsr()
 del ii,uu,vv
 for p in parts:
  ids=t.track_id[t.split==p].to_numpy(str)
  a=m[idx.get_indexer(ids)].copy()
  count=a.getnnz(axis=1)
  play=np.asarray(a.sum(axis=1)).ravel()
  a.data=np.log1p(a.data)
  a=normalize(a.multiply(1/np.sqrt(a.getnnz(axis=0).clip(min=1))).astype(np.float32).tocsr())
  g=(a@a.T).toarray()
  np.fill_diagonal(g,1)
  if p in ['val','test']:
   old=np.load(cache/f'listeners_{p}.npz')
   np.testing.assert_array_equal(ids,old['ids'])
   np.testing.assert_allclose(g,old['gram'],atol=1e-5)
   g=old['gram']
  np.savez(cache/f'pair_{p}.npz',ids=ids,gram=g,users=count,plays=play)
  print(p,len(ids),int(sum(count>0)),flush=True)
if __name__=='__main__':main()
