"""Recompute from the legacy ranking files without accessing any model."""
import sys,csv,json,collections,itertools
from pathlib import Path
import numpy as np
import pandas as pd
base=Path(sys.argv[1] if len(sys.argv)>1 else 'work/Music4All_DMFF')
out=Path(__file__).resolve().parent/'legacy_audit'
out.mkdir(exist_ok=True)
t=pd.read_csv(base/'manifests/tracks.csv')
assert t.track_id.is_unique and t.groupby('artist_id').split.nunique().max()==1
a=pd.read_csv(base/'manifests/alignment.csv')
assert set(a.track_id[a.status=='retained'])==set(t.track_id)
t.groupby('split').agg(tracks=('track_id','size'),artists=('artist_id','nunique')).to_csv(out/'splits.csv')
t=t[t.split=='test'].set_index('track_id')
tags={k:set(json.loads(x)) for k,x in t.tags_json.items()}
assert all(len(v)==5 for v in tags.values())
# Count all eligible pairs, including those not retrieved.
from scipy.sparse import csr_matrix
cols={k:i for i,k in enumerate(sorted(set.union(*tags.values())))}
X=csr_matrix((np.ones(len(t)*5,np.int16),[cols[v] for s in tags.values() for v in s],np.arange(0,len(t)*5+1,5)),shape=(len(t),len(cols)))
rel=(X@X.T>=3).tocsr()
counts=pd.Series(rel.getnnz(1)-1,index=t.index)
print(counts.describe())
counts.rename('relevant').to_csv(out/'relevance.csv')
data=[]
for seed in [42,123,456,789,1011]:
 p=base/'runs'/f'seed_{seed}'
 q=pd.read_csv(p/'queries.csv').set_index('query_id')
 z=pd.read_csv(p/'top20.csv')
 assert q.index.is_unique and set(q.index)==set(t.index) and (counts.loc[q.index].values==q.relevant_count.values).all()
 assert (z.query_id.values==np.repeat(q.index.values,20)).all()
 assert (z['rank'].values==np.tile(np.arange(1,21),len(q))).all() and (z.candidate_id!=z.query_id).all()
 assert not z.duplicated(['query_id','candidate_id']).any()
 scores=z.cosine.values.reshape(-1,20)
 assert (np.diff(scores,axis=1)<=0).all() and np.abs(scores).max()<=1
 hits=np.array([len(tags[i]&tags[j])>=3 for i,j in zip(z.query_id,z.candidate_id)]).astype(int)
 assert (hits==z.relevant.values).all()
 h=hits.reshape(-1,20)
 n=q.relevant_count.values[:,None]
 k=np.arange(1,21)
 prec=h.cumsum(1)/k
 rec=h.cumsum(1)/np.maximum(n,1)
 w=1/np.log2(k+1)
 nd=(h*w).cumsum(1)/np.maximum(1,((k<=n)*w).cumsum(1))
 ap=(prec*h)[:,:10].sum(1)/n[:,0].clip(1,10)
 assert np.allclose(q['AP@10'],ap,atol=1e-10,rtol=0)
 for r in [5,10,20]:
  for name,m in zip(['P','R','NDCG'],[prec,rec,nd]):
   assert np.allclose(q[f'{name}@{r}'],m[:,r-1],atol=1e-10,rtol=0)
 s=dict(zip(zip(z.query_id,z.candidate_id),z.cosine))
 delta=[abs(v-s[j,i]) for (i,j),v in s.items() if i<j and (j,i) in s]
 floor=dict(zip(q.index,scores[:,-1]))
 impossible=sum(1 for (i,j),v in s.items() if (j,i) not in s and v>floor[j]+1e-7)
 data.append(dict(seed=seed,MAP10=ap.mean(),NDCG10=nd[:,9].mean(),P10=prec[:,9].mean(),R10=rec[:,9].mean(),verified_rows=len(hits),mutual_pairs=len(delta),max_mutual_diff=max(delta,default=0),mutual_diff_over_1e_7=sum(v>1e-7 for v in delta),missing_reverse_above_cutoff=impossible))
 print(data[-1],flush=True)
df=pd.DataFrame(data)
df.to_csv(out/'seeds.csv',index=False)
df.iloc[:,1:5].agg(['mean','std']).to_csv(out/'summary.csv')
