"""Standalone replay of all ten new rankings, without raw features or model code."""
from pathlib import Path
import json
import numpy as np,pandas as pd, torch
from metrics import truth,evaluation
root=Path(__file__).resolve().parent
torch.set_num_threads(4)
rows=[]
for dataset in ['new_msd','new_onion']:
 msd=dataset=='new_msd'
 p=root/dataset
 t=pd.read_csv(p/('alignment.csv' if msd else 'tracks.csv'))
 t=t[t.split.notna()].copy()
 assert t.track_id.is_unique and t.groupby('artist_id_via_name' if msd else 'artist_id').split.nunique().max()==1
 t=t[t.split=='test']
 ids=t.track_id.to_numpy(dtype=str)
 rel=truth(t['cd2_genres' if msd else 'tags_json'].apply(json.loads).tolist(),msd)
 n=rel.sum(1)
 stats=dict(queries=len(n),zero=int((n==0).sum()),min=int(n.min()),median=float(np.median(n)),mean=float(n.mean()),max=int(n.max()),max_MAP10=float((n>0).mean()),max_P10=float(n.clip(max=10).mean()/10),max_R10=float((n.clip(max=10)/n.clip(min=1)).mean()))
 (p/'ceilings.json').write_text(json.dumps(stats,indent=2))
 print(dataset,stats,flush=True)
 for row in pd.read_csv(p/'seeds.csv').to_dict('records'):
  seed=row['seed']
  d=p/f'seed_{seed}'
  a=np.load(d/'test_embeddings.npz')
  b=np.load(d/'ranking.npz')
  assert np.array_equal(a['track_ids'],ids) and np.array_equal(b['track_ids'],ids)
  v=a['embeddings']
  metrics=evaluation(v,ids,rel)
  assert all(abs(row[k]-m)<1e-10 for k,m in metrics.items())
  order=b['indices']
  assert np.all(order!=np.arange(len(n))[:,None]) and np.all(np.diff(np.sort(order,axis=1),axis=1)>0)
  assert np.array_equal(np.take_along_axis(rel,order,1),b['hits'])
  assert np.all(np.diff(b['cosine'],axis=1)<=0)
  z=torch.nn.functional.normalize(torch.from_numpy(v),dim=1)
  for i in range(0,len(n),256):
   s=(z[i:i+256]@z.T).numpy();np.fill_diagonal(s[:,i:],-np.inf)
   take=order[i:i+256]
   np.testing.assert_allclose(np.take_along_axis(s,take,axis=1),b['cosine'][i:i+256],atol=2e-6)
   np.put_along_axis(s,take,-np.inf,axis=1)
   assert (s.max(1)<=b['cosine'][i:i+256,-1]+2e-6).all()
  h=pd.read_csv(d/'history.csv')
  assert h.loc[h.val_MAP10.idxmax(),'epoch']==row['best_epoch']
  rows.append(dict(dataset=dataset,seed=seed,queries=len(ids),checked_ranks=order.size,MAP10=metrics['MAP@10'],status='pass'))
assert len(rows)==10
pd.DataFrame(rows).to_csv(root/'replay.csv',index=False)
