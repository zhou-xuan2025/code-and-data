"""Verify saved top-20 retrieval and per-query scores from embeddings, without training or reading raw inputs."""
from shared import *
from stats import groups
def run():
 rows=[]
 for g in groups:
  ds=g.split('/')[0]
  d=root/ds
  if ds=='msdi':
   t=pd.read_csv(d/'alignment.csv')
  else:
   meta=json.loads((d/'audit.json').read_text())
   src=base/meta['source']
   assert sha(src)==meta['sha256']
   t=pd.read_csv(src)
  t=t[t.split=='test']
  ids=t.track_id.to_numpy(dtype=str)
  rel=truth(t['tags_json' if ds=='onion' else 'cd2_genres'].apply(json.loads).tolist(),ds!='onion')
  cnt=rel.sum(1)
  if g.endswith('/mix'):
   a=np.load(root/g/'common.npz')
   assert np.array_equal(ids,a['track_ids'])
   raw=torch.from_numpy(a['embeddings'])
  for seed in seeds:
   p=root/g/f'seed_{seed}'
   src=d/p.name if g.endswith('/mix') else p
   a=np.load(src/'test_embeddings.npz')
   assert np.array_equal(ids,a['track_ids'])
   z=torch.from_numpy(a['embeddings'])
   if g.endswith('/mix'):
    f=json.loads((p/'config.json').read_text())['selected']['learned_fraction']
    z=torch.cat([raw*(1-f)**.5,normalize(z)*f**.5],1)
   z=normalize(z)
   b=np.load(p/'ranking.npz');idx=b['indices']
   assert np.array_equal(b['track_ids'],ids) and idx.shape==(len(t),20)
   assert (np.diff(np.sort(idx,1),axis=1)>0).all() and (idx!=np.arange(len(ids))[:,None]).all()
   assert (np.diff(b['cosine'],axis=1)<=0).all()
   for i in range(0,len(t),256):
    scores=(z[i:i+256]@z.T).numpy();np.fill_diagonal(scores[:,i:],-np.inf)
    order=idx[i:i+256]
    np.testing.assert_allclose(b['cosine'][i:i+256],np.take_along_axis(scores,order,1),atol=2e-6)
    np.put_along_axis(scores,order,-np.inf,1)
    assert np.all(scores.max(1)<=b['cosine'][i:i+256,-1]+2e-6)
   h=np.take_along_axis(rel,idx,1);assert np.array_equal(b['hits'],h)
   q=pd.read_csv(p/'queries.csv');assert np.array_equal(ids,q.track_id.values) and np.array_equal(cnt,q.relevant_count.values)
   summary=json.loads((p/'metrics.json').read_text())
   k=np.arange(1,21)
   D=1/np.log2(k+1)
   R=h.cumsum(1)/cnt.clip(min=1)[:,None]
   P=h.cumsum(1)/k
   N=(D*h).cumsum(1)/((k<=cnt[:,None])*D).cumsum(1).clip(min=1)
   ap=(P*h)[:,:10].sum(1)/cnt.clip(1,10)
   assert abs(ap.mean()-summary['MAP@10'])<1e-10
   np.testing.assert_allclose(ap,q['AP@10'],atol=1e-10)
   for m,vals in zip(['P','R','NDCG'],[P,R,N]):
    for n in [5,10,20]:
     name=f'{m}@{n}'
     np.testing.assert_allclose(vals[:,n-1],q[name],atol=1e-10)
     assert abs(vals[:,n-1].mean()-summary[name])<1e-10
   rows.append(dict(model=g,seed=seed,queries=len(t),ranks=idx.size,status='pass'))
  print(g,'pass',flush=True)
 pd.DataFrame(rows).to_csv(root/'replay.csv',index=False)
if __name__=='__main__':run()
