"""Each method produces just one list per seed and query, then two separate evaluations."""
from fusion_check import *
def verify_labels(key,rel,n):
 labels=tags(key,ix['test'])
 sets=[set(x) for x in labels]
 ref=np.array([[i!=j and labels[i][0]==labels[j][0] and 2*len(x&y)>=len(x|y) for j,y in enumerate(sets)] for i,x in enumerate(sets)])
 np.testing.assert_array_equal(ref,rel)
 np.testing.assert_array_equal(ref.sum(1),n)
def main():
 verify='--verify' in sys.argv
 cfg=json.loads((HERE/'selection.json').read_text())
 assert cfg['source_sha256']==digest(out/'selection.json')
 part='test'
 true=truth(part)
 for k,(rel,n) in true.items():verify_labels(k,rel,n)
 ids=t.track_id.iloc[ix[part]].to_numpy(str)
 assert len(ids)==2112
 records=[];allq={}
 def store(df,name):
  if verify:pd.testing.assert_frame_equal(df.reset_index(drop=True),pd.read_csv(HERE/name),check_dtype=False,atol=1e-12,rtol=1e-12)
  else:df.to_csv(HERE/name,index=False)
 for seed in seeds:
  a,b=sim_for(part,seed);v=views(a,b)
  methods={}
  for key,path,sc in [('second',folder/'mix'/f'seed_{seed}'/'ranking.npz',a),('fourth',out/'supplementary/catalog'/f'seed_{seed}'/'top10.npz',b),('fourth_fixed',out/'fixed/catalog'/f'seed_{seed}'/'top10.npz',None)]:
   f=np.load(path);np.testing.assert_array_equal(f['track_ids' if key=='second' else 'ids'],ids)
   r=f['indices'][:,:10].copy()
   if sc is not None:
    rr=ranking(sc)
    np.testing.assert_allclose(np.take_along_axis(sc.numpy(),r,1),np.take_along_axis(sc.numpy(),rr,1),atol=1e-5)
    if key=='fourth':np.testing.assert_array_equal(rr,r)
   methods[key]=r
  payload={'track_ids':ids}
  for key in ['linear','selected']:
   sc=mix(v,cfg[key])
   rr=ranking(sc)
   methods[key]=rr
   payload[key+'_score']=np.take_along_axis(sc.numpy(),rr,1)
  queries={'track_id':ids,'artist_id':t.artist_id.iloc[ix[part]].to_numpy(str)}
  for name,r in methods.items():
   assert (r>=0).all() and (r<len(ids)).all() and (r!=np.arange(len(ids))[:,None]).all() and (np.diff(np.sort(r,axis=1),axis=1)>0).all()
   payload[name+'_indices']=r.astype('int32')
   for mode in MODES:
    rel,n=true[mode]
    h=np.take_along_axis(rel,r,1)
    score=metrics(r,true[mode])
    payload[mode+'_'+name+'_hits']=h
    allq.setdefault((mode,name),[]).append(score)
    queries[mode+'_positives']=n
    for j,k in enumerate(M):queries[mode+'_'+name+'_'+k]=score[:,j]
    records.append(dict(seed=seed,protocol=mode,method=name,**dict(zip(M,score.mean(0)))))
    if name=='second' and mode=='fixed':
     saved=json.loads((folder/'mix'/f'seed_{seed}'/'metrics.json').read_text())
     np.testing.assert_allclose([saved[k] for k in M],score.mean(0),atol=1e-12)
    if (name,mode) in [('fourth','supplementary'),('fourth_fixed','fixed')]:
     saved=pd.read_csv(out/mode/'catalog'/f'seed_{seed}'/'queries.csv')
     np.testing.assert_allclose(saved.R10,score[:,3],atol=1e-12)
  npz=HERE/f'seed_{seed}.npz'
  if verify:
   old=np.load(npz)
   for k,val in payload.items():np.testing.assert_array_equal(old[k],val)
  else:np.savez_compressed(npz,**payload)
  store(pd.DataFrame(queries),f'queries_{seed}.csv.gz')
  print(seed,records[-1],flush=True)
  del v
 store(pd.DataFrame(records),'seeds.csv')
 summary=[];deltas=[]
 groups,artists=pd.factorize(t.artist_id.iloc[ix[part]])
 counts=np.bincount(groups)
 g=np.random.default_rng(581).multinomial(len(artists),np.full(len(artists),1/len(artists)),size=5000)
 for (mode,name),x in allq.items():
  avg=np.mean(x,axis=1)
  summary.append(dict(protocol=mode,method=name,queries=len(ids),zero=int(sum(true[mode][1]==0)),**dict(zip(M,avg.mean(0))),**dict(zip([k+'_sd' for k in M],avg.std(0,ddof=1)))))
  if name=='selected':
   for ref in ['second','fourth','fourth_fixed','linear']:
    dif=np.mean(x,axis=0)-np.mean(allq[(mode,ref)],axis=0)
    val=np.array([np.bincount(groups,weights=a) for a in dif.T]).T
    lo,hi=np.quantile(g@val/(g@counts)[:,None],[.025,.975],axis=0)
    for j,k in enumerate(M):
     deltas.append(dict(protocol=mode,method=name,reference=ref,metric=k,delta=dif[:,j].mean(),lo=lo[j],hi=hi[j]))
 store(pd.DataFrame(summary),'summary.csv')
 store(pd.DataFrame(deltas),'paired.csv')
 print(pd.DataFrame(summary).round(6).to_string(index=False))
if __name__=='__main__':
 with threadpool_limits(limits=4):main()
