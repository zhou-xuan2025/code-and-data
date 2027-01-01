"""Post-hoc sensitivity analysis. Lock the Round 4 multi-label top-ten membership, only reorder."""
from fusion_check import *
def inputs(part,seed):
 a,b=sim_for(part,seed)
 v=views(a,b)
 # Recompute the first stage without labels, verify all stored test memberships.
 r=ranking(b)
 if part=='test':
  f=np.load(out/'supplementary/catalog'/f'seed_{seed}'/'top10.npz')
  np.testing.assert_array_equal(f['ids'],t.track_id.iloc[ix[part]].to_numpy(str))
  np.testing.assert_array_equal(r,f['indices'])
 return r,{k:np.take_along_axis(s.numpy(),r,1).copy() for k,s in v.items()}
def reorder(data,w):
 r,s=data
 z=sum(s[k]*v for k,v in w.items())
 order=np.argsort(-z,axis=1,kind='stable')
 ranked=np.take_along_axis(r,order,1)
 assert np.array_equal(np.sort(ranked,1),np.sort(r,1))
 return ranked,np.take_along_axis(z,order,1)
def search():
 tr=truth('val')
 data=[inputs('val',s) for s in seeds]
 log=[]
 def evalw(w,stage):
  score=[]
  for d in data:
   order,_=reorder(d,w)
   score.append(metrics(order,tr['supplementary']).mean(0))
  u=np.mean(score,0)
  log.append(dict(stage=stage,weights=json.dumps(w),**dict(zip(M,u)),objective=u[:2].mean()))
  return u[:2].mean(),w
 ref=evalw({'fourth':1.},'parent')
 linear=max([evalw({'second':p,'fourth':1-p},'linear') for p in A[1:]],key=lambda x:x[0])
 best=linear
 for step,frac in enumerate([.4,.2,.1,.05,.025,.01],1):
  opts=[best]
  for k in data[0][1]:
   w={key:val*(1-frac) for key,val in best[1].items()}
   w[k]=w.get(k,0)+frac
   opts.append(evalw(w,step))
  best=max(opts,key=lambda x:x[0])
  print(step,best,flush=True)
 grid=pd.DataFrame(log)
 assert np.ptp(grid['P@10'].values)<1e-12 and np.ptp(grid['R@10'].values)<1e-12
 grid.to_csv(HERE/'order_grid.csv',index=False)
 dump(HERE/'order_selection.json',dict(parent_objective=ref[0],linear=linear[1],selected=best[1],objective=best[0],validation_gain=best[0]-ref[0]))
def test(verify):
 cfg=json.loads((HERE/'order_selection.json').read_text())
 rel=truth('test');ids=t.track_id.iloc[ix['test']].to_numpy(str)
 def store(df,name):
  if verify:pd.testing.assert_frame_equal(df.reset_index(drop=True),pd.read_csv(HERE/name),check_dtype=False,atol=1e-12,rtol=1e-12)
  else:df.to_csv(HERE/name,index=False)
 stats=[];details={}
 for s in seeds:
  d=inputs('test',s); payload={'track_ids':ids}
  query={'track_id':ids}
  for method,weights in [('parent',{'fourth':1.}),('top_linear',cfg['linear']),('top_selected',cfg['selected'])]:
   idx,score=reorder(d,weights)
   payload[method+'_indices']=idx.astype('int32');payload[method+'_score']=score
   for mode,(mat,cnt) in rel.items():
    met=metrics(idx,(mat,cnt))
    details.setdefault((mode,method),[]).append(met)
    np.testing.assert_array_equal(met[:,2:],details[mode,'parent'][-1][:,2:])
    stats.append(dict(seed=s,protocol=mode,method=method,reordered=int(np.any(idx!=d[0],axis=1).sum()),**dict(zip(M,met.mean(0)))))
    payload[mode+'_'+method+'_hits']=np.take_along_axis(mat,idx,1)
    query[mode+'_relevant']=cnt
    for k,x in zip(M,met.T):query[mode+'_'+method+'_'+k]=x
  f=HERE/f'order_{s}.npz'
  if verify:
   old=np.load(f)
   for k,v in payload.items():np.testing.assert_array_equal(v,old[k])
  else:np.savez_compressed(f,**payload)
  store(pd.DataFrame(query),f'order_queries_{s}.csv.gz')
  print(stats[-1],flush=True)
 store(pd.DataFrame(stats),'order_seeds.csv')
 rows=[];changes=[]
 groups,artists=pd.factorize(t.artist_id.iloc[ix['test']])
 n=np.bincount(groups);g=np.random.default_rng(581).multinomial(len(artists),np.full(len(artists),1/len(artists)),size=5000)
 for (mode,key),x in details.items():
  mean=np.mean(x,1)
  rows.append(dict(protocol=mode,method=key,**dict(zip(M,mean.mean(0))),**dict(zip([k+'_sd' for k in M],mean.std(0,ddof=1)))))
  diff=np.mean(x,0)-np.mean(details[mode,'parent'],0)
  w=np.stack([np.bincount(groups,weights=b) for b in diff.T],axis=1)
  lo,hi=np.quantile((g@w)/(g@n)[:,None],[.025,.975],axis=0)
  for k,a,b,c in zip(M,diff.mean(0),lo,hi):
   changes.append(dict(protocol=mode,method=key,reference='parent',metric=k,delta=a,lo=b,hi=c))
 store(pd.DataFrame(rows),'order_summary.csv')
 store(pd.DataFrame(changes),'order_paired.csv')
 print(pd.DataFrame(rows).round(6).to_string(index=False))
if __name__=='__main__':
 with threadpool_limits(limits=4):
  if '--select' in sys.argv:search()
  else:test('--verify' in sys.argv)
