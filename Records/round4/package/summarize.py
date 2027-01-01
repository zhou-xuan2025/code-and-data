"""Recalculate the recall denominator by set intersection and pair queries within artist clusters."""
import pandas as pd,numpy as np,json
from freeze import out,root
from prepare import tags,t,ix,folder,seeds
part=ix['test']
f=t.iloc[part]
c,artists=pd.factorize(f.artist_id)
size=np.bincount(c)
g=np.random.default_rng(414).multinomial(len(size),np.full(len(size),1/len(size)),size=5000)
summaries=[]
for mode in ['fixed','supplementary']:
 labels=tags(mode,part)
 sets=list(map(set,labels))
 rel=np.array([[i!=j and labels[i][0]==labels[j][0] and 2*len(a&b)>=len(a|b) for j,b in enumerate(sets)] for i,a in enumerate(sets)],dtype=bool)
 count=rel.sum(1)
 den=count.clip(1)
 ceiling=float((count.clip(max=10)/den).mean())
 table=pd.read_csv(out/'seeds.csv')
 track=pd.DataFrame(dict(track_id=f.track_id.values,artist_id=f.artist_id.values,positive_count=count))
 for branch in ['baseline','content','expanded','catalog']:
  results=[];same=[]
  for s in seeds:
   p=out/mode/branch/f'seed_{s}'
   v=np.load(p/'top10.npz')
   np.testing.assert_array_equal(v['ids'],f.track_id.to_numpy(str))
   r=v['indices']
   assert not (r==np.arange(len(r))[:,None]).any() and (np.diff(np.sort(r,1),axis=1)>0).all()
   hits=np.take_along_axis(rel,r,1)
   np.testing.assert_array_equal(hits,v['hits'])
   rec=hits.sum(1)/den
   np.testing.assert_allclose(rec,pd.read_csv(p/'queries.csv').R10,atol=1e-12)
   row=table[(table.branch==branch)&(table['mode']==mode)&(table.seed==s)].iloc[0]
   np.testing.assert_allclose(row.R10,rec.mean(),atol=1e-12)
   same.append((c[r]==c[:,None]).mean())
   results.append(rec)
  avg=np.mean(results,axis=0)
  track[branch]=avg
  if branch=='baseline':base=avg
  delta=avg-base
  boot=g@np.bincount(c,weights=delta)/(g@size)
  lo,hi=np.quantile(boot,[.025,.975])
  summaries.append(dict(protocol=mode,method=branch,queries=len(avg),no_positive=int((count==0).sum()),mean_relevant=count.mean(),median_relevant=np.median(count),ceiling=ceiling,R10=avg.mean(),sd=np.std(np.mean(results,1),ddof=1),delta=delta.mean(),lower=lo,upper=hi,share_of_0389=avg.mean()/.389,share_of_ceiling=avg.mean()/ceiling,same_artist_top10=np.mean(same)))
 track.to_csv(out/f'{mode}_comparison_by_track.csv',index=False)
summary=pd.DataFrame(summaries)
summary.to_csv(out/'summary.csv',index=False)
print(summary.round(6).to_string(index=False))
