"""Matched seeds and fixed-gallery query-cluster bootstrap. No test selection."""
import pandas as pd,numpy as np,json
from scipy import stats
from freeze import root,out
o=out/'onion'
m=out/'msdi_missing'
modes={'round2_mix':root/'refinement/onion/mix',**{k:o/k for k in ['content','descriptors','metadata','listening_auxiliary','side']}}
variants={p.name:p for p in sorted(m.iterdir()) if p.is_dir()}
seeds=[42,123,456,789,1011]
cols=['MAP@10','NDCG@10','P@10','R@10']
qcols=['AP@10',*cols[1:]]
def table(paths,dest):
 rows=[]
 for name,p in paths.items():
  df=pd.read_csv(p/'seeds.csv').set_index('seed').loc[seeds]
  rows.append(dict(method=name,queries=int(df.queries.iloc[0]),**df[cols].mean().to_dict(),**{c+'_sd':df[c].std() for c in cols}))
 frame=pd.DataFrame(rows)
 frame.to_csv(out/dest,index=False)
 print(frame.round(5).to_string(index=False))
table(modes,'onion_comparison.csv')
table(variants,'msdi_comparison.csv')
def paired():
 a=pd.read_csv(m/'full/seeds.csv').set_index('seed')
 records=[]
 for k,d in variants.items():
  if k=='full':continue
  b=pd.read_csv(d/'seeds.csv').set_index('seed')
  delta=(b['MAP@10']-a['MAP@10']).loc[seeds]
  ci=stats.t.interval(.95,4,loc=delta.mean(),scale=stats.sem(delta))
  test=stats.ttest_1samp(delta,0)
  records.append(dict(variant=k,mean_delta=delta.mean(),sd=delta.std(),lower=ci[0],upper=ci[1],t=test.statistic,p=test.pvalue,**{str(i):delta[i] for i in seeds}))
 df=pd.DataFrame(records).sort_values('p')
 df['holm_p']=np.minimum(1.,(df.p*np.arange(len(df),0,-1)).cummax())
 df.to_csv(out/'msdi_paired.csv',index=False)
paired()
f=pd.read_csv(o/'fixed_test.csv')
code,artists=pd.factorize(f.artist_id)
cnt=np.bincount(code)
rel=pd.read_csv(o/'content/seed_42/queries.csv').relevant.to_numpy()
L=np.load(o/'listener_gram.npz')['gram']
ex=dict(artists=len(artists),queries=len(f),zero=int(sum(rel==0)),fewer_than_ten=int(sum(rel<10)),singletons=int(sum(cnt==1)),
        ideal_MAP10=float((rel>0).mean()),ideal_NDCG10=float((rel>0).mean()),ideal_P10=float(np.minimum(rel,10).mean()/10),ideal_R10=float(np.mean(np.minimum(rel,10)/np.maximum(rel,1))))
(out/'limits.json').write_text(json.dumps(ex,indent=2))
print(ex)
g=np.random.default_rng(318).multinomial(len(cnt),np.full(len(cnt),1/len(cnt)),size=5000)
def scores(d):
 z=[]
 for s in seeds:
  a=pd.read_csv(d/f'seed_{s}'/'queries.csv')
  assert a.track_id.equals(f.track_id)
  np.testing.assert_array_equal(a.iloc[:,1],rel)
  z.append(a[qcols].to_numpy())
 return np.mean(z,axis=0)
means={k:scores(d) for k,d in modes.items()}
pairs=[('descriptors','round2_mix'),('descriptors','content'),('metadata','content'),('listening_auxiliary','metadata'),('side','listening_auxiliary'),('side','round2_mix')]
records=[]
for a,b in pairs:
 delta=means[a]-means[b]
 totals=np.stack([np.bincount(code,weights=s) for s in delta.T],axis=1)
 draws=g@totals/(g@cnt)[:,None]
 lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
 for j,c in enumerate(cols):records.append(dict(method=a,reference=b,metric=c,delta=delta[:,j].mean(),lower=lo[j],upper=hi[j]))
pd.DataFrame(records).to_csv(out/'onion_paired.csv',index=False)
diagnostics=[]
users=None
import torch
users=torch.load(o/'pair_inputs.pt',weights_only=True)['users'].numpy()
assert np.sum(users>0)==2367
for k,d in modes.items():
 artist=f.artist_id.to_numpy()
 hit=[]
 for s in seeds:
  r=np.load(d/f'seed_{s}'/'ranking.npz')['indices'][:,:10]
  hit.append((artist[r]==artist[:,None]).mean(axis=1))
 for name,mask in [('all',np.ones(len(code),bool)),('with_profile',users>0),('no_profile',users==0),('single_artist_track',cnt[code]==1),('multiple_artist_tracks',cnt[code]>1)]:
  diagnostics.append(dict(method=k,group=name,queries=int(mask.sum()),same_artist_fraction=np.mean(hit,0)[mask].mean(),**dict(zip(cols,means[k][mask].mean(0)))))
pd.DataFrame(diagnostics).to_csv(out/'onion_subgroups.csv',index=False)
