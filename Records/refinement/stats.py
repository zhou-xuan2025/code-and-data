"""Descriptive seed-paired differences. Conditional on a single fixed split."""
from shared import *
from scipy.stats import ttest_rel,t as student
from itertools import product
metrics=['MAP@10','NDCG@10','P@10','R@10']
groups=['msd','msdi','onion','msdi/mix','onion/mix']+['msdi/retrained/'+k for k in ['concat','no_cross','equal_gate']]
def read(key):
 o=root/key
 if key=='old':o=base/'verification/new_msd'
 elif key=='compact':o=base/'verification/new_onion'
 df=pd.read_csv(o/'seeds.csv').set_index('seed')
 assert set(df.index)==set(seeds)
 return df.loc[seeds,metrics]
def report():
 rows=[]
 for name in groups:
  avg=read(name)
  q=pd.read_csv(root/name/'seed_42/queries.csv')
  cnt=q.relevant_count.values
  rows.append(dict(experiment=name,queries=len(cnt),no_positive=int((cnt==0).sum()),avg_relevant=cnt.mean(),ceiling_R10=np.mean(cnt.clip(max=10)/cnt.clip(min=1)),**avg.mean().to_dict(),**{k+'_sd':v for k,v in avg.std().items()}))
 pd.DataFrame(rows).to_csv(root/'comparison.csv',index=False)
 pairs=[('msd','old'),('onion','compact'),('msdi','msdi/retrained/concat'),('msdi','msdi/retrained/no_cross'),('msdi','msdi/retrained/equal_gate'),('msdi/mix','msdi'),('onion/mix','onion')]
 tests=[]
 for (left,right),k in product(pairs,metrics):
  a=read(left)[k]; b=read(right)[k]; diff=a-b
  ci=student.ppf(.975,4)*diff.std()/np.sqrt(5)
  test=ttest_rel(a,b)
  tests.append(dict(left=left,right=right,metric=k,**{f'diff_{s}':diff[s] for s in seeds},mean_diff=diff.mean(),sd_diff=diff.std(),ci95_low=diff.mean()-ci,ci95_high=diff.mean()+ci,t=test.statistic,df=4,p_raw=test.pvalue,p_bonferroni=min(test.pvalue*len(pairs)*len(metrics),1)))
 pd.DataFrame(tests).to_csv(root/'exploratory_paired.csv',index=False)
 for name in ['msdi','onion']:
  df=pd.read_csv(root/name/'inference_changes.csv')
  assert len(df)==40
  df.groupby('mode')[metrics].agg(['mean','std']).to_csv(root/name/'perturbation_summary.csv')
 out=[]
 for g in groups:
  for s in seeds:
   p=root/g/f'seed_{s}'
   df=pd.read_csv(p/'ndcg.csv')
   assert np.isclose(df.NDCG.iloc[9],read(g).loc[s,'NDCG@10'])
   for k,v in df.to_numpy():out.append(dict(model=g,seed=s,k=int(k),ndcg=v))
 pd.DataFrame(out).to_csv(root/'ndcg_by_seed.csv',index=False)
if __name__=='__main__':report()
