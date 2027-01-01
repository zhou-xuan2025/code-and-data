"""Comparable CPU-only forward timing. Run after training and validation jobs have closed."""
from variants import *
torch.set_num_threads(4)
parent,ids,x,tr,va,te,y,vocab,rv,rt=prepare('msdi')
dims=[v.shape[1] for v in x]
rows=[]
for seed in seeds:
 for mode in ['full','concat','no_cross','equal_gate']:
  p=parent if mode=='full' else parent/'retrained'/mode
  net=Fusion(dims,len(vocab)) if mode=='full' else Variant(dims,len(vocab),mode)
  net.load_state_dict(torch.load(p/f'seed_{seed}'/'best.pt',weights_only=True)['net']);net.eval()
  batch=[v[te[:128]] for v in x]
  r=bench(lambda:net(batch))
  r['variant']=mode;r['seed']=seed;r['params']=sum(v.numel() for v in net.parameters())
  rows.append(r)
df=pd.concat(rows,ignore_index=True)
df['ms_per_item']=df.ms_per_128_cpu/128
df.to_csv(parent/'cpu_raw.csv',index=False)
df.groupby('variant').agg(params=('params','first'),median_ms_per_item=('ms_per_item','median'),mean_ms_per_item=('ms_per_item','mean'),n_batches=('ms_per_item','size')).to_csv(parent/'cpu_summary.csv')
