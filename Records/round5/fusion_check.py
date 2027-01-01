"""Frozen-model score fusion on MSD-I. No annotation is an input to the scoring functions."""
import json, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'round4/package/blocks.pt').is_file())
sys.path.insert(0,str(ROOT/'round4/package'))
from recall import build, combine, relevance, t, ix, seeds, out, folder, tags
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
CFG=json.loads((out/'selection.json').read_text())
M=['MAP@10','NDCG@10','P@10','R@10']
MODES=['fixed','supplementary']
A=[0,.005,.01,.02,.04,.06,.08,.1,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9,1.]
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,data):p.write_text(json.dumps(data,indent=2),encoding='utf8')
def ranking(s):
 y=s.clone();y.fill_diagonal_(-torch.inf)
 v,j=y.topk(11,dim=1)
 # Resolve exact ties deterministically by original row order.
 tied=(v[:,:10]==v[:,1:]).any(1)
 if tied.any():j[tied]=torch.argsort(y[tied],descending=True,stable=True,dim=1)[:,:11]
 return j[:,:10].numpy().copy()
def truth(part):
 x={}
 for key in MODES:
  rel=relevance(key,part).numpy()
  n=rel.sum(1,dtype=np.int64)
  x[key]=(rel,n)
 return x
def metrics(r,truth):
 rel,n=truth
 h=np.take_along_axis(rel,r,1)
 k=np.arange(1,11);w=1/np.log2(1+k)
 ap=((h.cumsum(1)*h/k).sum(1)/n.clip(1,10))
 nd=(h*w).sum(1)/((k<=n[:,None])*w).sum(1).clip(min=1)
 return np.stack([ap,nd,h.mean(1),h.sum(1)/n.clip(1)],1)
def sim_for(part,seed):
 q=build('supplementary',part,seed)[0]
 a=q['baseline'].clone()
 b=combine(q,CFG['supplementary']['catalog']['weights'])
 a.fill_diagonal_(0);b.fill_diagonal_(0)
 return a,b
def views(a,b):
 # Expand similarity using normalized soft neighborhoods in the same gallery.
 def soft(s,k):
  x=s.clone();x.fill_diagonal_(-torch.inf)
  w,j=x.topk(k,dim=1)
  return torch.zeros_like(x).scatter_(1,j,(8*w).softmax(1))
 ans={'second':a,'fourth':b,'agreement':a.clamp_min(0)*b.clamp_min(0),'combined_neighbors':soft(b,15)@soft(a,15).T}
 for k in [5,15,40]:
  W=soft(b,k)
  u=torch.nn.functional.normalize(W)
  ans[f'shared{k}']=u@u.T
  ans[f'query{k}']=W@b
  ans[f'item{k}']=ans[f'query{k}'].T.contiguous()
  ans[f'both{k}']=ans[f'query{k}']@W.T
  ans[f'cross{k}']=W@a
  ans[f'cross_item{k}']=ans[f'cross{k}'].T.contiguous()
  central=(b*W).sum(1)
  ans[f'density{k}']=central[None,:].expand_as(b)
  ans[f'penalty{k}']=-ans[f'density{k}']
  ans[f'cross_query{k}']=soft(a,k)@b
  ans[f'relative{k}']=b/(.1+central[None,:])
  ans[f'popular{k}']=(b*central[None,:])
  ans[f'degree{k}']=W.sum(0).log1p()[None,:].expand_as(b)/4
 return ans
def mix(v,w):
 return sum(v[k]*p for k,p in w.items() if p>0)
def evaluate_validation():
 rel=truth('val')
 # Build the two parent scores for every seed before using validation labels.
 parents=[sim_for('val',s) for s in seeds]
 means=[sum(s[i] for s in parents)/len(seeds) for i in (0,1)]
 v=views(*means)
 def measure(S):
  r=ranking(S)
  return np.concatenate([metrics(r,rel[m]).mean(0) for m in MODES])
 log=[]
 def add(family,w):
  vals=measure(mix(v,w))
  log.append((family,w,vals))
  return vals
 for alpha in A:
  add('linear',{'second':alpha,'fourth':1-alpha})
 # Retain a genuine Round 2 component even when the best endpoint is Round 4.
 def eligible(w):return w.get('second',0)>0 and w.get('fourth',0)>=.05
 def quality(x):return float(x[4:7].mean())
 def priority(item):
  _,w,x=item
  return (x[7]>=log[0][2][7] and np.all(x[:3]>=log[len(A)-1][2][:3]),quality(x),x[7])
 base=max([r for r in log if eligible(r[1])],key=priority)
 linear=base[1]
 print('linear',base,flush=True)
 for step,amount in enumerate([.35,.2,.1,.05,.025,.01],1):
  options=[base]
  for name in v:
   trial={n:x*(1-amount) for n,x in base[1].items()}
   trial[name]=trial.get(name,0)+amount
   if eligible(trial):
    add(f'neighborhood_{step}',trial)
    options.append(log[-1])
  base=max(options,key=priority)
  print(step,base,flush=True)
 # Re-evaluate a shortlist by averaging validation metrics over individual seeds.
 picks=[('linear',linear),('neighborhood',base[1])]
 for fam in sorted({r[0] for r in log if r[0]!='linear'}):
  picks.extend([('neighborhood',w) for _,w,_ in sorted([r for r in log if r[0]==fam],key=priority,reverse=True)[:2]])
 picks+=[('linear',w) for fam,w,x in log if fam=='linear' and eligible(w)]
 unique={json.dumps(w):(k,w) for k,w in picks}
 picks=[('endpoint',{'second':1.}),('endpoint',{'fourth':1.})]+list(unique.values())
 vals=[]
 for a,b in parents:
  X=views(a,b)
  vals.append(np.stack([measure(mix(X,w)) for _,w in picks]))
  del X
 avg=np.mean(vals,0)
 def ok(x):
  return bool((x[7]>=avg[1,7]) and np.all(x[:3]>=avg[0,:3]))
 def best(inds):
  good=[i for i in inds if ok(avg[i])]
  if good:return max(good,key=lambda i:quality(avg[i]))
  return max(inds,key=lambda i:(avg[i,7],quality(avg[i])))
 lidx=best([i for i,(k,w) in enumerate(picks) if k=='linear'])
 winner=best(list(range(2,len(picks))))
 cfg=dict(single_target=avg[0,:3].tolist(),multi_recall_target=avg[1,7],linear=picks[lidx][1],selected=picks[winner][1],selected_type=picks[winner][0],validation_mean=avg[winner].tolist(),passed_validation=ok(avg[winner]),seeds=seeds,source_sha256=digest(out/'selection.json'))
 def frame(log):
  return pd.DataFrame([dict(family=k,weights=json.dumps(w),**dict(zip([m+'_'+p for m in MODES for p in M],x))) for k,w,x in log])
 frame(log).to_csv(HERE/'search.csv',index=False)
 df=frame([(name,w,x) for (name,w),x in zip(picks,avg)])
 df['passes_guard']=[ok(x) for x in avg];df['selected']=df.index==winner
 df.to_csv(HERE/'validation.csv',index=False)
 dump(HERE/'selection.json',cfg)
 print('locked',cfg,flush=True)
if __name__=='__main__' and '--select' in sys.argv:
 with threadpool_limits(limits=4):evaluate_validation()

