"""Supplement only: missing objective and two-modality controls on fixed MSD-I."""
import json,numpy as np,pandas as pd,torch,time,sys
from itertools import combinations
from torch import nn
from torch.nn import functional as F
from metrics import evaluation,summarize,truth
from freeze import root,out
torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
folder=out/'msdi_missing';folder.mkdir(exist_ok=True)
seeds=[42,123,456,789,1011]
coefs={'intra':.5,'cross':1.,'triplet':1.,'reconstruction':.3,'balance':.1,'regularization':.0001}
class Attention(nn.Module):
 def __init__(self,n):
  super().__init__();self.n=n
  self.p=nn.ModuleList([nn.Linear(128,64) for _ in range(n)])
  self.att=nn.MultiheadAttention(32,4,batch_first=True)
  self.gate=nn.Sequential(nn.Linear(32*n,32),nn.GELU(),nn.Linear(32,n))
  self.global_layer=nn.TransformerEncoderLayer(32,4,64,.1,'gelu',batch_first=True,norm_first=True)
  self.norm=nn.LayerNorm(32)
  self.decode=nn.Linear(32,n*32)
 def project(self,x):
  return torch.stack([p(a) for p,a in zip(self.p,x)],1).reshape(len(x[0]),self.n,2,32)
 def forward(self,x):
  toks=self.project(x);v=toks.mean(2);n=self.n
  q=v.unsqueeze(2).expand(-1,-1,n-1,-1).reshape(-1,1,32)
  kv=torch.stack([toks.roll(k,1) for k in range(1,n)],2).reshape(-1,2,32)
  c=self.att(q,kv,kv,need_weights=False)[0].view(len(v),n,n-1,32).mean(2)
  w=self.gate(v.flatten(1)).softmax(1)
  s=w[:,:,None]*v+(1-w[:,:,None])*c
  return self.norm(self.global_layer(s)).mean(1),w,v
def objective(net,x,label,variant):
 z,w,v=net(x)
 eye=torch.eye(len(z),dtype=torch.bool)
 I=torch.arange(len(z))
 u=[F.normalize(net.project([F.dropout(a,.15) for a in x]).mean(2),dim=-1).transpose(0,1) for _ in range(2)]
 logits=(u[0]@u[1].transpose(1,2))/.07
 intra=F.cross_entropy(logits.flatten(0,1),I.repeat(net.n))*net.n
 vnorm=F.normalize(v,dim=2)
 cross=0
 for i,j in combinations(range(net.n),2):
  sim=vnorm[:,i]@vnorm[:,j].T/.07
  cross=cross+.5*(F.cross_entropy(sim,I)+F.cross_entropy(sim.T,I))
 d=1-F.normalize(z)@F.normalize(z).T
 pos=(label[:,None]==label)&~eye;neg=~(pos|eye)
 use=pos.any(1)&neg.any(1)
 pick=torch.rand_like(d).masked_fill(~pos,-1).argmax(1,keepdim=True)
 dp=d.gather(1,pick)
 semi=(d>dp)&(d<dp+.3)&neg
 mask=torch.where(semi.any(1,keepdim=True),semi,neg)
 dn=d.masked_fill(~mask,3.).min(1).values
 triplet=(F.relu(dp.flatten()-dn+.3)*use).sum()/use.sum().clamp_min(1)
 recon=(net.decode(z)-v.flatten(1)).square().sum(1).mean()
 bal=(w-1/net.n).abs().sum(1).mean()
 reg=sum(p.weight.square().sum() for p in net.p)+net.att.in_proj_weight.square().sum()+net.att.out_proj.weight.square().sum()
 terms=dict(intra=intra,cross=cross,triplet=triplet,reconstruction=recon,balance=bal,regularization=reg)
 loss=sum(terms[k]*v for k,v in coefs.items() if 'no_'+k!=variant)
 return loss
@torch.no_grad()
def infer(net,x,idx):
 net.eval()
 return net([a[idx] for a in x])[:2]
def main():
 verify='--verify' in sys.argv
 t=pd.read_csv(root/'refinement/msdi/alignment.csv')
 data=torch.load(root/'work/ref_msdi.pt',weights_only=True)
 assert t.track_id.tolist()==data['ids'] and t.groupby('artist_id').split.nunique().max()==1
 tr=torch.tensor(data['tr']);va=np.flatnonzero(t.in_validation);te=np.flatnonzero(t.split=='test')
 assert np.array_equal(tr.numpy(),np.flatnonzero(t.in_fit))
 labels=t.cd2_genres.apply(json.loads).tolist()
 assert all(len(v)==1 for v in labels)
 y=torch.tensor(pd.factorize(t.genre)[0]);assert all(r[0]==k for r,k in zip(labels,t.genre))
 rv,rt=[truth([labels[i] for i in part],True) for part in [va,te]]
 ids=t.track_id.to_numpy(dtype=str)
 pp=folder/'projection.pt'
 if not verify:
  torch.manual_seed(12345);pars=[]
  for a in data['inputs']:
   mu=a[tr].mean(0)
   _,_,V=torch.pca_lowrank(a[tr]-mu,q=144,center=False,niter=3)
   pars.append((mu,V[:,:128].contiguous()))
  torch.save(pars,pp)
 features=[F.normalize((a-mu)@V) for a,(mu,V) in zip(data['inputs'],torch.load(pp,weights_only=True))]
 del data
 for variant in ['full','no_cross','no_triplet','no_reconstruction','no_balance','audio_visual','audio_lyrics']:
  selected={'audio_visual':[0,2],'audio_lyrics':[0,1]}.get(variant,[0,1,2])
  x=[features[i] for i in selected]
  p=folder/variant;p.mkdir(exist_ok=True)
  results=[]
  for seed in seeds:
   torch.manual_seed(seed)
   net=Attention(len(x));d=p/f'seed_{seed}';d.mkdir(exist_ok=True)
   if not verify:
    if (d/'metrics.json').exists():
     state=torch.load(d/'best.pt',weights_only=True)
     results.append(dict(seed=seed,epoch=state['epoch'],val_MAP10=state['val'],**json.loads((d/'metrics.json').read_text())))
     continue
    cfg=dict(seed=seed,variant=variant,indices=selected,epochs=4,batch=256,lr=.001,optimizer='AdamW',weight_decay=.01,schedule='cosine',coefficients={k:0 if 'no_'+k==variant else a for k,a in coefs.items()},selection='earliest highest validation MAP@10',torch=str(torch.__version__),model=str(net))
    (d/'config.json').write_text(json.dumps(cfg,indent=2))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,4)
    hist=[];best=-1
    for ep in range(1,5):
     net.train();total=0;start=time.perf_counter();lr=opt.param_groups[0]['lr']
     for j in tr[torch.randperm(len(tr))].split(256):
      opt.zero_grad(set_to_none=True);loss=objective(net,[a[j] for a in x],y[j],variant)
      assert torch.isfinite(loss);loss.backward();opt.step();total+=loss.item()*len(j)
     sched.step()
     z,_=infer(net,x,va);s=F.normalize(z)@F.normalize(z).T;s.fill_diagonal_(-torch.inf)
     hits=np.take_along_axis(rv,s.topk(10,dim=1).indices.numpy(),1)
     val=float(((hits.cumsum(1)*hits/np.arange(1,11)).sum(1)/rv.sum(1).clip(1,10)).mean())
     hist.append(dict(epoch=ep,lr=lr,train_loss=total/len(tr),validation_MAP10=val,seconds=time.perf_counter()-start))
     pd.DataFrame(hist).to_csv(d/'history.csv',index=False)
     if val>best:
      best=val;torch.save(dict(net=net.state_dict(),epoch=ep,val=val),d/'best.pt')
   state=torch.load(d/'best.pt',weights_only=True)
   net.load_state_dict(state['net']);z,w=infer(net,x,te)
   met=evaluation(z,ids[te],rt,None if verify else d)
   if verify:
    a=np.load(d/'test_embeddings.npz')
    assert np.array_equal(a['track_ids'],ids[te])
    np.testing.assert_allclose(a['embeddings'],z.numpy(),atol=1e-6)
    np.testing.assert_allclose(a['weights'],w.numpy(),atol=1e-6)
    assert met==json.loads((d/'metrics.json').read_text())
   else:
    np.savez_compressed(d/'test_embeddings.npz',track_ids=ids[te],embeddings=z.numpy(),weights=w.numpy())
   results.append(dict(seed=seed,epoch=state['epoch'],val_MAP10=state['val'],**met))
   print(variant,seed,met['MAP@10'],'verified' if verify else 'fit',flush=True)
   if not verify:summarize(p,results)
if __name__=='__main__':main()
