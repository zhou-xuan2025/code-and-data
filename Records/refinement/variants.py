"""Retrained MSD-I controls. All keep the same train/val/test sets and representation selection rule."""
from fusion import *
from torch import nn
torch.set_num_threads(3)
class Variant(Fusion):
 def __init__(self,dims,n,mode):
  super().__init__(dims,n)
  self.mode=mode
  if mode=='equal_gate':del self.gate
  elif mode=='no_cross':del self.cross
  elif mode=='concat':
   del self.gate,self.cross,self.layers
   self.merge=nn.Sequential(nn.Linear(192,128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,64))
 def forward(self,x):
  b=len(x[0])
  toks=torch.stack([p(v).reshape(b,2,-1) for p,v in zip(self.proj,x)],1)
  v=toks.mean(2)
  w=self.gate(v.flatten(1)).softmax(1) if hasattr(self,'gate') else torch.full((b,3),1/3)
  if self.mode=='concat':
   z=self.norm(self.merge(v.flatten(1)))
  else:
   r=torch.zeros_like(v)
   if hasattr(self,'cross'):
    q=v[:,:,None,:].expand(-1,-1,2,-1).reshape(b*6,1,-1)
    kv=torch.stack((toks.roll(1,1),toks.roll(2,1)),2).reshape(b*6,2,-1)
    r=self.cross(q,kv,kv,need_weights=False)[0].reshape(b,3,2,-1).mean(2)
   z=self.norm(self.layers(w.unsqueeze(2)*3*v+r).mean(1))
  return self.output(z),w,z,self.aux(v)
@torch.no_grad()
def predict(net,x,part):
 net.eval()
 batches=[net([v[idx] for v in x]) for idx in np.array_split(part,(len(part)+255)//256)]
 logits,w,z=[torch.cat([b[i] for b in batches]) for i in range(3)]
 return {'hidden':z,'sqrt_posterior':(logits*.5).softmax(1),'posterior':logits.softmax(1)},w
def main():
 parent,ids,x,tr,va,te,y,vocab,rv,rt=prepare('msdi')
 dims=[v.shape[1] for v in x]
 for mode in ['concat','no_cross','equal_gate']:
  out=parent/'retrained'/mode
  results=[]
  for seed in seeds:
   p=out/f'seed_{seed}';p.mkdir(parents=True,exist_ok=True)
   torch.manual_seed(seed)
   model=Variant(dims,len(vocab),mode)
   if not verify:
    dump(p/'config.json',dict(variant=mode,seed=seed,model=str(model),batch=256,epochs=8,lr=.0015,optimizer='AdamW',weight_decay=.01,scheduler='cosine',threads=3,vocab=vocab,selection='max validation MAP@10 over epoch and head, earliest tie'))
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8)
    best=-1;history=[]
    for ep in range(1,9):
     start=time.perf_counter();model.train();loss_sum=0;lr=opt.param_groups[0]['lr']
     for j in torch.randperm(len(tr)).split(256):
      idx=tr[j.numpy()]
      opt.zero_grad(set_to_none=True)
      loss=loss_fn(model([v[idx] for v in x]),y[j])
      assert torch.isfinite(loss)
      loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
      loss_sum+=float(loss.detach())*len(j)
     sched.step()
     metrics={k:valmap(v,rv) for k,v in predict(model,x,va)[0].items()}
     sel=max(metrics,key=metrics.get)
     history.append(dict(epoch=ep,lr=lr,loss=loss_sum/len(tr),seconds=time.perf_counter()-start,**metrics))
     pd.DataFrame(history).to_csv(p/'history.csv',index=False)
     if metrics[sel]>best:
      best=metrics[sel]
      torch.save(dict(net=model.state_dict(),epoch=ep,representation=sel,val_MAP10=best),p/'best.pt')
   state=torch.load(p/'best.pt',weights_only=True);model.load_state_dict(state['net'])
   representations,w=predict(model,x,te)
   z=representations[state['representation']]
   scores=save_run(p,z,ids[te],rt,{'weights':w.numpy()})
   print(mode,seed,state['epoch'],scores['MAP@10'],flush=True)
   results.append(dict(seed=seed,epoch=state['epoch'],representation=state['representation'],val_MAP10=state['val_MAP10'],**scores))
   if not verify:
    summarize(out,results)
    batch=[v[te[:128]] for v in x]
    bench(lambda:model(batch)).to_csv(p/'timing.csv',index=False)
if __name__=='__main__':main()
