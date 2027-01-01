"""Five independent attention models. Scores computed on frozen test sets."""
from shared import *
from model import Fusion,loss_fn
from collections import Counter
from torch.nn import functional as F
def prepare(name):
 if name=='onion':
  out,t,(_,va,te)=setup('onion')
  labels=t.tags_json.apply(json.loads).tolist()
 else:
  out=root/name;t=pd.read_csv(out/'alignment.csv')
  va=np.flatnonzero(t.in_validation);te=np.flatnonzero(t.split=='test')
  labels=t.cd2_genres.apply(json.loads).tolist()
 state=torch.load(work/('ref_'+name+'.pt'),weights_only=True)
 tr=np.array(state['tr'])
 ids=t.track_id.to_numpy(dtype=str)
 assert list(ids)==state['ids'] and t.track_id.is_unique
 assert t.groupby('artist_id').split.nunique().max()==1
 assert (t.split.values[tr]=='train').all() and (t.split.values[va]=='val').all()
 cnt=Counter(k for i in tr for k in labels[i])
 vocab=sorted(cnt,key=lambda k:(-cnt[k],k))[:512]
 cols={k:i for i,k in enumerate(vocab)}
 # Soft targets normalize only the retained training labels. Rows without a frequent tag have no supervised term.
 y=torch.zeros(len(tr),len(cols))
 for i,j in enumerate(tr):
  for k in labels[j]:
   if k in cols:y[i,cols[k]]=1
 y/=y.sum(1,keepdim=True).clamp_min(1)
 x=state['inputs']
 rv,rt=[truth([labels[i] for i in part],name=='msdi') for part in [va,te]]
 return out,ids,x,tr,va,te,y,vocab,rv,rt
@torch.no_grad()
def infer(net,x,part,variant='full'):
 net.eval()
 batches=[net([v[idx] for v in x],variant) for idx in np.array_split(part,(len(part)+255)//256)]
 logits,w,z=[torch.cat([b[i] for b in batches]) for i in range(3)]
 return {'hidden':z,'sqrt_posterior':(logits*.5).softmax(1),'posterior':logits.softmax(1)},w
def run(name):
 out,ids,x,tr,va,te,y,vocab,rv,rt=prepare(name)
 dims=[v.shape[1] for v in x]
 print(name,len(tr),len(va),len(te),dims,len(vocab),flush=True)
 epochs=5 if name=='onion' else 8
 records=[];diagnostics=[]
 for seed in seeds:
  p=out/f'seed_{seed}';p.mkdir(exist_ok=True)
  torch.manual_seed(seed)
  net=Fusion(dims,len(vocab))
  cfg=dict(seed=seed,train=len(tr),val=len(va),test=len(te),model=str(net),dims=dims,epochs=epochs,batch=256,optimizer='AdamW',lr=.0015,weight_decay=.01,scheduler='cosine',vocabulary=vocab,without_target=int((y.sum(1)==0).sum()),loss='soft label CE + 0.25 auxiliary CE + 0.01 gate L1 deviation',selection='highest validation MAP@10 across epochs and three embedding heads, first maximum',torch=str(torch.__version__),threads=4)
  if not verify:
   dump(p/'config.json',cfg)
   opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
   schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
   history=[];best=-1
   for ep in range(1,epochs+1):
    start=time.perf_counter();net.train();total=0;lr=opt.param_groups[0]['lr']
    for j in torch.randperm(len(tr)).split(256):
     idx=tr[j.numpy()]
     opt.zero_grad(set_to_none=True)
     loss=loss_fn(net([v[idx] for v in x]),y[j])
     assert torch.isfinite(loss)
     loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
     opt.step();total+=float(loss.detach())*len(j)
    schedule.step()
    candidates,_=infer(net,x,va)
    values={k:valmap(z,rv) for k,z in candidates.items()}
    sel=max(values,key=values.get)
    history.append(dict(epoch=ep,lr=lr,loss=total/len(tr),seconds=time.perf_counter()-start,**values))
    pd.DataFrame(history).to_csv(p/'history.csv',index=False)
    print(seed,ep,sel,round(values[sel],6),round(history[-1]['seconds'],1),flush=True)
    if values[sel]>best:
     best=values[sel]
     torch.save(dict(net=net.state_dict(),epoch=ep,representation=sel,val_MAP10=best),p/'best.pt')
  state=torch.load(p/'best.pt',weights_only=True);net.load_state_dict(state['net']);net.eval()
  cand,w=infer(net,x,te)
  rep=state['representation'];z=cand[rep]
  met=save_run(p,z,ids[te],rt,{'weights':w.numpy()})
  records.append(dict(seed=seed,epoch=state['epoch'],representation=rep,val_MAP10=state['val_MAP10'],**met))
  if not verify:
   summarize(out,records)
   batch=[v[te[:128]] for v in x]
   bench(lambda:net(batch)).to_csv(p/'timing.csv',index=False)
   for mode in ['full','drop_audio','drop_lyrics','drop_visual','random_0.2','noise_0.3','no_cross','equal_gate']:
    torch.manual_seed(seed)
    if mode=='full':result=met
    else:result=evaluation(infer(net,x,te,mode)[0][rep],ids[te],rt)
    diagnostics.append(dict(seed=seed,mode=mode,**result))
   pd.DataFrame(diagnostics).to_csv(out/'inference_changes.csv',index=False)
if __name__=='__main__':run(sys.argv[1])
