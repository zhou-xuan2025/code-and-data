"""Fixed MSD test split. Remove training overlaps, train a classifier, choose representation on validation only."""
from shared import *
from torch import nn
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfTransformer
import hashlib
out,t,(tr,va,te)=setup('msd')
x=load_npz(work/'bow.npz');x.sort_indices()
hashes=[hashlib.sha256(x.indices[i:j].tobytes()+x.data[i:j].tobytes()).hexdigest() for i,j in zip(x.indptr[:-1],x.indptr[1:])]
tr=sanitize(out,t,tr,va,te,{'bow':hashes})
tf=TfidfTransformer(sublinear_tf=True).fit(x[tr]); x=tf.transform(x)
xtr=x[tr]; xv=torch.from_numpy(x[va].toarray()); xt=torch.from_numpy(x[te].toarray())
labels=t.cd2_genres.apply(json.loads).tolist()
genres=sorted({labels[i][0] for i in tr})
y=torch.tensor([genres.index(labels[i][0]) for i in tr])
rv=truth([labels[i] for i in va],True)
rt=truth([labels[i] for i in te],True)
ids=t.track_id.to_numpy(dtype=str)
def representations(logits):
 return {'logit':logits,'posterior':logits.softmax(1),'sqrt_posterior':(logits*.5).softmax(1),'sharp_posterior':(logits*2).softmax(1)}
records=[]
for seed in seeds:
 p=out/f'seed_{seed}';p.mkdir(exist_ok=True)
 torch.manual_seed(seed)
 net=nn.Sequential(nn.Dropout(.15),nn.Linear(5000,128),nn.BatchNorm1d(128),nn.GELU(),nn.Dropout(.35),nn.Linear(128,len(genres)))
 cfg=dict(seed=seed,train=len(tr),val=len(va),test=len(te),model=str(net),epochs=6,batch=512,optimizer='AdamW',lr=.002,weight_decay=.02,scheduler='cosine',targets=genres,loss='primary genre cross-entropy',input='sublinear tf-idf fit after training-only exclusions',selection='max validation MAP@10 over epoch and representation, first maximum',torch=str(torch.__version__))
 if not verify:
  dump(p/'config.json',cfg)
  opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
  schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,6)
  history=[];best=-1
  for ep in range(1,7):
   start=time.perf_counter();net.train();total=0;lr=opt.param_groups[0]['lr']
   for j in torch.randperm(len(tr)).split(512):
    opt.zero_grad(set_to_none=True)
    loss=nn.functional.cross_entropy(net(torch.from_numpy(xtr[j.numpy()].toarray())),y[j])
    loss.backward();opt.step();total+=float(loss.detach())*len(j)
   schedule.step();net.eval()
   with torch.no_grad():
    values={name:valmap(z,rv) for name,z in representations(net(xv)).items()}
   sel=max(values,key=values.get)
   history.append(dict(epoch=ep,lr=lr,loss=total/len(tr),seconds=time.perf_counter()-start,**values))
   pd.DataFrame(history).to_csv(p/'history.csv',index=False)
   print(seed,ep,sel,values[sel],flush=True)
   if values[sel]>best:
    best=values[sel]
    torch.save(dict(net=net.state_dict(),idf=torch.tensor(tf.idf_),epoch=ep,representation=sel,val_MAP10=best),p/'best.pt')
 state=torch.load(p/'best.pt',weights_only=True);net.load_state_dict(state['net']);net.eval()
 assert torch.equal(torch.tensor(tf.idf_),state['idf'])
 with torch.no_grad():
  z=representations(net(xt))[state['representation']]
  if not verify:bench(lambda:net(xt[:128])).to_csv(p/'timing.csv',index=False)
 met=save_run(p,z,ids[te],rt)
 records.append(dict(seed=seed,epoch=state['epoch'],representation=state['representation'],val_MAP10=state['val_MAP10'],**met))
 if not verify:summarize(out,records)
