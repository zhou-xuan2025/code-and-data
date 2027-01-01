"""New lyrics-only diagnostic. No media or test labels are used in the encoder."""
from pathlib import Path
import sys, json,time
import torch, numpy as np,pandas as pd
from torch import nn
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfTransformer
from metrics import truth,evaluation,summarize
root=Path(sys.argv[1] if len(sys.argv)>1 else 'work')
out=Path(__file__).resolve().parent/'new_msd'
verify='--verify' in sys.argv
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
df=pd.read_csv(out/'alignment.csv')
df=df[df.status=='retained_partial'].reset_index(drop=True)
tr,va,te=[np.flatnonzero(df.split==s) for s in ['train','val','test']]
assert df.groupby('artist_id_via_name').split.nunique().max()==1 and df.song_id.is_unique
ids=df.track_id.to_numpy(dtype=str)
labels=df.cd2_genres.apply(json.loads).tolist()
genres=sorted(set(labels[i][0] for i in tr))
y=torch.tensor([genres.index(labels[i][0]) for i in tr])
x=load_npz(root/'bow.npz')
assert x.shape==(len(df),5000)
tf=TfidfTransformer(sublinear_tf=True).fit(x[tr])
x=tf.transform(x)
xtr=x[tr]
xv=torch.from_numpy(x[va].toarray())
xt=torch.from_numpy(x[te].toarray())
rv=truth([labels[i] for i in va],True)
rt=truth([labels[i] for i in te],True)
records=[]
for seed in [42,123,456,789,1011]:
 torch.manual_seed(seed)
 p=out/f'seed_{seed}'; p.mkdir(exist_ok=True)
 cfg=dict(scope='new MSD lyrics-only classification and retrieval',inputs='sublinear TF-IDF using training IDF',seed=seed,features=5000,hidden=64,activation='GELU',dropout=.2,epochs=3,batch=512,optimizer='AdamW',lr=.001,weight_decay=.01,selection='highest validation MAP@10, earliest tie',target='CD2 primary genre',classes=genres,embedding='genre logits',device='CPU',threads=4,torch=str(torch.__version__))
 net=nn.Sequential(nn.Linear(5000,64),nn.GELU(),nn.Dropout(.2),nn.Linear(64,len(genres)))
 if not verify:
  (p/'config.json').write_text(json.dumps(cfg,indent=2))
  opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
  history=[];best=-1
  for epoch in range(1,4):
   net.train()
   start=time.perf_counter()
   total=0
   for j in torch.randperm(len(tr)).split(512):
    opt.zero_grad(set_to_none=True)
    pred=net(torch.from_numpy(xtr[j.numpy()].toarray()))
    loss=nn.functional.cross_entropy(pred,y[j]);loss.backward();opt.step()
    total+=float(loss.detach())*len(j)
   net.eval()
   with torch.no_grad():score=evaluation(net(xv),ids[va],rv)['MAP@10']
   history.append(dict(epoch=epoch,train_CE=total/len(tr),val_MAP10=score,seconds=time.perf_counter()-start))
   print(seed,history[-1],flush=True)
   pd.DataFrame(history).to_csv(p/'history.csv',index=False)
   if score>best:
    best=score
    torch.save(dict(net=net.state_dict(),epoch=epoch,val_MAP10=score,idf=torch.tensor(tf.idf_)),p/'best.pt')
 state=torch.load(p/'best.pt',weights_only=True)
 net.load_state_dict(state['net']);net.eval()
 with torch.no_grad():z=net(xt).numpy()
 if verify:
  old=np.load(p/'test_embeddings.npz')
  assert np.array_equal(old['track_ids'],ids[te])
  np.testing.assert_allclose(old['embeddings'],z,atol=1e-6)
  assert evaluation(z,ids[te],rt)==json.loads((p/'metrics.json').read_text())
  print(seed,'verified',flush=True);continue
 with torch.no_grad():
  batch=xt[:128].contiguous()
  for _ in range(10):net(batch)
  times=[]
  for _ in range(100):
   start=time.perf_counter_ns();net(batch);times.append((time.perf_counter_ns()-start)/1e6)
 pd.DataFrame({'cpu_forward_ms_per_128':times}).to_csv(p/'cpu_timing.csv',index=False)
 np.savez_compressed(p/'test_embeddings.npz',track_ids=ids[te],embeddings=z)
 records.append(dict(seed=seed,best_epoch=state['epoch'],**evaluation(z,ids[te],rt,p)))
 summarize(out,records)
