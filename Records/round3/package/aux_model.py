"""Predict training-vocabulary track tags. Entity-level annotations enter only the side branch."""
import json,zipfile,sys,collections
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn.functional import normalize
from content_features import t,folder,cache,root,seeds,digest
torch.set_num_threads(4)
t=t.copy()
part=pd.read_csv(folder/'pair_partitions.csv')
assert part.track_id.equals(t.track_id)
t['stage']=part.split
train=np.flatnonzero(t.stage=='train')
parts=['pair0','pair1','val','test']
rows={k:np.flatnonzero(t.stage==k) for k in parts}
def aa():
 sources=pd.read_csv(root/'verification/sources.csv').set_index('file')
 tables=[]
 for name,col in [('artists','artist_id'),('album','album_mbid')]:
  fn=name+'_json.zip'
  path=root/'work'/fn
  assert digest(path)==sources.loc[fn,'sha256']
  items={}
  with zipfile.ZipFile(path) as z:
   for f in z.namelist():
    x=json.loads(z.read(f))
    key=x['mbid']
    ids=x.get('music4all_onion_id',x.get('music4all_id'))
    if name=='artists':
     a=x['artist_info']['artist']
     stuff=dict(ag=a['genres'],country=a.get('country',''),gender=a.get('gender',''),kind=a.get('type',''))
    else:
     a=x['album_info']['album']
     tags=(a.get('tags') or {}).get('tag',[])
     if isinstance(tags,dict):tags=[tags]
     year=str(x.get('release_date'))[:4]
     stuff=dict(bg=a['genres'],bt=[i['name'].casefold().strip() for i in tags],
        year=int(year) if year.isdigit() else 0,pop=int(a.get('listeners') or 0),plays=int(a.get('playcount') or 0))
    items[key]=stuff,set(ids)
  assert all(i in items[key][1] for i,key in zip(t.track_id,t[col]))
  tables.append(pd.DataFrame([items[key][0] for key in t[col]]))
 return pd.concat(tables,axis=1)
def encode(seq,limit):
 c=collections.Counter(v for j in train for v in seq[j])
 vocab=sorted(c,key=lambda k:(-c[k],k))[:limit]
 d={v:i for i,v in enumerate(vocab)}
 x=torch.zeros(len(seq),len(d))
 ij=[(i,d[s]) for i,a in enumerate(seq) for s in a if s in d]
 x[tuple(np.array(ij).T)]=1
 return x,vocab
def features():
 a=aa()
 data=torch.load(root/'work/ref_onion.pt',weights_only=True)
 assert data['ids']==t.track_id.tolist()
 audio,lyrics,video=data['inputs']
 x=[normalize(v) for v in [audio[:,:100],audio[:,100:204],audio[:,204:704],audio[:,704:],lyrics,video[:,:2048],video[:,2048:]]]
 y,vocab=encode([json.loads(s) if t.stage.iat[i]=='train' else [] for i,s in enumerate(t.tags_json)],384)
 config=dict(vocab=vocab,train=len(train),epochs=9,lr=.002,batch=256,optimizer='AdamW',weight_decay=.01,scheduler='cosine')
 tags=[]
 for k in ['ag','bg','bt','bio']:
  seq=a[k].tolist() if k!='bio' else [[j+'_'+str(a[j].iat[i]) for j in ['country','gender','kind']] + ['decade_'+str(a.year.iat[i]//10)] for i in range(len(a))]
  q,config[k]=encode(seq,768)
  tags.append(normalize(q))
 for p,i in rows.items():
  torch.save(dict(content=[b[i] for b in x],aux= [b[i] for b in tags],fields=a.iloc[i][['year','pop','plays','country','gender','kind']].to_dict('list')),cache/f'views_{p}.pt')
 return torch.cat(x,1),torch.cat(tags,1),y,config
def model(d,n):
 return nn.Sequential(nn.Dropout(.25),nn.Linear(d,320,bias=False),nn.BatchNorm1d(320),nn.GELU(),nn.Dropout(.35),nn.Linear(320,n))
def main():
 verify='--verify' in sys.argv
 x,meta,y,cfg=features()
 for mode in ['descriptors','side']:
  xx=x if mode=='descriptors' else torch.cat([x,meta*1.65],1)
  dest=folder/mode
  dest.mkdir(exist_ok=True)
  conf=dict(cfg,inputs=xx.shape[1],seed_list=seeds,side=mode=='side',model=str(model(xx.shape[1],y.shape[1])))
  if verify:assert json.loads((dest/'config.json').read_text())==conf
  else:(dest/'config.json').write_text(json.dumps(conf,indent=2))
  for seed in seeds:
   torch.manual_seed(seed)
   net=model(xx.shape[1],y.shape[1])
   p=dest/f'seed_{seed}'
   p.mkdir(exist_ok=True)
   if not verify:
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs'])
    trace=[]
    for ep in range(cfg['epochs']):
     losses=[]
     for idx in torch.tensor(train)[torch.randperm(len(train))].split(256):
      opt.zero_grad(set_to_none=True)
      logits=net(xx[idx])
      loss=-(torch.log_softmax(logits,1)*y[idx]).sum(1).mean()
      loss.backward()
      opt.step()
      losses.append(loss.item())
     trace.append(dict(epoch=ep+1,batch_mean_loss=np.mean(losses),lr=sched.get_last_lr()[0]))
     sched.step()
    pd.DataFrame(trace).to_csv(p/'history.csv',index=False)
    torch.save(net.state_dict(),p/'last.pt')
   net.load_state_dict(torch.load(p/'last.pt',weights_only=True));net.eval()
   with torch.no_grad():
    for k,idx in rows.items():
     hid=net[:4](xx[idx])
     proba=torch.softmax(net[4:](hid),1)
     file=p/'test_embeddings.npz' if k=='test' else cache/f'{mode}_{seed}_{k}.npz'
     out=dict(track_ids=t.track_id.iloc[idx].to_numpy(str),embeddings=hid.numpy(),probability=proba.numpy())
     if verify:
      old=np.load(file)
      for key in ['embeddings','probability']:np.testing.assert_allclose(old[key],out[key],atol=1e-6)
      np.testing.assert_array_equal(old['track_ids'],out['track_ids'])
     else:np.savez(file,**out)
   print(mode,seed,'verified' if verify else 'trained',flush=True)
if __name__=='__main__':main()
