"""Offline verification using packaged data. No raw listening logs, external code execution or downloads."""
from pathlib import Path
import json,math,sys,torch,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from rerank import raw,scores,ids,labels
from aux_model import folder,model,root,t,seeds,rows
from rank import extras,add_signals,gram
from metrics import truth
from freeze import out
def load(p):return json.loads(p.read_text(encoding='utf8'))
records=[]
def check(d,seed,tid,similarity,rel):
 p=d/f'seed_{seed}'
 gg=similarity.numpy()
 np.fill_diagonal(gg,-np.inf)
 # Stable order. Full sort only for ties at the boundary.
 ix=np.argpartition(-gg,20,axis=1)[:,:21]
 vals=np.take_along_axis(gg,ix,1)
 ix=np.take_along_axis(ix,np.lexsort((ix,-vals)),1)
 vv=np.take_along_axis(gg,ix,1)
 for r in np.flatnonzero(vv[:,19]==vv[:,20]):
  ix[r]=np.argsort(-gg[r],kind='stable')[:21]
 ix=ix[:,:20]
 a=np.load(p/'ranking.npz',allow_pickle=False)
 np.testing.assert_array_equal(a['track_ids'],tid)
 ref=a['indices']
 if not np.array_equal(ix,ref):
  raise ValueError((str(p),'rank mismatches',int((ix!=ref).sum())))
 score=np.take_along_axis(gg,ix,1)
 np.testing.assert_allclose(score,a['score' if 'score' in a else 'cosine'],atol=1e-6)
 h=np.take_along_axis(rel,ix,1)
 np.testing.assert_array_equal(a['hits'],h)
 cnt=rel.sum(1)
 k=np.arange(1,21)
 prec=h.cumsum(1)/k
 rec=h.cumsum(1)/np.maximum(1,cnt[:,None])
 w=1./np.log2(k+1)
 ndcg=(h*w).cumsum(1)/np.maximum(1.,((cnt[:,None]>=k)*w).cumsum(1))
 q=pd.read_csv(p/'queries.csv')
 assert q.track_id.tolist()==tid.tolist()
 np.testing.assert_array_equal(q.iloc[:,1],cnt)
 np.testing.assert_allclose(pd.read_csv(p/'ndcg.csv').iloc[:,1],ndcg.mean(0),atol=1e-12)
 values={'AP@10':(prec[:,:10]*h[:,:10]).sum(1)/cnt.clip(1,10)}
 for j in [5,10,20]:
  for key,b in [('P',prec),('R',rec),('NDCG',ndcg)]:values[f'{key}@{j}']=b[:,j-1]
 met=load(p/'metrics.json')
 report=pd.read_csv(d/'seeds.csv').set_index('seed').loc[seed]
 for key,a in values.items():
  np.testing.assert_allclose(q[key],a,atol=1e-12)
  label='MAP@10' if key=='AP@10' else key
  np.testing.assert_allclose([met[label],report[label]],a.mean(),atol=1e-12)
 assert met['queries']==len(tid) and met.get('zero',met.get('empty'))==sum(cnt==0)
 records.append(dict(branch=d.relative_to(out).as_posix(),seed=seed,queries=len(tid),positions=ix.size,status='pass'))
 print(d.name,seed,'pass',flush=True)
def old():
 tid=ids('test');rt=labels('test')
 data=np.load(folder/'content_blocks.npz')
 np.testing.assert_array_equal(data['track_ids'],tid)
 block=torch.from_numpy(data['raw'])
 cfg=load(folder/'selection.json')
 recipe=load(folder/'selection_listening.json')['listening_auxiliary']
 mats=extras('test')
 a=np.load(folder/'listener_gram.npz')
 np.testing.assert_array_equal(a['track_ids'],tid)
 mats['listening']=torch.from_numpy(a['gram'])
 for s in seeds:
  z=torch.from_numpy(data[f'seed_{s}'])*math.sqrt(cfg['content']['hidden'])
  sim=gram(torch.cat([block[:,:5300],z,block[:,5300:]],1))
  for k,r in [('content',{}),('metadata',cfg['metadata']),('listening_auxiliary',recipe)]:
   check(folder/k,s,tid,add_signals(sim,mats,r),rt)
def msdi():
 a=pd.read_csv(root/'refinement/msdi/alignment.csv')
 te=a[a.split=='test']
 rt=truth([json.loads(v) for v in te.cd2_genres],True)
 tid=te.track_id.to_numpy(str)
 for d in sorted((out/'msdi_missing').glob('*')):
  if not d.is_dir():continue
  for s in seeds:
   p=d/f'seed_{s}'
   z=np.load(p/'test_embeddings.npz')
   np.testing.assert_array_equal(z['track_ids'],tid)
   hist=pd.read_csv(p/'history.csv')
   state=torch.load(p/'best.pt',weights_only=True)
   assert state['epoch']==hist.validation_MAP10.idxmax()+1
   emb=torch.nn.functional.normalize(torch.tensor(z['embeddings']))
   check(d,s,tid,torch.cat([block@emb.T for block in emb.split(256)]),rt)
def new(mode):
 d=folder/mode
 cfg=load(d/'config.json')
 v=torch.load(folder/'pair_inputs.pt',weights_only=True)
 x=torch.cat(v['content'],1)
 if mode=='side':x=torch.cat([x,torch.cat(v['aux'],1)*1.65],1)
 tid=ids('test');rt=labels('test')
 static=raw('test',mode)
 weight=load(d/'selection.json')['raw_weight']
 assert weight==pd.read_csv(d/'validation.csv').groupby('weight').objective.mean().idxmax()
 for s in seeds:
  p=d/f'seed_{s}'
  net=model(cfg['inputs'],len(cfg['vocab']))
  net.load_state_dict(torch.load(p/'last.pt',weights_only=True));net.eval()
  z=np.load(p/'test_embeddings.npz')
  with torch.no_grad():
   hid=net[:4](x)
   np.testing.assert_allclose(z['embeddings'],hid.numpy(),atol=1e-6)
   np.testing.assert_allclose(z['probability'],net[4:](hid).softmax(1).numpy(),atol=1e-6)
  sim=scores(mode,'test',s,static)+weight*static[0]['raw']
  check(d,s,tid,sim,rt)
if __name__=='__main__':
 with threadpool_limits(limits=4):
  old()
  torch.set_num_threads(3)
  msdi()
  torch.set_num_threads(4)
  new('descriptors')
  if '--partial' not in sys.argv:
   new('side')
   assert len(records)==60
   pd.DataFrame(records).to_csv(out/'replay.csv',index=False)
  print(len(records),sum(r['positions'] for r in records))


