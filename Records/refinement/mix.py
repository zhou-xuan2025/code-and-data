"""Validation-only search of raw feature weights and residual blending.
Store shared base once plus normalized learned components from the seed directories.
"""
from fusion import *
def score(S,rel):
 S.fill_diagonal_(-torch.inf)
 r=S.topk(10,dim=1).indices.numpy()
 hits=np.take_along_axis(rel,r,axis=1)
 return float((((hits.cumsum(1)*hits)/np.arange(1,11)).sum(1)/rel.sum(1).clip(1,10)).mean())
def run(name):
 out,ids,x,tr,va,te,y,vocab,rv,rt=prepare(name)
 folder=out/'mix';folder.mkdir(exist_ok=True)
 grams=[v[va]@v[va].T for v in x]
 options=[]
 for i in range(5):
  for j in range(5-i):
   weights=[i/4,j/4,1-(i+j)/4]
   sim=sum(w*g for w,g in zip(weights,grams))
   options.append(dict(weights=weights,val_MAP10=score(sim,rv)))
 best=max(options,key=lambda a:a['val_MAP10'])
 print(best,flush=True)
 def raw(part,weights):
  return torch.cat([a[part]*w**.5 for a,w in zip(x,weights) if w>0],1)
 w=best['weights']
 vbase=normalize(raw(va,w))
 tbase=normalize(raw(te,w))
 if not verify:
  dump(folder/'grid.json',options)
  np.savez_compressed(folder/'common.npz',embeddings=tbase.numpy(),track_ids=ids[te])
  controls=[]
  for nm,wt in [('audio',[1,0,0]),('lyrics',[0,1,0]),('visual',[0,0,1]),('equal',[1/3]*3),('weighted',w)]:
   m=evaluation(raw(te,wt),ids[te],rt)
   controls.append(dict(method=nm,weights=wt,**m))
  pd.DataFrame(controls).to_csv(out/'controls.csv',index=False)
 else:
  old=np.load(folder/'common.npz')
  assert np.array_equal(ids[te],old['track_ids'])
  np.testing.assert_allclose(tbase.numpy(),old['embeddings'],atol=1e-6)
 base_val=vbase@vbase.T
 results=[]
 for seed in seeds:
  p=out/f'seed_{seed}';q=folder/p.name;q.mkdir(exist_ok=True)
  state=torch.load(p/'best.pt',weights_only=True)
  net=Fusion([r.shape[1] for r in x],len(vocab));net.load_state_dict(state['net'])
  vz=normalize(infer(net,x,va)[0][state['representation']])
  vs=vz@vz.T
  choices=[dict(learned_fraction=f,val_MAP10=score((1-f)*base_val+f*vs,rv)) for f in [0,.1,.25,.5,.75,.9,1.]]
  pick=max(choices,key=lambda c:c['val_MAP10'])
  f=pick['learned_fraction']
  a=np.load(p/'test_embeddings.npz')
  assert np.array_equal(a['track_ids'],ids[te])
  tz=normalize(torch.from_numpy(a['embeddings']))
  z=torch.cat([tbase*(1-f)**.5,tz*f**.5],1)
  met=evaluation(z,ids[te],rt,None if verify else q)
  if verify:
   expected=json.loads((q/'metrics.json').read_text())
   assert all(abs(met[k]-expected[k])<1e-9 for k in met)
   print(seed,'mix verified',flush=True)
  else:
   dump(q/'config.json',dict(weights=w,selected=pick,grid=choices))
   results.append(dict(seed=seed,**pick,**met))
   print(seed,pick,met['MAP@10'],flush=True)
   summarize(folder,results)
if __name__=='__main__':run(sys.argv[1])
