"""New compact experiment. Video features are not artwork. Never reads legacy rankings."""
from pathlib import Path
import csv,json,sys,time,platform,hashlib
import torch, numpy as np,pandas as pd
from torch import nn
from torch.nn import functional as F
import legacy_model as lm
from metrics import truth,evaluation,summarize,label_matrix

class Compact(lm.DMFF):
    def __init__(self):
        nn.Module.__init__(self)
        d=32
        self.activation_checkpointing=False
        self.proj=nn.ModuleList(nn.Linear(n,d*2) for n in [100,1000,512])
        self.directions=tuple((i,j) for i in range(3) for j in range(3) if i!=j)
        self.pairwise=nn.ModuleList(nn.MultiheadAttention(d,4,batch_first=True) for _ in self.directions)
        self.gate=nn.Sequential(nn.Linear(3*d,d),nn.ReLU(),nn.Linear(d,3))
        self.fusion=nn.ModuleList([nn.TransformerEncoderLayer(d,4,2*d,.1,'gelu',batch_first=True,norm_first=True)])
        self.output_norm=nn.LayerNorm(d)
        self.decoders=nn.ModuleList(nn.Sequential(nn.Linear(d,d),nn.ReLU(),nn.Linear(d,d)) for _ in range(3))
    def projection_penalty(self):
        return sum(p.weight.square().sum() for p in self.proj)+sum(m.in_proj_weight.square().sum()+m.out_proj.weight.square().sum() for m in self.modules() if isinstance(m,nn.MultiheadAttention))
    def encode(self,x):
        tokens=[p(v).reshape(len(v),2,32) for p,v in zip(self.proj,x)]
        return torch.stack([t.mean(1) for t in tokens],1),tokens
    def forward(self,x):
        v,t=self.encode(x)
        z,w=self._fuse(v,t,torch.ones(len(v),2,dtype=torch.bool))
        return dict(global_vectors=v,fused=z,weights=w)

def run(root,out,verify=False):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    table=pd.read_csv(out/'tracks.csv',keep_default_na=False)
    data=np.load(root/'inputs.npz')
    assert list(data['ids'])==list(table.track_id) and table.track_id.is_unique
    assert table.groupby('artist_id').split.nunique().max()==1
    x=[torch.from_numpy(data['x'+str(i)]) for i in range(3)]
    labels=table.tags_json.apply(json.loads).tolist()
    ids=table.track_id.to_numpy(dtype=str)
    train,val,test=[np.flatnonzero(table.split==s) for s in ['train','val','test']]
    assert len(train)+len(val)+len(test)==len(ids)
    relval,reltest=[truth([labels[j] for j in split]) for split in [val,test]]
    y=label_matrix([labels[i] for i in train])
    @torch.no_grad()
    def infer(net,ii):
        net.eval()
        batches=[net([v[j] for v in x]) for j in np.array_split(ii,(len(ii)+255)//256)]
        return [torch.cat([b[k] for b in batches]).numpy() for k in ['fused','weights']]
    results=[]
    if not verify:
        base=[]
        for name,v in zip(['ivec','lyrics','video','equal_cosine'],x+[torch.cat(x,1)]):
            base.append(dict(feature=name,**evaluation(v[test],ids[test],reltest)))
        pd.DataFrame(base).to_csv(out/'baselines.csv',index=False)
    for seed in [42,123,456,789,1011]:
        torch.manual_seed(seed)
        p=out/f'seed_{seed}'
        p.mkdir(exist_ok=True)
        net=Compact()
        if verify:
            net.load_state_dict(torch.load(p/'best.pt',weights_only=True)['net'])
            z,w=infer(net,test)
            old=np.load(p/'test_embeddings.npz')
            assert np.array_equal(ids[test],old['track_ids'])
            np.testing.assert_allclose(z,old['embeddings'],atol=1e-6)
            np.testing.assert_allclose(w,old['weights'],atol=1e-6)
            assert evaluation(z,ids[test],reltest)==json.loads((p/'metrics.json').read_text())
            print(seed,'verified');continue
        cfg=dict(scope='new feature pilot',seed=seed,inputs=['MFCC i-vector','lyrics TF-IDF','video ResNet'],dim=32,heads=4,layers=1,tokens=2,batch=128,epochs=3,optimizer='AdamW',lr=.0001,weight_decay=.01,schedule='cosine',view_dropout=.1,loss_weights=lm.LOSS_WEIGHTS,temperature=.07,margin=.3,selection='max validation MAP@10, earliest tie',device='CPU',torch=str(torch.__version__),python=platform.python_version(),threads=4)
        (p/'config.json').write_text(json.dumps(cfg,indent=2))
        opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=.01)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs'])
        best=-1;history=[]
        for epoch in range(1,cfg['epochs']+1):
            start=time.perf_counter()
            net.train()
            order=torch.randperm(len(train)).numpy()
            total={};lr=opt.param_groups[0]['lr']
            for i in range(0,len(train),128):
                j=order[i:i+128]
                m=y[j]; relevant=torch.from_numpy((m@m.T).toarray()>=3)
                batch=[v[train[j]] for v in x]
                opt.zero_grad(set_to_none=True)
                pred=net(batch)
                views=[dict(global_vectors=net.encode([F.dropout(v,.1) for v in batch])[0]) for _ in range(2)]
                loss,terms=lm.objective(net,pred,*views,relevant)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
                for k,v in dict(loss=loss.detach(),**terms).items():total[k]=total.get(k,0)+float(v)*len(j)
            sched.step()
            score=evaluation(infer(net,val)[0],ids[val],relval)['MAP@10']
            row=dict(epoch=epoch,lr=lr,val_MAP10=score,seconds=time.perf_counter()-start,**{k:v/len(train) for k,v in total.items()})
            print(seed,row,flush=True);history.append(row)
            pd.DataFrame(history).to_csv(p/'history.csv',index=False)
            if score>best:
                best=score
                torch.save(dict(epoch=epoch,net=net.state_dict(),val_MAP10=best),p/'best.pt')
        state=torch.load(p/'best.pt',weights_only=True)
        net.load_state_dict(state['net'])
        z,w=infer(net,test)
        np.savez_compressed(p/'test_embeddings.npz',track_ids=ids[test],embeddings=z,weights=w)
        results.append(dict(seed=seed,best_epoch=state['epoch'],**evaluation(z,ids[test],reltest,p)))
        summarize(out,results)
if __name__=='__main__':
    run(Path(sys.argv[1] if len(sys.argv)>1 else 'work'),Path(__file__).resolve().parent/'new_onion','--verify' in sys.argv)
