"""Leave-one-out, exact normalized inner product. Zero positives score zero."""
import numpy as np, pandas as pd, json,torch
from scipy.sparse import csr_matrix
def label_matrix(tags):
    vocab=sorted(set().union(*tags))
    cols={v:i for i,v in enumerate(vocab)}
    return csr_matrix((np.ones(sum(map(len,tags)),np.int16),[cols[k] for row in tags for k in row],
                       np.cumsum([0]+list(map(len,tags)))),shape=(len(tags),len(vocab)))
def truth(labels,msd=False):
    x=label_matrix(labels)
    inter=(x@x.T).toarray()
    if msd:
        sizes=np.array(list(map(len,labels)),dtype='int16')
        primary=np.array([r[0] for r in labels])
        mask=(primary[:,None]==primary)&(3*inter>=sizes[:,None]+sizes)
    else:
        assert all(len(set(v))==5 for v in labels)
        mask=inter>=3
    np.fill_diagonal(mask,False)
    return mask
def evaluation(vectors,ids,rel,dest=None):
    z=torch.nn.functional.normalize(torch.as_tensor(vectors,dtype=torch.float32),dim=1)
    assert z.isfinite().all() and z.norm(dim=1).min()>.999
    orders=[]; scores=[]
    for start in range(0,len(z),256):
        s=(z[start:start+256]@z.T).numpy()
        np.fill_diagonal(s[:,start:],-np.inf)
        idx=np.argpartition(-s,20,axis=1)[:,:21]
        best=np.take_along_axis(s,idx,1)
        idx=np.take_along_axis(idx,np.lexsort((idx,-best)),1)
        ties=np.where(s[np.arange(len(s)),idx[:,19]]==s[np.arange(len(s)),idx[:,20]])[0]
        for j in ties:idx[j]=np.argsort(-s[j],kind='stable')[:21]
        orders.append(idx[:,:20])
        scores.append(np.take_along_axis(s,idx[:,:20],1))
    rank=np.vstack(orders)
    hits=np.take_along_axis(rel,rank,1)
    k=np.arange(1,21)
    cnt=rel.sum(1)[:,None]
    prec=hits.cumsum(1)/k
    recall=hits.cumsum(1)/np.maximum(cnt,1)
    w=1/np.log2(k+1)
    nd=(hits*w).cumsum(1)/np.maximum(1,((k<=cnt)*w).cumsum(1))
    ap=(prec*hits)[:,:10].sum(1)/cnt[:,0].clip(1,10)
    vals={'MAP@10':ap}
    for r in [5,10,20]:
        for name,y in zip(['NDCG','P','R'],[nd,prec,recall]):vals[f'{name}@{r}']=y[:,r-1]
    metrics={k:float(v.mean()) for k,v in vals.items()}
    metrics.update(queries=len(z),empty=int((cnt==0).sum()),mean_relevant=float(cnt.mean()))
    if dest:
        dest.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(dest/'ranking.npz',track_ids=np.array(ids,dtype=str),indices=rank.astype('int32'),cosine=np.vstack(scores),hits=hits)
        pd.DataFrame({'track_id':ids,'relevant_count':cnt[:,0],**{'AP@10' if k=='MAP@10' else k:v for k,v in vals.items()}}).to_csv(dest/'queries.csv',index=False)
        pd.DataFrame({'k':k,'NDCG':nd.mean(0)}).to_csv(dest/'ndcg.csv',index=False)
        (dest/'metrics.json').write_text(json.dumps(metrics,indent=2))
    return metrics
def summarize(out,records):
    df=pd.DataFrame(records)
    df.to_csv(out/'seeds.csv',index=False)
    df[['MAP@10','NDCG@10','P@10','R@10']].agg(['mean','std']).to_csv(out/'summary.csv')
