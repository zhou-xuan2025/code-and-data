"""Offline arithmetic check using only NumPy, the stored hits and per-query denominators."""
from pathlib import Path
import csv, gzip
import numpy as np

base=Path(__file__).resolve().parent
def rows(path):
    op=gzip.open if path.suffix=='.gz' else open
    with op(path,'rt',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

metrics=['MAP@10','NDCG@10','P@10','R@10']
target={(r['protocol'],r['method']):r for r in rows(base.parents[1]/'E1/fusion_summary.csv')}
assert len(target)==14
replicates={k:[] for k in target}
for seed in [42,123,456,789,1011]:
    q=rows(base/f'queries_{seed}.csv.gz')
    with np.load(base/f'seed_{seed}.npz') as main, np.load(base/f'order_{seed}.npz') as locked:
        ids=[r['track_id'] for r in q]
        assert len(set(ids))==len(ids)==2112
        for f in [main,locked]:
            np.testing.assert_array_equal(ids,f['track_ids'])
        for (mode,key),scores in replicates.items():
            f=locked if key.startswith('top_') else main
            idx=f[key+'_indices']
            assert idx.shape==(2112,10) and idx.min()>=0 and idx.max()<2112
            assert (idx!=np.arange(2112)[:,None]).all() and (np.diff(np.sort(idx,axis=1),axis=1)>0).all()
            hits=f[mode+'_'+key+'_hits']
            if f is locked:
                parent=main['fourth_indices']
                np.testing.assert_array_equal(np.sort(idx,1),np.sort(parent,1))
                np.testing.assert_array_equal(np.take_along_axis(hits,idx.argsort(1),1),
                    np.take_along_axis(main[mode+'_fourth_hits'],parent.argsort(1),1))
            n=np.array([int(r[mode+'_positives']) for r in q])
            assert (hits.sum(1)<=n).all() and (n==0).sum()==int(target[mode,key]['zero'])
            cap=(np.minimum(10,n)/np.maximum(n,1)).mean()
            np.testing.assert_allclose(cap,float(target[mode,key]['recall_ceiling']),rtol=1e-11)
            num=np.zeros(len(q)); ap=num.copy(); dcg=num.copy(); ideal=num.copy()
            for rank in range(1,11):
                h=hits[:,rank-1]
                num+=h
                ap+=num*h/rank
                dcg+=h/np.log2(rank+1)
                ideal+=(n>=rank)/np.log2(rank+1)
            scores.append([np.mean(ap/np.clip(n,1,10)),np.mean(dcg/np.maximum(ideal,1)),
                           np.mean(num/10),np.mean(num/np.maximum(n,1))])
for k,scores in replicates.items():
    for suffix,values in [('',np.mean(scores,0)),('_sd',np.std(scores,0,ddof=1))]:
        np.testing.assert_allclose(values,[float(target[k][m+suffix]) for m in metrics],rtol=0,atol=1e-12)
    print(*k,*['%.4f'%x for x in np.mean(scores,0)])
print('PASS. 14 rows, five seeds, 2,112 queries per seed. This checks arithmetic and top-ten membership only.')
