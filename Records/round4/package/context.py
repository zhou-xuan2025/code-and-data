"""Independent auxiliary catalog and Last.fm similarity features. No target track tags."""
from prepare import t,ix,out
import torch,numpy as np,pandas as pd
from torch.nn.functional import normalize
def gram(x):
 x=normalize(x)
 return x@x.T
def artist_sim(W,x):
 k=W@x@W.T
 d=k.diag().clamp_min(1e-7).rsqrt()
 return d[:,None]*k*d
def add(q,part):
 f=t.iloc[ix[part]]
 near=np.load(out/f'neighborhood_{part}.npz')
 np.testing.assert_array_equal(near['ids'],f.track_id.to_numpy(str))
 h=torch.tensor(near['cosine'])
 d=torch.tensor(near['direct']).clamp_min(0).sqrt()
 W=normalize(q['artist'],p=1)
 q['direct']=d;q['neighbor']=h;q['neighbor_artist']=artist_sim(W,h)
 q['artist_direct']=W@d@W.T
 c=np.load(out/'catalog.npz')
 lookup=pd.Index(c['artists']).get_indexer(f.artist_id)
 assert lookup.min()>=0
 X=torch.tensor(c['scores'][lookup])
 q['profile']=gram(X)
 q['profile_log']=gram(torch.log1p(X))
 q['dominant']=gram(X.square())
 q['mix_artist']=.3*q['artist']+.25*q['profile']+.15*h+.1*d+.1*q['listen_sqrt']+.1*q['raw']
 # Consensus in the artist-level reference list with other users' listening signals.
 q['joint']=torch.sqrt((q['profile']*q['artist_listen']).clamp_min(0))
 q['joint_near']=torch.sqrt((q['profile']*h).clamp_min(0))
 q['rare_style']=gram(X/(X.gt(0).sum(0).clamp_min(1)**.35))
 return q
