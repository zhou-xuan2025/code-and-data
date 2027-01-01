"""Feature-level attention diagnostic. The training loss differs from the submitted DMFF."""
from torch import nn
import torch
from torch.nn import functional as F

class Fusion(nn.Module):
 def __init__(self,dims,classes,dim=64):
  super().__init__()
  self.proj=nn.ModuleList([nn.Sequential(nn.Dropout(.2),nn.Linear(n,dim*2,bias=False),nn.BatchNorm1d(dim*2),nn.GELU()) for n in dims])
  self.cross=nn.MultiheadAttention(dim,4,batch_first=True)
  self.gate=nn.Sequential(nn.Linear(3*dim,dim),nn.GELU(),nn.Linear(dim,3))
  self.layers=nn.TransformerEncoderLayer(dim,4,dim*2,.15,'gelu',batch_first=True,norm_first=True)
  self.norm=nn.LayerNorm(dim)
  self.output=nn.Linear(dim,classes)
  self.aux=nn.Linear(dim,classes)
 def forward(self,x,variant='full'):
  b=len(x[0])
  toks=torch.stack([p(v).reshape(b,2,-1) for p,v in zip(self.proj,x)],1)
  if variant.startswith('drop_'):
   toks[:,['drop_audio','drop_lyrics','drop_visual'].index(variant)]=0
  if variant=='random_0.2':toks*=torch.rand(b,3,1,1)>=.2
  if variant=='noise_0.3':toks+=.3*torch.randn_like(toks)
  v=toks.mean(2)
  weights=self.gate(v.flatten(1)).softmax(1)
  if variant=='equal_gate':weights=torch.full_like(weights,1/3)
  # Six directed interactions with a shared four-head projection.
  q=v[:,:,None,:].expand(-1,-1,2,-1).reshape(b*6,1,-1)
  kv=torch.stack((toks.roll(1,1),toks.roll(2,1)),2).reshape(b*6,2,-1)
  r=self.cross(q,kv,kv,need_weights=False)[0].reshape(b,3,2,-1).mean(2)
  if variant=='no_cross':r=torch.zeros_like(v)
  tokens=weights.unsqueeze(2)*3*v+r
  z=self.norm(self.layers(tokens).mean(1))
  return self.output(z),weights,z,self.aux(v)

def loss_fn(output,target):
 logits,weights,z,unimodal=output
 batch=target.shape[0]
 ce=-(target*F.log_softmax(logits,1)).sum(1).mean()
 aux=-(target[:,None]*F.log_softmax(unimodal,2)).sum(2).mean()
 return ce+.25*aux+.01*(weights-1/3).abs().sum(1).mean()
