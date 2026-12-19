"""HierJEPA 5.0 experimental. Causal memory and shared predictive readout."""
import json, math, struct
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from tokens import Tokenizer

tok=Tokenizer(json.loads(Path(__file__).with_name('bpe.json').read_text()))
def norm(x):
    return F.rms_norm(x,(x.size(-1),),eps=1e-5)

class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.mix=nn.Linear(d,4*d,bias=False)
        self.out=nn.Linear(d,d,bias=False)
        self.up=nn.Linear(d,4*d,bias=False)
        self.down=nn.Linear(2*d,d,bias=False)

    def forward(self,h,memory=True):
        b,t,d=h.shape
        a=norm(h)
        x=a+0.5*F.pad(a[:,:-1],(0,0,1,0))
        q,k,v,g=self.mix(x).chunk(4,-1)
        if memory:
            # Each chunk reads past outer products and a triangular local sum.
            # Positive keys with a learned per-channel write gate.
            c=min(64,t)
            def heads(z):
                return F.pad(z,(0,0,0,(-t)%c)).reshape(b,-1,c,d//16,16).transpose(2,3)
            q=heads(q.float().unflatten(-1,(-1,16)).softmax(-1).flatten(-2).to(v.dtype))
            k=heads((k.float().unflatten(-1,(-1,16)).softmax(-1).flatten(-2)*g.float().sigmoid()).to(v.dtype))
            v=heads(v)
            v=F.pad(v,(0,1),value=1.)
            kv=k.transpose(-2,-1)@v
            state=F.pad(kv[:,:-1].float().cumsum(1),(0,0,0,0,0,0,1,0))
            local=(q@k.transpose(-2,-1)).tril()@v
            with torch.autocast(device_type=h.device.type,enabled=False):
                z=q.float()@state+local.float()
                z=z[...,:16]/z[...,16:].clamp_min(1e-6)
            v=z.transpose(2,3).reshape(b,-1,d)[:,:t].to(h.dtype)
        h=h+self.out(v*g.sigmoid())*.5
        u,w=self.up(norm(h)).chunk(2,-1)
        return h+.5*self.down(F.silu(u)*w)

class Model(nn.Module):
    def __init__(self,d=64,n=2):
        super().__init__()
        assert d%16==0 and n>0
        self.d,self.n=d,n
        self.emb=nn.Embedding(1024,d)
        self.blocks=nn.ModuleList(Block(d) for _ in range(n))
        self.future=nn.ModuleList(nn.Linear(d,d,bias=False) for _ in (16,128))
        self.refine=nn.Linear(d,d,bias=False)
        nn.init.normal_(self.emb.weight,std=.5/math.sqrt(d))

    def encode(self,x,memory=True):
        h=self.emb(x)
        for layer in self.blocks:
            h=checkpoint(layer,h,memory,use_reentrant=False) if self.training and x.size(1)>=4096 else layer(h,memory)
        return norm(h)

    def read(self,h,loops=1,predict=True):
        assert 1<=loops<=4
        if predict:
            h=h+.15*sum(norm(f(h)) for f in self.future)
        for _ in range(loops):
            h=h+.25*self.refine(norm(h)).tanh()
        return F.linear(norm(h),self.emb.weight)

    def forward(self,x,y,loops=1,memory=True,predict=True,reg=.01):
        h=self.encode(x,memory)
        aux=[]
        if predict:
            for w,f in zip((16,128),self.future):
                m=h.size(1)//w
                if m<2:continue
                blocks=h[:,:m*w].unflatten(1,(m,w))
                pred=norm(f(blocks[:,:-1,-1])).float()
                target=norm(blocks[:,1:].mean(2).detach()).float()
                valid=(x[:,w-1:m*w:w][:,1:]!=256)
                errors=(pred-target).square().mean(-1)
                aux.append((errors*valid).sum()/valid.sum().clamp_min(1))
        jepa=sum(aux,h.new_zeros(()))/max(1,len(aux))
        valid=(x!=256).unsqueeze(-1)
        count=valid.sum().clamp_min(1)
        mean=(h.float()*valid).sum((0,1))/count
        variance=F.relu(.5-(((h.float()-mean).square()*valid).sum((0,1))/count+1e-4).sqrt()).mean()
        def loss(a,b):
            return F.cross_entropy(self.read(a,loops,predict).float().flatten(0,1),b.flatten(),ignore_index=-1,reduction='sum')
        ce=sum(checkpoint(loss,a,b,use_reentrant=False) if self.training and x.size(1)>=4096 else loss(a,b)
               for a,b in zip(h.split(2048,1),y.split(2048,1)))/(y!=-1).sum().clamp_min(1)
        return ce+.08*jepa+reg*variance,ce,jepa,variance

    @torch.no_grad()
    def export(self,path,memory=True,predict=True,loops=4):
        path=Path(path)
        tmp=path.with_suffix('.part')
        with tmp.open('wb') as f:
            f.write(struct.pack('<4s5I',b'HJ51',self.d,self.n,int(memory),int(predict),loops))
            for p in self.parameters():
                a=p.detach().cpu().float().reshape(-1,16)
                if not torch.isfinite(a).all():raise ValueError('Peso não finito')
                s=a.abs().amax(1,keepdim=True).clamp_min(1e-8)/7
                q=(a/s).round().clamp(-7,7).byte()+8
                f.write(s.numpy().astype('<f4').tobytes())
                f.write((q[:,::2]|(q[:,1::2]<<4)).numpy().tobytes())
        tmp.replace(path)
