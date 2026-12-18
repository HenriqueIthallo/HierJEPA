"""HierJEPA 4 — rede causal dilatada, 13 escalas, predição latente multihorizonte."""
from pathlib import Path
import json, math, os, struct, hashlib, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokens import Tokenizer
BASE=Path(__file__).resolve().parent
tok=Tokenizer(json.loads((BASE/'bpe.json').read_bytes()))
WIDTH={'teste':64,'piloto':224,'10M':800,'30M':1424,'50M':1856,'100M':2640,'250M':4192,'500M':5936,'1B':8416}
def count(d):return 1024*d+14*d*d+13*d
def norm(x):return F.rms_norm(x,(x.shape[-1],),eps=1e-5)
class Model(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.emb=nn.Embedding(1024,d)
        nn.init.normal_(self.emb.weight,std=.6/math.sqrt(d))
        self.gate=nn.Parameter(torch.zeros(13,d))
        self.layers=nn.ModuleList(nn.Linear(d,d,bias=False) for _ in range(13))
        self.future=nn.Linear(d,d,bias=False)
    def encode(self,x):
        h=self.emb(x)
        for j,layer in enumerate(self.layers):
            lag=1<<j
            mixed=h
            if lag<h.shape[1]:
                prev=F.pad(h[:,:-lag],(0,0,lag,0))
                mixed=torch.addcmul(h,self.gate[j].sigmoid(),prev)
            h=h+0.10*torch.tanh(layer(norm(mixed)))
        return norm(h)
    def forward(self,x,y,weight=.08):
        h=self.encode(x)
        ce=F.cross_entropy(F.linear(h,self.emb.weight).float().flatten(0,1),y.flatten(),ignore_index=-1)
        diffs=[]
        if weight:
            for w in (16,128):
                n=x.shape[1]//w
                if n<2:continue
                blocks=h[:,:n*w].reshape(x.shape[0],n,w,-1)
                pred=norm(self.future(blocks[:,:-1,-1])).float()
                target=norm(blocks[:,1:].mean(2).detach()).float()
                diffs.append((pred-target).square().mean())
        aux=sum(diffs,ce.new_zeros(()))/max(len(diffs),1)
        return ce+weight*aux,ce,aux
    def export(self,file):
        temp=file.with_suffix('.tmp')
        with temp.open('wb') as f:
            f.write(struct.pack('<4sI',b'HJ41',self.emb.embedding_dim))
            for v in [self.emb.weight,self.gate]+[l.weight for l in self.layers]:
                f.write(v.detach().cpu().float().contiguous().numpy().astype('<f4',copy=False).tobytes())
        os.replace(temp,file)
