"""Independent records, exact coverage of targets, constant token budget per batch."""
import numpy as np
import torch
import hashlib
from prepare import kinds

class Sequences:
    def __init__(self,path,split,data,meta):
        self.data=data
        self.plan=None
        self.split=split
        if split+'_idx' in meta:
            f=path/(split+'.npy')
            with f.open('rb') as src:
                if hashlib.file_digest(src,'sha256').hexdigest()!=meta[split+'_idx']:raise ValueError('Índice inconsistente')
            self.docs=np.load(f,allow_pickle=False)
        else:
            starts=np.flatnonzero(data[:,0]==257)
            if not len(starts) or starts[0]:raise ValueError('Refaça o cache com prepare.py')
            self.docs=np.stack([starts,np.diff(np.r_[starts,len(data)]),np.asarray(data[starts+1,0]==261,dtype=int)],axis=1)
        s,n,k=self.docs.T
        if s[0] or (n<2).any() or (s[1:]!=s[:-1]+n[:-1]).any() or s[-1]+n[-1]!=len(data) or (data[s,0]!=257).any() or (k<0).any() or (k>2).any():
            raise ValueError('Limites de exemplos inválidos')

    def windows(self,t):
        # A long record continues with left context. Targets in overlap are ignored.
        if t<2:raise ValueError('Janela mínima de 2')
        if getattr(self,'ctx',None)==t:return
        self.ctx=t;self.plan=None
        self.groups={}
        overlap=max(1,t//4)
        for start,length,kind in self.docs.tolist():
            end=start+length;lo=start;cut=start+1
            while cut<end:
                hi=min(end,lo+t+1)
                if lo==start and hi==end or (self.data[cut:hi,1]>=0).any():
                    bucket=min(t,((hi-lo-2)//32+1)*32)
                    self.groups.setdefault((kind,bucket),[]).append((lo,hi,cut))
                cut=hi;lo=hi-overlap-1
        if not self.groups:raise ValueError('Nenhum alvo supervisionado')

    def schedule(self,t,budget,epoch):
        self.windows(t)
        key=(budget,epoch)
        if self.plan==key:return
        rng=np.random.default_rng(7281+epoch)
        orders=[]
        for (kind,width),group in self.groups.items():
            n=max(1,min(128,budget//width));order=rng.permutation(len(group))
            for j in range(0,len(group),n):orders.append((kind,group,order[j:j+n]))
        rng.shuffle(orders)
        self.batches=orders;self.plan=key

    def stack(self,items,device):
        t=max(hi-lo-1 for lo,hi,_ in items)
        a=np.full((len(items),t,2),-1,dtype=np.int64);a[:,:,0]=256
        total=0
        for i,(lo,hi,cut) in enumerate(items):
            n=hi-lo-1;total+=n
            a[i,:n,0]=self.data[lo:hi-1,0]
            a[i,cut-lo-1:n,1]=self.data[cut:hi,1]
        z=torch.as_tensor(a,device=device)
        return z[:,:,0],z[:,:,1],total

    def batch(self,t,budget,step,device):
        self.schedule(t,budget,0 if self.plan is None or self.ctx!=t else self.plan[1])
        epoch,i=divmod(step,len(self.batches))
        self.schedule(t,budget,epoch)
        k,g,idx=self.batches[i]
        return (*self.stack([g[j] for j in idx],device),kinds[k])

    def validation(self,t,device):
        self.windows(t)
        rng=np.random.default_rng(923)
        for k,kind in enumerate(kinds):
            group=[r for (cat,_),g in self.groups.items() if k==cat for r in g]
            if group:
                for j in rng.choice(len(group),min(len(group),8),replace=False):
                    yield kind,self.stack([group[j]],device)[:2]
