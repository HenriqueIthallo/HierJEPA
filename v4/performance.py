"""Mixed precision, microbatches, pipelined input and optional compile comparison."""
from concurrent.futures import ThreadPoolExecutor
import math, random, statistics, subprocess, time, shutil
import numpy as np
import torch
from events import emit

def precision(device, requested):
    if requested not in ('auto','fp32','fp16'):raise ValueError('Precisão inválida')
    if device!='cuda' or requested=='fp32':return torch.float32
    # On Turing (including T4) bfloat16 may be emulated.
    if requested=='auto' and torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16

def shape(step,goal,ctx):
    t=ctx if step>=int(goal*.65) or goal<=4 else min(ctx,512 if step<goal*.3 else 2048)
    return max(1,min(16,8192//t)),t

def initial_micro(b,t,d,free):
    # Conservative initial estimate, then back off if forward or backward runs out of memory.
    while b>1 and b*t*(d*360+12288) > free*.72:b//=2
    return b

def sample(data,b,t,seed,pin=False):
    rng=random.Random(seed)
    rows=[]
    for _ in range(b):
        for trial in range(100):
            i=rng.randrange(len(data)-t)
            v=data[i:i+t+1]
            if (v[1:,1]>=0).any():break
        else:raise ValueError('Janela sem respostas.')
        rows.append(v)
    buf=torch.from_numpy(np.stack(rows)).long()
    return buf.pin_memory() if pin else buf

def transfer(buf,device):
    a=buf.to(device,non_blocking=True)
    return a[:,:-1,0],a[:,1:,1]

def utilization():
    if not shutil.which('nvidia-smi'):return None
    try:
        s=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],
                                  timeout=2,stderr=subprocess.DEVNULL,text=True)
        v=int(s.strip())
        if 0<=v<=100:return v
    except (ValueError,OSError,subprocess.SubprocessError):pass

class Pipeline:
    def __init__(self,data,goal,ctx,seed,gpu):
        self.data,self.goal,self.ctx,self.seed,self.gpu=data,goal,ctx,seed,gpu
        self.pool=ThreadPoolExecutor(max_workers=2)
        self.future=self.sensor=None
        self.last=-100.
    def submit(self,i):
        return self.pool.submit(sample,self.data,*shape(i,self.goal,self.ctx),self.seed+i,self.gpu)
    def next(self,i):
        buf=(self.future or self.submit(i)).result()
        self.future=self.submit(i+1) if i+1<self.goal else None
        return transfer(buf,'cuda' if self.gpu else 'cpu')
    def measure(self):
        value=None
        if self.sensor and self.sensor.done():
            value=self.sensor.result();self.sensor=None
        if self.gpu and not self.sensor and time.monotonic()-self.last>=4:
            self.sensor=self.pool.submit(utilization);self.last=time.monotonic()
        return value
    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)

def backward(fn,x,y,aux,mb,dtype,scaler):
    b=len(x)
    # CE averages labelled positions, JEPA averages equally sized sequences.
    size=(y!=-1).sum().clamp_min(1) if mb<b else None
    totals=[]
    for i in range(0,b,mb):
        xx,yy=x[i:i+mb],y[i:i+mb]
        with torch.autocast('cuda',dtype=dtype,enabled=dtype!=torch.float32):
            loss,ce,pred=fn(xx,yy,aux)
            if size is not None:
                ce=ce*((yy!=-1).sum()/size)
                pred=pred*(len(xx)/b)
                loss=ce+aux*pred
        scaler.scale(loss).backward()
        totals.append(torch.stack([loss.detach(),ce.detach(),pred.detach()]))
    return torch.stack(totals).sum(0).unbind()

def benchmark(model,x,y,aux,mb,dtype):
    """Compare real forward/backward on identical inputs. Never update the optimizer."""
    def sync():
        if x.is_cuda:torch.cuda.synchronize()
    def bench(fn):
        scaler=torch.amp.GradScaler('cuda',enabled=False)
        timings=[]
        for j in range(5):
            model.zero_grad(set_to_none=True)
            sync();start=time.perf_counter()
            losses=backward(fn,x,y,aux,mb,dtype,scaler)
            sync();timings.append(time.perf_counter()-start)
        checks=torch.stack([*losses,*[p.grad.norm() for p in model.parameters() if p.grad is not None]])
        return statistics.median(timings[2:]),checks,timings[0]
    emit('etapa','Comparando execução normal e compilada. A primeira compilação pode demorar.')
    try:
        eager,ref,_=bench(model)
        compiled=torch.compile(model,dynamic=False)
        fast,out,cold=bench(compiled)
        if not torch.isfinite(out).all() or not torch.allclose(ref,out,rtol=.02,atol=2e-4):
            raise ValueError('Diferença numérica')
        use=fast<eager*.97
        emit('etapa',f'Normal {eager*1000:.1f} ms • compilado {fast*1000:.1f} ms • primeira chamada {cold:.1f} s • escolhido '+('compilado' if use else 'normal'))
        return compiled if use else model
    except Exception as exc:
        emit('erro',f'Comparação inconclusiva ({type(exc).__name__}). Usando execução normal.')
        return model
    finally:
        model.zero_grad(set_to_none=True)
