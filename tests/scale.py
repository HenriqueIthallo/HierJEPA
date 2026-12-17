from pathlib import Path
import sys,time,resource
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jl import *
prepare_chat()
tok=Net.load(BASE/'dialogos.jepa').tok
cfg=dict(d=320,m=320,L=2,z=600,ng=8192,experts=64,top=2,gr=1,delta=1,K=2,hop=4,span=16,dataset='chat',mode='instruction',rolls=4,T=48,batch=1,seed=23,lr=.002)
m=Net(cfg,tok)
sp=Split(fileset('chat')[0],tok,'chat')
start=time.perf_counter()
r=m.run(sp)
print('parâmetros',m.n,'ativos por loop em token usual',m.core-3*600**2-62*2*600**2-16*8192+16)
print('passo',r,'segundos',time.perf_counter()-start,'RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
assert r['norm']>0 and m.step==1
