"""Reproduz a sessão de treino inicial em CPU."""
from jl import *
def train(steps=5000):
    net=Net(dict(seed=42,T=40,batch=4,lr=.003,schedule="cosine",slices=16,K=2,pred=.06,reg=.002))
    net.goal=steps;tr,dev,te=[Split(p,net.tok,'text') for p in fileset('gsd')]
    net.fingerprint=tr.hash
    print(net.core,net.n,net.validate(dev,12),flush=True)
    t=time.monotonic();n=0
    for i in range(1,steps+1):
        r=net.run(tr);n+=r['nt']
        if i==1 or i%25==0 or i==steps:
            r['tps']=n/(time.monotonic()-t)
            if i==1 or i%200==0 or i==steps:
                r.update(net.validate(dev,12));print(json.dumps(r),flush=True)
                print(''.join(g['piece'] for g in net.generate('O presidente',2,limit=140)),flush=True)
            net.history.append(r)
            if i%500==0 or i==steps:net.save(BASE/'exemplo.jepa')
            t=time.monotonic();n=0
    print("Teste reservado",net.validate(te,32),flush=True)
if __name__=='__main__':train()
