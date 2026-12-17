"""Continua o modelo de instruções com 500 passos híbridos e registra CE separadamente."""
from jl import *
def main():
    prepare_chat()
    net=Net.load(BASE/'dialogos.jepa')
    require(net.step==4500 and net.c['mode']=='instruction','Execute treinar_dialogos.py em uma cópia limpa para reproduzir a primeira fase.')
    net.c=configure(dict(net.c,mode='dialog',pred=.05,reg=.002,lr=.0005),net.tok)
    net.origin=net.step;net.goal=5000;net.history=[]
    tr,dev,te=[Split(p,net.tok,'chat') for p in fileset('chat')]
    r=net.validate(dev,6);net.history.append(dict(step=net.step,**r));print('Antes da fase híbrida:',r,flush=True)
    t=time.monotonic();n=0
    for i in range(1,501):
        r=net.run(tr);n+=r['nt']
        if i==1 or i%5==0:
            r['tps']=n/(time.monotonic()-t)
            if i==1 or i%50==0:
                r.update(net.validate(dev,6));print(json.dumps(r),flush=True)
            net.history.append(r)
            n=0;t=time.monotonic()
    print('Teste reservado',net.validate(te,16),flush=True)
    net.save(BASE/'dialogos.jepa')
if __name__=='__main__':main()
