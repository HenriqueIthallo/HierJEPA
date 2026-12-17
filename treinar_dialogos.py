from jl import *
def main():
    prepare_chat()
    with fileset('chat')[0].open(encoding='utf-8') as f:
        tok=Tokenizer.learn((' '.join(json.loads(f.readline())) for _ in range(128)),1024)
    model=Net(dict(d=80,m=80,z=40,L=2,K=1,T=64,batch=3,seed=47,lr=.003,schedule='cosine',mode='instruction',dataset='chat'),tok)
    model.kind='chat';model.goal=4500
    tr,dev,te=[Split(p,tok,'chat') for p in fileset('chat')]
    model.fingerprint=tr.hash
    print('Inicial',model.core,model.validate(dev,6),flush=True)
    t=time.monotonic();n=0
    for i in range(1,model.goal+1):
        r=model.run(tr);n+=r['nt']
        if i==1 or i%20==0:
            r['tps']=n/(time.monotonic()-t)
            if i==1 or i%250==0:
                r.update(model.validate(dev,6));print(json.dumps(r),flush=True)
                print(''.join(g['piece'] for g in model.generate('Como aprender?',1,limit=55,instruction=True)),flush=True)
            model.history.append(r)
            if i%500==0:model.save(BASE/'dialogos.jepa')
            t=time.monotonic();n=0
    print('Teste reservado',model.validate(te,16),flush=True)
if __name__=='__main__':main()
