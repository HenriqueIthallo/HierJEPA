from jl import *
if __name__=='__main__':
    prepare_chat()
    tok=Net.load(BASE/'dialogos.jepa').tok
    cfg=dict(d=64,m=64,z=32,L=2,K=1,T=48,batch=4,hop=4,span=16,sadl=.01,seed=77,lr=.002,schedule='cosine',mode='dialog',dataset='chat')
    m=Net(cfg,tok);m.kind='chat';m.goal=int(sys.argv[1]) if len(sys.argv)>1 else 1000
    train,dev=[Split(p,tok,'chat') for p in fileset('chat')[:2]]
    m.fingerprint=train.hash
    m.history.append(dict(step=0,**m.validate(dev,8)))
    print(m.n,m.history[0],flush=True)
    for i in range(1,m.goal+1):
        r=m.run(train)
        if i%10==0 or i==m.goal:
            if i%100==0 or i==m.goal:
                r.update(m.validate(dev,8))
                print(json.dumps(r),flush=True)
            m.history.append(r)
            if i%100==0 or i==m.goal:m.save(BASE/'hier.jepa')
    print(''.join(g['piece'] for g in m.generate('Como funciona a chuva?',1,limit=60,instruction=True)))
