from roll import *
def compare(seed,steps):
    prepare_chat()
    tok=Tokenizer(Net.load(BASE/'dialogos.jepa').tok.merges[:248])
    tr,dev=[corpus(tok,p) for p in fileset('chat')[:2]]
    rng=random.Random(seed)
    ids=[[rng.randrange(len(tr)) for _ in range(4)] for i in range(steps)]
    for name,opts in [('Base',{}),('GR',dict(gr=1)),('NG',dict(ng=256)),('GR+NG',dict(gr=1,ng=256)),('Completo',dict(gr=1,ng=256,delta=1,experts=8,top=2))]:
        c=dict(d=32,m=32,z=16,L=2,K=2,T=48,hop=4,span=16,lr=.002,batch=4,seed=seed,dataset='chat',mode='instruction',rolls=4,**opts)
        m=Net(c,tok);m.goal=steps;m.kind='chat'
        m.fingerprint=hashlib.sha256(fileset('chat')[0].read_bytes()).hexdigest()
        start=time.process_time()
        for i,b in enumerate(ids):
            r=train(m,windows([tr[j] for j in b]),4)
            if i%10==0 or i==steps-1:m.history.append(r)
        cpu=time.process_time()-start
        result=score(m,dev[:128],2)
        result.update(name=name,seed=seed,params=m.n,tokens=m.tokens,steps=steps,cpu=cpu,sample=''.join(x['piece'] for x in m.generate('Como funciona a chuva?',2,instruction=True,seed=21,limit=48)))
        print(json.dumps(result,ensure_ascii=False),flush=True)
        if seed==23 and name in ('GR+NG','Completo'):m.save(DATA/('v3.jepa' if name=='GR+NG' else 'moe.jepa'))
        m.close()
if __name__=='__main__':compare(int(sys.argv[1]),int(sys.argv[2]))
