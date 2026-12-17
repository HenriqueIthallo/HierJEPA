from jl import *
import resource
make=bind('tiny',P,I,I,I)
tiny=bind('evaltiny',None,P,P,I,I,I,D,P)
end=bind('endtiny',None,P)
def run(seed,label,steps,seconds=None):
    tr,dev=[Split(p,Tokenizer(),'chat') for p in fileset('chat')[:2]]
    full=label in ['H','H+S','joint','ema','identity','MTP','all']
    c=dict(d=32,m=32,z=16,L=2,K=1,lr=.002,batch=4,seed=seed,mode='dialog',dataset='chat',T=32,
        hop=4 if full else 0,span=16,sadl=.01 if label in ['SADL','H+S','all'] else 0,
        target={'joint':1,'ema':2,'identity':3}.get(label,0),mtp=.08 if label in ['MTP','all'] else 0)
    if label=='CE':c.update(mode='instruction')
    if label=='SIG':c.update(pred=1e-10)
    transformer=label=='Transformer'
    if transformer:
        d=40;ptr=make(d,264,seed);n=264*d+8*d*d+3*d
    else:
        m=Net(c);m.kind='chat';m.fingerprint=tr.hash;n=m.n
    def step(i,train):
        rng=random.Random(seed+10007*(i if train else 100000000+i))
        rows=[(tr if train else dev).row(rng,32,True,False) for _ in range(4)]
        nt=sum(x[3]-x[2] for x in rows)
        if transformer:
            buf=(I*148)();res=(D*2)()
            for j,x in enumerate(rows):buf[j*37:j*37+len(x)]=x
            tiny(ptr,buf,37,4,i+1 if train else 0,.002,res)
            return res[0],res[1],nt,0
        a=m.update(rows,train,seed=rng.randrange(2**31))
        return a['ce'],a['acc'],nt,a['sadl'] or 0
    t=time.perf_counter()
    startcpu=time.process_time()
    training=[]
    for i in range(steps):
        training.append(step(i,True))
        if seconds and time.process_time()-startcpu>=seconds:break
    cpu=time.process_time()-startcpu
    elapsed=time.perf_counter()-t
    valid=[step(i,False) for i in range(24)]
    def avg(i):return sum(a[i]*a[2] for a in valid)/sum(a[2] for a in valid)
    result=dict(model=label,seed=seed,steps=len(training),cpu=cpu,params=n,tokens=sum(a[2] for a in training),ce=avg(0),ppl=math.exp(avg(0)),acc=avg(1),sec=elapsed,active_sadl=sum(a[3]>0 for a in training),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if transformer:end(ptr)
    if label=='all':
        result['plans']={}
        for method in ['auto','direct','hier','graph','branch','both']:
            t=time.perf_counter()
            g=list(m.generate('Como funciona a chuva?',1,planner=method,budget=3,limit=48,instruction=True))
            ids=[x['id'] for x in g[:-1]]
            result['plans'][method]=dict(seconds=time.perf_counter()-t,steps=len(g[-1]['plans']),distinct2=len(set(zip(ids,ids[1:])))/max(1,len(ids)-1),text=''.join(x['piece'] for x in g))
    print(json.dumps(result),flush=True)
    tr.close();dev.close()
if __name__=='__main__':
    prepare_chat()
    if '--cpu' in sys.argv:
        for seed in (23,47):
            for label in ['Transformer','CE','H','all']:run(seed,label,20000,1.5)
        sys.exit()
    for seed in [23,47]:
        for label in ['Transformer','CE','SIG','JEPA','SADL','H','H+S','joint','ema','identity','MTP','all']:
            run(seed,label,int(sys.argv[1]) if len(sys.argv)>1 else 160)
