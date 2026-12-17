from jl import *
from diagnostics import spectrum
from statistics import mean
roll=bind('roll',I,P,P,I,I,I,I,D,P)
def corpus(tok,path):
    rows=[]
    with path.open() as f:
        for line in f:
            q,a,*_=json.loads(line)
            if len(a)<32:continue
            b=tok.encode(a[:160])
            if len(b)>=32:rows.append(([BOS,USER]+tok.encode(q)[-13:]+[ASSIST],b[:32]))
    return rows
def windows(records):
    return [[len(q)+32,len(q),len(q),len(q)+32]+q+a for q,a in records]
def train(m,rows,hops,lr=.002):
    a=(I*(52*len(rows)))();o=(D*7)()
    for i,row in enumerate(rows):a[52*i:52*i+len(row)]=row
    require(roll(m.ptr,a,52,len(rows),hops,m.step+1,lr,o)==0,'rolagem inválida')
    m.step+=1;m.text_steps+=1;m.tokens+=32*len(rows)
    return dict(step=m.step,ce=o[1],loss=o[0],pred=o[2],norm=o[6],lr=lr,nt=32*len(rows))
def score(m,dev,loops=1):
    true=[];wrong=[];first=[];control=[];acc=[]
    for i,(q,a) in enumerate(dev):
        for query,record,head in [(q,true,first),(dev[(i+1)%len(dev)][0],wrong,control)]:
            seq=query+a
            ls=[]
            for j,t in enumerate(seq[:-1]):
                y=m.logits(t,loops,j==0)
                if j+1<len(query):continue
                peak=max(y)
                ls.append(peak+math.log(sum(math.exp(x-peak) for x in y))-y[seq[j+1]])
                if record is true:acc.append(int(y[seq[j+1]]==peak))
            head.append(mean(ls[:4]));record.append(mean(ls))
    X=[m.vector(m.tok.decode(q[2:-1]),loops) for q,a in dev[:12]]
    return dict(ce=mean(true),acc=mean(acc),delta=mean(wrong)-mean(true),delta4=mean(control)-mean(first),wins=sum(x<y for x,y in zip(true,wrong)),rank=spectrum(X)['rank'])
def main(seed,steps):
    prepare_chat()
    tok=Tokenizer(Net.load(BASE/'dialogos.jepa').tok.merges[:248])
    tr,dev=[corpus(tok,p) for p in fileset('chat')[:2]]
    dev=dev[:64] if steps==400 else corpus(tok,fileset('chat')[2])[:256]
    rng=random.Random(seed);ids=[[rng.randrange(len(tr)) for _ in range(4)] for i in range(steps)]
    for name,hops in [('CE',-1),('V2',-2),('Dupla',0),('Direta',1),('Roll4',4)]:
        c=dict(d=32,m=32,z=16,L=2,K=1,T=48,hop=4,span=16,lr=.002,batch=4,seed=seed,dataset='chat',mode='dialog' if hops==-2 else 'instruction')
        m=Net(c,tok);m.goal=steps;m.kind='chat'
        m.fingerprint=hashlib.sha256(fileset('chat')[0].read_bytes()).hexdigest()
        start=time.process_time()
        for i,b in enumerate(ids):
            rows=windows([tr[j] for j in b])
            r=m.update(rows,seed=i) if hops<0 else train(m,rows,hops)
            if i%10==0 or i==steps-1:m.history.append(r)
        cpu=time.process_time()-start
        result=score(m,dev)
        result.update(name=name,seed=seed,params=m.n,tokens=m.tokens,steps=steps,cpu=cpu,train_groups=len(tr),last_pred=r.get('pred'),sample=''.join(x['piece'] for x in m.generate('Como funciona a chuva?',1,instruction=True,seed=21,limit=48)))
        print(json.dumps(result,ensure_ascii=False),flush=True)
        if seed==23 and hops==4:m.save(DATA/('roll4-%d.jepa'%steps))
        m.close()
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 23,int(sys.argv[2]) if len(sys.argv)>2 else 400)
