"""Diagnósticos pareados no dev. Não atribui notas de raciocínio."""
from jl import *
from plans import cos
prepare_chat()
m=Net.load(BASE/'hier.jepa')
sp=Split(fileset('chat')[1],m.tok,'chat')
rows=[sp.get(i) for i in range(32)]
def evaluate(a,b):
    prefix=[BOS,USER]+a[-24:]+[ASSIST]
    ids=prefix+b[:16];v=0
    for i,x in enumerate(ids[:-1]):
        y=m.logits(x,1,i==0)
        if i+1<len(prefix):continue
        mx=max(y);v+=mx+math.log(sum(math.exp(u-mx) for u in y))-y[ids[i+1]]
    return v/min(len(b),16)
loss=[];wrong=[]
for i,(a,b,*_) in enumerate(rows):
    loss.append(evaluate(a,b));wrong.append(evaluate(rows[(i+1)%len(rows)][0],b))
print('CE média por resposta, contexto original / trocado',sum(loss)/len(rows),sum(wrong)/len(rows),'vitórias',sum(x<y for x,y in zip(loss,wrong)),len(rows))
for method in ['auto','direct','hier','graph','branch','both']:
    times=[];reps=[];trajectory=[];match=[]
    for a,b,*_ in rows[:6]:
        t=time.perf_counter()
        g=list(m.generate(m.tok.decode(a[-24:]),1,limit=32,seed=42,instruction=True,planner=method,budget=3))
        times.append(time.perf_counter()-t)
        ids=[part['id'] for part in g[:-1]]
        reps.append(1-len(set(zip(ids,ids[1:])))/max(1,len(ids)-1))
        if ids:
            match.append(cos(m.vector(m.tok.decode(ids),1),m.vector(m.tok.decode(b[:32]),1)))
            trajectory.append(sum(1-cos(m.vector(m.tok.decode(ids[:k]),1),m.vector(m.tok.decode(ids[:k+4]),1)) for k in range(4,len(ids)-3,4))/max(1,len(ids)//4-1))
    print(method,'tempo, repetição, cosseno interno com referência, deslocamento angular',*[round(sum(x)/max(1,len(x)),5) for x in [times,reps,match,trajectory]])
