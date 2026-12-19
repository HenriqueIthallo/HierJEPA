"""Local, read-only interventions on HJ51 residual paths."""
import ctypes as c
import hashlib, json, math, random, struct, threading, time
import engine as e
from mobile import Reader,lib,tok

lib.mask5.argtypes=[c.c_void_p,c.POINTER(c.c_float),c.c_int,c.c_int]
lib.mask5.restype=c.c_int
cancel=threading.Event()
guard=threading.RLock()
report_file=e.data/'analysis51.json'
report=json.loads(report_file.read_text()) if report_file.exists() else {}
running=False

def prompt(i,repeat=0,test=False):
    text=(f'A senha é {i}.'+' livro'*repeat+' Repita a senha.' if test else
          f'O código é {i}.'+' texto'*repeat+' Qual é o código?')
    return [257,261,*tok.encode(text),262]

def ask(r,ids,mask,bypass=False):
    e.check(lib.mask5(r.ptr,(c.c_float*len(mask))(*mask),len(mask),int(bypass))==0,'Máscara inválida')
    lib.reset5(r.ptr)
    for j,t in enumerate(ids[:-1]):
        if j%32==0 and cancel.is_set():raise InterruptedError()
        r.step(t,False)
    z=r.step(ids[-1],True,0.)
    top=max(z)
    norm=math.log(sum(math.exp(x-top) for x in z))+top
    e.check(math.isfinite(norm),'Pesos com valores inválidos')
    return [x-norm for x in z]

def metrics(outputs,refs,targets):
    n=len(outputs)
    result=dict(hits=0,p=0,ce=0,kl=0,flips=0,n=n)
    for a,b,t in zip(outputs,refs,targets):
        top=max(range(len(a)),key=a.__getitem__)
        result['hits']+=int(top==t)
        result['flips']+=int(top!=max(range(len(b)),key=b.__getitem__))
        result['p']+=math.exp(a[t])/n
        result['ce']-=a[t]/n
        result['kl']+=max(0.,sum(math.exp(y)*(y-x) for x,y in zip(a,b)))/n
    return result

def publish(**kw):
    with guard:report.update(kw)

def evaluate(path,opt):
    mode=opt['mode']
    with path.open('rb') as f:
        magic,d,n,mem,pred,loops=struct.unpack('<4s5I',f.read(24))
    e.check(magic==b'HJ51','Selecione um modelo V5')
    names=[f'B{j+1} · {label}' for j in range(n) for label in ('Memória' if mem else 'Local','MLP')]
    names+=['JEPA 16','JEPA 128']+[f'Ciclo {i+1}' for i in range(loops)]
    active=[i for i in range(len(names)) if pred or i not in (2*n,2*n+1)]
    ones=[1.]*len(names)
    def masked(ids):
        a=ones.copy()
        for j in ids:a[j]=0.
        return a
    singles=[(names[i],masked([i]),False,i) for i in active]
    groups=[('Sem recorrência',ones,True,-1)] if mem else []
    if pred:groups.append(('Sem JEPA',masked([2*n,2*n+1]),False,-1))
    groups.append(('Sem ciclos',masked(range(2*n+2,len(names))),False,-1))
    targets=[48+i for i in range(opt['count'])]
    prompts=[prompt(i) for i in range(len(targets))]
    trials=opt['trials']
    total=(len(opt['distances']) if mode=='memory' else 1+len(groups)+len(singles)+(trials+5 if mode=='adversary' else 0))
    publish(total=total*len(targets),names=names,active=active,parameters=e.header(path)['params'],digest=hashlib.sha256(path.read_bytes()).hexdigest())
    r=Reader(path)
    start=time.monotonic()
    def run(label,mask,prompts=prompts,refs=None,bypass=False,idx=-1,show=True):
        out=[]
        for ids in prompts:
            if cancel.is_set():raise InterruptedError()
            publish(stage=label)
            out.append(ask(r,ids,mask,bypass))
            publish(done=report['done']+1,elapsed=time.monotonic()-start)
        stat=metrics(out,refs if refs is not None else out,targets)
        row=dict(label=label,idx=idx,length=len(prompts[0]),**stat)
        if show:publish(rows=report['rows']+[row])
        return out,row
    try:
        if mode=='memory':
            for dist in opt['distances']:
                ps=[prompt(i,dist) for i in range(len(targets))]
                run(f'{len(ps[0])} tokens',ones,ps)
            return
        ref,_=run('Completo',ones)
        ranked=[]
        for label,mask,bypass,idx in groups+singles:
            _,row=run(label,mask,refs=ref,bypass=bypass,idx=idx)
            if idx>=0:ranked.append((row['kl'],idx))
        if mode!='adversary':return
        # Fixed candidate based only on single knockouts on the calibration prompt.
        outside=[idx for _,idx in sorted(ranked)[:len(ranked)//2]]
        candidate=masked(outside)
        _,base=run('Metade menos influente desligada',candidate,refs=ref)
        worst=base['kl'];best=candidate
        rng=random.Random(51)
        for j in range(trials):
            trial=best.copy() if j%2 else candidate.copy()
            edit=outside if j%2==0 else [rng.choice(outside)]
            for idx in edit:trial[idx]=rng.choice((0.,.25,.5,.75,1.))
            _,m=run(f'Busca {j+1}/{trials}',trial,refs=ref,show=False)
            if m['kl']>worst:worst=m['kl'];best=trial
            publish(outside=outside,scales=best,worst=worst)
        run('Pior máscara encontrada',best,refs=ref)
        other=[prompt(i,test=True) for i in range(len(targets))]
        held,_=run('Outra frase · completo',ones,other)
        run('Outra frase · candidato',candidate,other,held)
        run('Outra frase · pior máscara',best,other,held)
    finally:r.close()

def worker(path,opts):
    global running
    try:
        evaluate(path,opts);publish(stage='Concluído')
    except InterruptedError:publish(stage='Cancelado')
    except Exception as err:publish(stage='Falha',error=str(err)[:240])
    finally:
        with guard:
            running=False
            e.atomic(report_file,report)

def action(req):
    global running,report
    with guard:
        op=req['op']
        if op=='cancel':cancel.set()
        elif op=='start':
            e.check(not running and not e.busy,'Aguarde o processo atual')
            path=e.model(req['model'])
            e.check(not e.header(path).get('old'),'Análise disponível para modelos V5')
            mode=req['mode'];e.check(mode in ('memory','profile','adversary'),'Modo desconhecido')
            k=int(req['count']);trials=int(req['trials'])
            e.check(k in (1,3,10) and trials in (4,12,32),'Configuração inválida')
            distances=[0,128,1024]
            if req.get('long'):distances+=[2720,10900,33333]
            opts=dict(mode=mode,model=req['model'],count=k,trials=trials,distances=distances)
            report=dict(opts=opts,rows=[],stage='Preparando',done=0,total=0)
            running=True;cancel.clear()
            threading.Thread(target=worker,args=(path,opts),daemon=True).start()
        return dict(report,running=running)
