"""Núcleo local. Apenas bibliotecas da instalação padrão de Python 3."""
import ctypes as C, array, hashlib, json, math, os, random, re, struct, sys, time, functools, codecs
from collections import Counter
from pathlib import Path
BASE=Path(__file__).resolve().parent
DATA=Path(os.environ.get("JEPA_HOME",str(BASE/"local"))).resolve()
DATA.mkdir(exist_ok=True,parents=True)
I=C.c_int;D=C.c_double;F=C.c_float;P=C.c_void_p
lib=C.CDLL(str(BASE/'libjepa.so'))
def bind(name,restype,*args):
    fn=getattr(lib,'jl_'+name);fn.argtypes=list(args);fn.restype=restype
    return fn
new=bind('new',P,*[I]*7);delete=bind('free',None,P)
count=bind('count',I,P,I); cp=bind('copy',None,P,P,I,I)
batch=bind('batch',I,P,P,I,I,D,D,D,D,I,I,I,D,D,D,P)
next_token=bind('next',I,P,I,I,I,P);embed=bind('embed',I,P,P,I,I,P)
setup=bind('setup',None,P,I,I,I,D,D)
state_io=bind('state',None,P,I,P)
PAD,BOS,EOS,SEP,MASK,USER,ASSIST,SYS=range(256,264)
SPECIAL=['PAD','BOS','EOS','SEP','MASK','USER','ASSISTANT','SYSTEM']
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(o):return json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
def atomic(p,bytes_):
    tmp=p.with_suffix(p.suffix+'.writing')
    with tmp.open('wb') as f:f.write(bytes_); f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def require(ok,msg):
    if not ok: raise ValueError(msg)
def interval(v,lo,hi,intonly=False):
    require(type(v) in ((int,) if intonly else (int,float)) and lo<=v<=hi,'Valor fora do intervalo %s a %s'%(lo,hi))
    return v

class Tokenizer:
    def __init__(self,merges=()):
        require(type(merges) in (list,tuple) and len(merges)<=1784,'Vocabulário inválido')
        self.words=[bytes([i]) for i in range(256)]+[b'']*8
        self.rules={};self.merges=list(merges)
        for i,(a,b) in enumerate(merges,264):
            for v in a,b:
                require(type(v)==int and (0<=v<256 or 264<=v<i),'Fusão inválida')
            word=self.words[a]+self.words[b]
            require(len(word)<=64 and (a,b) not in self.rules,'Fusão longa ou repetida')
            self.words.append(word);self.rules[a,b]=i
        self.size=len(self.words)
        self.piece=functools.lru_cache(12000)(self._piece)
    def _piece(self,b):
        x=list(b)
        while len(x)>1:
            best,index=min(((self.rules.get((a,c),65536),j) for j,(a,c) in enumerate(zip(x,x[1:]))),default=(65536,0))
            if best==65536:break
            x[index:index+2]=[best]
        return x
    def encode(self,s):
        if self.size==264:return list(s.encode())
        return [x for w in re.findall(r' ?\w{1,24}|[^\w]',s) for x in self.piece(w.encode())]
    def decode(self,ids):return b''.join(self.words[i] for i in ids).decode('utf-8','replace')
    @staticmethod
    def learn(lines,target):
        freqs=Counter()
        for s in lines:
            freqs.update(w.encode() for w in re.findall(r' ?\w{1,24}|[^\w]',s) if len(w.encode())>1)
        seq={i:list(s) for i,s in enumerate(freqs)};weight=list(freqs.values());pairs=Counter();idx={}
        def adjust(i,k):
            s=seq[i]
            for p in zip(s,s[1:]):
                pairs[p]+=weight[i]*k
                if k>0:idx.setdefault(p,set()).add(i)
                else:idx[p].discard(i)
        for i in seq:adjust(i,1)
        merges=[];length=[1]*264
        for token in range(264,target):
            if not pairs:break
            p,n=pairs.most_common(1)[0]
            if n<2:break
            if length[p[0]]+length[p[1]]>64:pairs[p]=-10**12;continue
            merges.append(p);length.append(length[p[0]]+length[p[1]])
            for i in sorted(idx[p]):
                adjust(i,-1);s=seq[i];j=0;r=[]
                while j<len(s):
                    if j+1<len(s) and (s[j],s[j+1])==p:r.append(token);j+=2
                    else:r.append(s[j]);j+=1
                seq[i]=r;adjust(i,1)
        return Tokenizer(merges)
def fileset(key):
    require(isinstance(key,str) and re.fullmatch(r'(gsd|dom|chat|u[0-9a-f]{16})',key),'Fonte inválida')
    root=(BASE/'corpus') if key in ('gsd','dom') else DATA
    if key in ('gsd','dom'):
        for folder in (root, DATA/'corpus',Path.home()/'HierV3'/'corpus'):
            if all((folder/(key+'_'+part+'.txt')).is_file() for part in ('train','dev','test')):
                root=folder
                break
    return [root/(key+'_'+part+'.txt') for part in ('train','dev','test')]
def prepare_chat():
    import gzip
    src=BASE/'corpus'/'Conversas-PTBR-12k.jsonl.gz'
    paths=fileset("chat")
    checksum="97178e7f4ef953eddde3fbc200a7b0de71e82935363690aa678e56c5ec8c6620"
    done=DATA/"chat.version"
    if all(p.exists() for p in paths) and done.exists() and done.read_text()==checksum:return
    h=hashlib.sha256()
    with src.open('rb') as file:
        for piece in iter(lambda:file.read(65536),b''):h.update(piece)
    require(h.hexdigest()==checksum,'Reinstale o arquivo de conversas original.')
    print("Preparando as 12.000 conversas…",flush=True)
    names=['train','dev','test'];counts=[0,0,0]
    tmp=[p.with_suffix('.tmp') for p in paths]
    out=[p.open('wb') for p in tmp]
    try:
        with gzip.open(src,'rb') as f:
            for li in f:
                data=json.loads(li);k=names.index(data['split'])
                out[k].write(dump([t['content'] for t in data['messages']])+bytes([10]));counts[k]+=1
    finally:
        for o in out:o.close()
    require(counts==[10800,600,600],'Partições de conversa incompletas.')
    for new,p in zip(tmp,paths):os.replace(new,p)
    atomic(done,checksum.encode())
class Split:
    def __init__(self,path,tok,kind):
        self.tok=tok;self.kind=kind;self.f=path.open('rb');self.offsets=array.array('Q')
        h=hashlib.sha256();pos=0
        for line in self.f:
            self.offsets.append(pos);pos+=len(line);h.update(line)
        self.hash=h.hexdigest()
        require(self.offsets,'Partição vazia')
        self.get=functools.lru_cache(512)(self._get)
    def close(self):self.get.cache_clear();self.f.close()
    def _get(self,i):
        self.f.seek(self.offsets[i]);s=self.f.readline().decode().strip()
        if self.kind=='text':return self.tok.encode(s),[]
        if self.kind=='chat':return [self.tok.encode(s) for s in json.loads(s)]
        a,b=json.loads(s)
        return self.tok.encode(a),self.tok.encode(b)
    def row(self,rng,T,instruct,pair):
        doc=self.get(rng.randrange(len(self.offsets)))
        if self.kind=='chat':
            q,r,q2,r2=doc
            a,b=(q,r) if rng.random()<.5 else (q+[ASSIST]+r+[EOS,USER]+q2,r2)
        else:a,b=doc
        if instruct:
            # Reserva pelo menos um alvo de resposta; escolhe também trechos no interior de respostas longas.
            x=[BOS,USER]+a+[ASSIST];k=len(x)
            x+=b+[EOS]
            offset=max(0,k-T//2) if len(b)>T and rng.random()<.3 else rng.randint(max(0,k-T//2),max(0,k-T//2,len(x)-T-1))
            x=x[offset:offset+T+1]
            # Na primeira janela A é o contexto, B a continuação. Em janelas internas,
            # A é o prefixo local da resposta. A máscara textual é independente.
            first=max(1,k-offset)
            split=first if first>1 and first<=len(x)-2 else len(x)//2
            return [len(x),split,first,len(x)]+x
        if pair:
            def crop(v):
                j=rng.randint(0,max(0,len(v)-T))
                return v[j:j+T]
            u=crop(a);v=crop(b)
            return [len(u)+len(v),len(u),1,len(u)]+u+v
        x=[BOS]+a+([SEP]+b if b else [])+[EOS]
        o=rng.randint(0,max(0,len(x)-T-1));x=x[o:o+T+1]
        k=max(1,len(x)*2//3)
        return [len(x),k,1,len(x)]+x
LIMIT=52_000_000 if os.environ.get("HIER_LARGE")=="1" else 10_500_000
DEFAULT=dict(gr=0,ng=0,experts=0,top=2,delta=0,rolls=0,threads=1,qat=0,hop=0,span=16,target=0,sadl=0.,mtp=0.,duty=100,thermal=0,d=64,m=64,z=32,L=2,K=2,T=48,batch=4,seed=42,lr=.0025,clip=1.,wd=.01,ce=1.,pred=.08,views=0.,reg=.005,slices=16,mode='hybrid',schedule='fixed',dataset='gsd')
PRESETS={'Debug':(32,2,264),'Leve':(64,2,264),'Compacto':(96,3,512),'Nano':(176,6,1024),'Micro':(448,5,1024),'Small':(544,8,1024),'Base':(816,7,1024),'Medium':(960,9,1024),'Large':(992,14,1024),'XL':(1408,14,1024),'Experimental':(1792,18,1024)}
for label,goal in zip(('Nano','Micro','Tiny','Small','Base','Large','Experimental'),(1,5,15,30,100,500,1000)):
    L={1:6,5:6,15:8,30:10,100:12,500:18,1000:20}[goal]
    width=min(range(32,4097,8),key=lambda w:abs((3*L+8.75)*w*w+1024*w-goal*1e6))
    PRESETS[label]=(width,L,1024)
PRESETS={x:PRESETS[x] for x in ('Debug','Leve','Compacto','Nano','Micro','Tiny','Small','Base','Large','Experimental')}
def parameters(c,v):
    d,m,z,L=c['d'],c['m'],c['z'],c['L']
    ng=c.get('ng',0);ne=c.get('experts',0)
    extra=8*z*c.get('gr',0)+(16*ng+8*d if ng else 0)+ne*z*(1+2*z)+16*z*c.get('delta',0)
    return extra+(4*z*z if c.get("hop") else 0)+v*d+L*(3*d*m+2*m+d)+2*d*z+3*z*z+3*z+6*d*d+4*d
def configure(changes,tokenizer):
    cfg=DEFAULT.copy()
    cfg.update({k:v for k,v in changes.items() if k in cfg})
    for k,low,high in [('d',16,2048),('m',8,2048),('z',4,1024),('L',1,20),('K',0,8),('T',8,192),('batch',1,32),('slices',2,256),('seed',0,2147483646)]:interval(cfg[k],low,high,True)
    for k in ('ce','pred','views','reg'):interval(cfg[k],0,10)
    interval(cfg['lr'],1e-6,.03);interval(cfg['clip'],.01,20);interval(cfg['wd'],0,1)
    require(cfg['schedule'] in ('fixed','cosine'),'Agendamento inválido')
    mode=cfg['mode']
    require(mode in ['text','views','future','hybrid','instruction','dialog'],'Modo inválido')
    if mode in ('text','instruction'):cfg.update(pred=0.,views=0.,reg=0.)
    if mode=='views':cfg.update(ce=0.,pred=0.)
    if mode=='future':cfg.update(ce=0.,views=0.)
    if mode in ('text','instruction','hybrid','dialog'):require(cfg['ce']>0,'Ative a perda textual')
    if mode in ('future','views','hybrid','dialog'):
        require(cfg['pred']+cfg['views']>0,'Ative o objetivo latente')
        require(cfg['reg']>0 and cfg['batch']>=2,'JEPA precisa de SIGReg e pelo menos 2 pares')
    for key,lo,hi in [('hop',0,64),('span',2,192),('duty',10,100),('thermal',0,95),('target',0,3)]:interval(cfg[key],lo,hi,True)
    interval(cfg['threads'],1,4,True)
    require(cfg['qat'] in (0,4,8) and type(cfg['qat'])==int,'Bits inválidos')
    require(not (cfg['qat'] and cfg['target']==2),'Escolha QAT ou EMA')
    require(cfg['hop']<cfg['span'],'O intervalo do plano deve superar o do segmento')
    for key in ('sadl','mtp'):interval(cfg[key],0,1)
    if not cfg['ce']:cfg['mtp']=0.
    if not cfg['reg']:cfg['sadl']=0.
    for k,hi in [('gr',1),('ng',65536),('experts',64),('delta',1),('rolls',8)]:interval(cfg[k],0,hi,True)
    interval(cfg['top'],2,8,True)
    require(not cfg['experts'] or cfg['experts']>=cfg['top'],'Especialistas insuficientes para o Top-K')
    require(cfg['K'] or not (cfg['gr'] or cfg['experts']),'Ative ao menos um loop')
    if cfg['rolls']:
        require(cfg['mode']=='instruction' and cfg['T']==48 and cfg['target']==0 and not cfg['qat'] and not cfg['mtp'],'Roll usa instruções, janela 48, FP32 e preditor padrão')
        require(cfg['wd']==.01 and cfg['clip']==1 and cfg['ce']==1,'Roll exige decay 0,01, clipping 1 e CE 1')
    fileset(cfg['dataset'])
    require(parameters(cfg,tokenizer.size)<=LIMIT,'Acima do limite de parâmetros deste servidor.')
    return cfg
class Net:
    def __init__(self,cfg=None,tok=None):
        self.tok=tok or Tokenizer()
        c=self.c=configure(cfg or {},self.tok)
        self.ptr=new(c['d'],c['m'],c['z'],c['L'],c['K'],self.tok.size,c['seed'])
        require(self.ptr,'Falha ao alocar modelo')
        setup(self.ptr,c['hop'],c['span'],c['target'],c['sadl'],c['mtp'])
        bind('policy',None,P,I,I)(self.ptr,c['threads'],c['qat'])
        self.compacted=0
        require(not bind('extend',I,P,I,I,I,I,I)(self.ptr,c['gr'],c['ng'],c['experts'],c['top'],c['delta']),'Falha ao alocar extensões')
        self.n=count(self.ptr,1);self.core=count(self.ptr,0)
        require(self.core==parameters(c,self.tok.size),'Contagem de parâmetros incorreta')
        self.step=self.text_steps=self.tokens=0;self.history=[];self.fingerprint=None
        self.origin=0;self.goal=0;self.kind='text'
    def close(self):
        if getattr(self,'ptr',None):delete(self.ptr);self.ptr=None
    def __del__(self):self.close()
    def update(self,rows,training=True,lr=None,seed=1):
        require(not self.compacted,'Somente inferência')
        c=self.c;stride=max(map(len,rows));n=len(rows)
        buf=(I*(stride*n))();out=(D*14)()
        for i,row in enumerate(rows):
            require(1<=row[1]<row[0] and row[0]==len(row)-4 and 1<=row[2]<=row[3]<=row[0] and min(row[4:])>=0 and max(row[4:])<self.tok.size,'Janela inválida')
            buf[i*stride:i*stride+len(row)]=row
        lr=c['lr'] if lr is None else lr
        rc=batch(self.ptr,buf,stride,n,c['ce'],c['pred'],c['views'],c['reg'],c['slices'],seed,self.step+1 if training else 0,lr,c['clip'],c['wd'],out)
        if rc or not all(map(math.isfinite,out)):raise ValueError('Passo inválido. Reduza a taxa de aprendizado ou a janela.')
        if training:
            self.step+=1
            if c['ce']:self.text_steps+=1;self.tokens+=int(out[5])
        return dict(sadl=out[7] if c['sadl'] else None,near=out[8] if c['hop'] and c['pred'] else None,mtp=out[9] if c['mtp'] else None,acc=out[10] if c['ce'] else None,demand=out[11],exc=out[12],trans=out[13],loss=out[0],ce=out[1] if c['ce'] else None,pred=out[2] if c['pred'] else None,views=out[3] if c['views'] else None,reg=out[4] if c['reg'] else None,nt=int(out[5]) if c['ce'] else 0,norm=out[6],lr=lr,step=self.step)
    def run(self,split,training=True,idx=0):
        c=self.c;i=self.step if training else 100000000+idx
        rng=random.Random(c['seed']+i*10007)
        f=1
        if c['schedule']=='cosine' and self.goal>self.origin:
            t=(self.step-self.origin+1)/(self.goal-self.origin)
            f=min(1,t/.05) if t<=.05 else .1+.45*(1+math.cos(math.pi*min(1.,(t-.05)/.95)))
        if c['rolls']:
            from roll import windows,train
            samples=[]
            for _ in range(100*c['batch']):
                q,a,*_=split.get(rng.randrange(len(split.offsets)))
                if len(a)<32:continue
                samples.append(([BOS,USER]+q[-13:]+[ASSIST],a[:32]))
                if len(samples)==c['batch']:break
            require(len(samples)==c['batch'],'Roll requer respostas com pelo menos 32 tokens')
            if training:return train(self,windows(samples),c['rolls'],c['lr']*f)
            rows=windows(samples)
        else:
            rows=[split.row(rng,c['T'],c['mode'] in ('instruction','dialog'),bool(c['views'])) for _ in range(c['batch'])]
        return self.update(rows,training,c['lr']*f,rng.randrange(2**31))
    def validate(self,split,n=4):
        scores=[self.run(split,False,i) for i in range(n)]
        tokens=sum(a['nt'] for a in scores)
        ce=sum((a['ce'] or 0)*a['nt'] for a in scores)/tokens if tokens else None
        return dict(accuracy=sum(a["nt"]*(a["acc"] or 0) for a in scores)/max(tokens,1),val=ce,v_loss=sum(a['loss'] for a in scores)/n,val_tokens=tokens,ppl=math.exp(ce) if ce is not None and ce<700 else None)
    def compact(self,bits):
        require(not self.compacted and bits in (4,8),'Use 4 ou 8 bits uma vez')
        n=bind('compact',C.c_longlong,P,I)(self.ptr,bits)
        require(n>0,'Falha ao compactar')
        self.compacted=n
        return n
    def pack(self,i):
        require(not self.compacted,'Pesos compactados são só para inferência')
        require(i in range(4 if self.c['target']==2 else 3),'Bloco inválido')
        b=bytearray(4*self.n);cp(self.ptr,(F*self.n).from_buffer(b),i,0);return b
    def save(self,path):
        require(sys.byteorder=='little','Hardware não suportado')
        meta={k:getattr(self,k) for k in ('c','step','tokens','text_steps','goal','origin','kind','fingerprint')}
        head=dump(dict(meta,merges=self.tok.merges,history=self.history[-500:],size=self.n))
        tmp=path.with_suffix('.partial')
        h=hashlib.sha256()
        with tmp.open('wb') as f:
            for i in range(-1,4 if self.c['target']==2 else 3):
                part=b'JLABv1\r\n'+struct.pack('<I',len(head))+head if i<0 else self.pack(i)
                f.write(part);h.update(part);del part
            f.write(h.digest());f.flush();os.fsync(f.fileno())
        if path.exists():os.replace(path,path.with_suffix('.prev'))
        os.replace(tmp,path)
    @classmethod
    def load(cls,path):
        with path.open('rb') as f:
            magic=f.read(12);require(magic[:8]==b'JLABv1\r\n','Formato .jepa desconhecido')
            length=struct.unpack('<I',magic[8:])[0];require(length<=2000000,'Cabeçalho inválido')
            raw=f.read(length);m=json.loads(raw)
            tok=Tokenizer(m['merges']);c=configure(m['c'],tok)
            n=parameters(c,tok.size)+c['z']**2+c['z']
            blocks=4 if c['target']==2 else 3
            require(m['size']==n and path.stat().st_size==44+length+n*4*blocks,'Tamanho de checkpoint incompatível')
            h=hashlib.sha256(magic+raw)
            for _ in range(blocks):h.update(f.read(n*4))
            require(f.read(32)==h.digest(),'SHA-256 incorreto. Arquivo corrompido.')
            net=cls(c,tok);f.seek(12+length)
            for i in range(blocks):
                b=bytearray(f.read(n*4));cp(net.ptr,(F*n).from_buffer(b),i,1);del b
        for key in ('step','text_steps','tokens','origin','goal'):setattr(net,key,interval(m[key],0,10**14,True))
        require(net.step<2**30 and net.goal<2**30,'Contador inválido')
        net.fingerprint=m['fingerprint'];net.kind=m['kind'];net.history=m['history'][-500:]
        require(type(net.history)==list and all(type(x)==dict and all(v is None or type(v) in (int,float) and math.isfinite(v) for v in x.values()) for x in net.history),'Registro inválido')
        return net
    def logits(self,t,k,reset):
        interval(t,0,self.tok.size-1,True);interval(k,0,8,True)
        out=(F*self.tok.size)()
        require(not next_token(self.ptr,t,k,int(reset),out),'Erro na geração')
        return list(out)
    def probe(self,text,k):
        ids=self.tok.encode(text)[:192];require(ids,'Texto vazio')
        interval(k,0,8,True);d,z=self.c['d'],self.c['z']
        a=(F*(d+4*z))()
        require(not bind('probe',I,P,P,I,I,P)(self.ptr,(I*len(ids))(*ids),len(ids),k,a),'Erro de sonda')
        return [a[:d]]+[a[d+j*z:d+(j+1)*z] for j in range(4)]
    def vector(self,text,k):
        interval(k,0,8,True)
        ids=self.tok.encode(text)[:192];require(ids,'Texto vazio')
        out=(F*self.c['z'])()
        require(not embed(self.ptr,(I*len(ids))(*ids),len(ids),k,out),'Erro nos vetores')
        return list(out)
    def generate(self,prompt,loops,temp=.75,topk=32,topp=.93,penalty=1.05,limit=180,seed=42,instruction=False,cancel=lambda:False,planner="auto",budget=2,turns=None):
        require(type(prompt)==str and len(prompt)<=4096,'Entrada muito extensa')
        interval(temp,0,3);interval(topk,0,2048,True);interval(topp,.001,1);interval(limit,1,1024,True)
        interval(penalty,1,3);interval(seed,0,2**31-1,True)
        ids=[BOS]+([USER] if instruction else [])+self.tok.encode(prompt)[-512:]+([ASSIST] if instruction else [])
        if turns and instruction:
            require(isinstance(turns,list) and len(turns)<=4,'Histórico inválido')
            old=[]
            for q,a in turns:
                require(all(isinstance(t,str) and len(t)<=4096 for t in [q,a]),'Turno inválido')
                old.extend([USER]+self.tok.encode(q)+[ASSIST]+self.tok.encode(a)+[EOS])
            ids=[BOS]+(old+ids[1:])[-512:]
        rng=random.Random(seed);dec=codecs.getincrementaldecoder('utf-8')('replace')
        t0=time.perf_counter()
        for j,t in enumerate(ids):
            if cancel():return
            logits=self.logits(t,loops,j==0)
        from plans import Planner
        plan=Planner(self,planner,interval(budget,1,6,True),loops)
        first=None;generated=0
        for _ in range(limit):
            if cancel():break
            for i in set(ids[-64:]):logits[i]=logits[i]*penalty if logits[i]<0 else logits[i]/penalty
            # Não emitir bytes de controle binários nem marcadores internos.
            valid=[i for i in range(len(logits)) if i in (9,10,EOS) or 32<=i<256 or i>=264]
            order=sorted(valid,key=logits.__getitem__,reverse=True)[:topk or len(valid)]
            token=order[0]
            if temp>0:
                w=[math.exp((logits[i]-logits[token])/temp) for i in order]
                cutoff=sum(w)*topp;total=0
                for j,v in enumerate(w):
                    total+=v
                    if total>=cutoff:break
                token=rng.choices(order[:j+1],weights=w[:j+1])[0]
            if generated%max(1,self.c['hop'])==0 and plan.active:
                token=plan.choose(order,logits,token)
            if token==EOS:break
            ids.append(token);generated+=1;now=time.perf_counter()
            if first is None:first=now
            yield dict(piece=dec.decode(self.tok.words[token]),id=token,n=generated,ttft=(first-t0)*1000,tps=(generated-1)/max(1e-9,now-first) if generated>1 else None)
            logits=self.logits(token,loops,False)
        yield dict(piece=dec.decode(b'',final=True),done=True,n=generated,plans=plan.trace)

