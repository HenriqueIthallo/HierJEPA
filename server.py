"""Servidor de uso individual. Restrito ao loopback, sem chamadas de IA ou CDNs."""
from jl import *
from v4 import bridge
from diagnostics import *
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
import sys,secrets,threading,shutil,socket,traceback,contextlib
from collections import deque
AUTH=secrets.token_urlsafe(24)
ACTIVE=DATA/'ativo.txt'
EXAMPLE=BASE/'exemplo.jepa'
lock=threading.RLock()
stop=threading.Event();save_now=threading.Event();exit_server=threading.Event()
logs=deque(maxlen=100)
info={'phase':'idle','saved':0,'msg':'','name':'exemplo','sample':''}
net=None
def log(s):
    msg=time.strftime('%H:%M:%S')+'   '+str(s)[:550]
    print(msg,flush=True);logs.append(msg)
def pathof(name):
    if name=='exemplo':return EXAMPLE
    if name in ('v3','moe'):return BASE/(name+'.jepa')
    if name=='roll':return BASE/'roll4-2000.jepa'
    if name=='hier':return BASE/'hier.jepa'
    if name=='dialogos':return BASE/'dialogos.jepa'
    require(isinstance(name,str) and re.fullmatch(r'[0-9]{8}-[0-9]{6}-[0-9a-f]{6}',name),'ID inválido')
    return DATA/(name+'.jepa')
def unique():return time.strftime('%Y%m%d-%H%M%S-')+secrets.token_hex(3)
def setactive(name):atomic(ACTIVE,name.encode())
def datasetinfo(key):
    fileset(key)
    if key=='chat':return dict(name='Conversas PT-BR · 12k',kind='chat',rows=[10800,600,600],key=key,source='UltraChatBR · diálogos sintéticos traduzidos · 2 rodadas')
    if key=='gsd':return dict(name='Português GSD',kind='text',rows=[9574,1199,1191],key=key,source='Universal Dependencies · Brasil · blogs e notícias')
    if key=='dom':return dict(name='Dom Casmurro',kind='text',rows=[132,8,8],key=key,source='Machado de Assis · ortografia da edição original')
    return json.loads((DATA/(key+'.dataset')).read_bytes())
def catalog():
    return [datasetinfo(k) for k in ['chat']+[key for key in ('gsd','dom') if all(p.is_file() for p in fileset(key))]+[p.stem for p in sorted(DATA.glob('*.dataset'))]]
def listmodels():
    result=[]
    for p in [BASE/'v3.jepa',BASE/'moe.jepa',BASE/'roll4-2000.jepa',BASE/'hier.jepa',EXAMPLE,BASE/'dialogos.jepa']+sorted(DATA.glob('*.jepa'),reverse=True):
        if not p.exists():continue
        try:
            with p.open('rb') as f:
                head=f.read(12);m=json.loads(f.read(min(2_000_000,struct.unpack('<I',head[8:])[0])))
            result.append(dict(name=("roll" if p.name=="roll4-2000.jepa" else p.stem),bytes=p.stat().st_size,step=m['step'],params=m['size'],val=next((x.get('val') for x in reversed(m['history']) if x.get('val')!=None),None),v3=any(m['c'].get(k) for k in ('gr','ng','delta','experts')),hop=m['c'].get('hop',0),mode=m['c']['mode'],dataset=m['c']['dataset']))
        except Exception:result.append(dict(name=p.stem,error='Cabeçalho ilegível',bytes=p.stat().st_size))
    return result
def import_data(raw,name,kind):
    require(kind in ('text','pairs','instruction'),'Tipo inválido')
    s=raw.decode('utf-8-sig');require('\0' not in s,'Envie texto UTF-8')
    if name.lower().endswith('.json'):
        obj=json.loads(s);require(type(obj)==list,'Use um array JSON')
        s='\n'.join((str(x).replace('\n',' ') if kind=='text' else json.dumps(x,ensure_ascii=False)) for x in obj)
    files=[[],[],[]];seen=set();fragments=set();removed=0
    for i,li in enumerate(s.splitlines(),1):
        if not li.strip():continue
        if kind!='text':
            try:
                v=json.loads(li)
                a,b=(v['a'],v['b']) if kind=='pairs' else (v['input'],v['output'])
                require(all(type(x)==str and 1<len(x.strip())<=4096 for x in (a,b)),'')
            except Exception:raise ValueError('JSONL inválido na linha %d. Use os dois campos de texto solicitados.'%i)
            parts=[dump([a,b])];key=a if kind=='instruction' else '\n'.join(sorted([a,b]))
        else:
            key=li.strip()
            parts=[key[j:j+4096].encode() for j in range(0,len(key),4096) if len(key[j:j+4096])>3]
        if not parts:removed+=1;continue
        if kind=='text':
            fresh=[]
            for piece in parts:
                frag=sha(' '.join(piece.decode().casefold().split()).encode())
                if frag not in fragments:fresh.append(piece);fragments.add(frag)
            if not fresh:removed+=1;continue
            parts=fresh
        code=sha(' '.join(key.lower().split()).encode())
        if code in seen:removed+=1;continue
        seen.add(code)
        require(len(seen)<=150000,'Use até 150.000 linhas distintas por arquivo.')
        # Atribui todos os fragmentos da linha original à mesma partição.
        files[0].append((code,parts))
    require(len(seen)>=10,'Use pelo menos 10 linhas diferentes e com 4 ou mais caracteres.')
    ordered=sorted(files[0]);s=max(1,len(ordered)//10)
    groups=[ordered[2*s:],ordered[s:s*2],ordered[:s]]
    key='u'+sha(kind.encode()+raw)[:16];sizes=[]
    for p,group in zip(fileset(key),groups):
        records=[r for _,sub in group for r in sub]
        atomic(p,b'\n'.join(records)+b'\n');sizes.append(len(records))
    meta=dict(name=name[:60] or key,key=key,kind=kind,rows=sizes,source='Importado · '+str(removed)+' linhas descartadas')
    atomic(DATA/(key+'.dataset'),dump(meta));log('Dataset importado • '+key)
    return meta
def summary():
    c=net.c;z=c['z'];ng=c['ng'];ne=c['experts']
    active=net.core-(3*z*z if c['hop'] else 0)-(16*ng-16 if ng else 0)
    if ne:active-=(ne-c['top'])*2*z*z
    if not c['K']:active-=3*z*z+3*z
    return dict(active=active,c=net.c,params=net.core-(net.c['z']**2 if net.c['hop'] else 0),total=net.n,vocab=net.tok.size,history=net.history[-340:],step=net.step,tokens=net.tokens,text_steps=net.text_steps,goal=net.goal,origin=net.origin,source=net.c['dataset'])
def snapshot():
    with lock:
        return dict(sensors=sensors(),info=info.copy(),**summary(),logs=list(logs)[-50:])
def loadmodel(name):
    global net
    path=pathof(name)
    try:obj=Net.load(path)
    except Exception:
        prev=path.with_suffix('.prev')
        if name in ('exemplo','v3','moe','roll','hier','dialogos') or not prev.exists():raise
        obj=Net.load(prev);os.replace(prev,path)
        log('Recuperação pelo checkpoint anterior após falha de integridade.')
    if net:net.close()
    net=obj;setactive(name)
    info.update(phase='idle',name=name,saved=net.step,sample='',msg='')
    log('Modelo '+name+' • SHA-256 conferido • passo '+str(net.step))
def begin():
    global net
    name=ACTIVE.read_text().strip() if ACTIVE.exists() else 'v3'
    try:loadmodel(name)
    except Exception as e:
        log('Falha na restauração: '+str(e))
        if name!='exemplo' and EXAMPLE.exists():loadmodel('exemplo')
        else:net=Net();info.update(name='inicial')
def store():
    name=info['name'];require(name not in ('exemplo','inicial','v3','moe','roll','hier','dialogos'),'Crie uma sessão de treino para salvar.')
    net.save(pathof(name));setactive(name)
    info['saved']=net.step;save_now.clear()
def weights_for(c,src):
    kind=src['kind']
    require(c['mode'] not in ('instruction','dialog') or kind in ('chat','instruction'),'Importe dados de instrução no formato JSONL.')
    require(not c['views'] or kind=='pairs','Duas vistas exige pares JSONL com campos a e b.')
    require(not (c['views'] and c['pred']),'Escolha pares ou futuro como alvo auxiliar.')
    return kind
def fit(action,args):
    global net
    splits=[];prepared=False
    try:
        mode=action
        if mode=='resume':
            require(net.step<net.goal,'A meta foi concluída. Use Continuar.')
            c=net.c;kind=weights_for(c,datasetinfo(c['dataset']))
            candidate=net
        else:
            extras=interval(args['steps'],1,500000,True)
            key=args['dataset'];source=datasetinfo(key)
            if mode=='new':
                vocab=interval(args['vocab'],264,2048,True);tok=Tokenizer()
                c=configure(args,tok)
                weights_for(c,source)
                require(parameters(c,vocab)<=LIMIT,'Este perfil é somente uma estimativa no modo celular.')
                if vocab>264:
                    log('Aprendendo BPE apenas na partição de treino…')
                    def lines():
                        with fileset(key)[0].open(encoding='utf8') as f:
                            total=0
                            for x in f:
                                if stop.is_set():raise ValueError('Preparação cancelada')
                                total+=len(x)
                                yield x.strip() if source['kind']=='text' else ' '.join(json.loads(x))
                                if total>=120000:break
                    tok=Tokenizer.learn(lines(),vocab)
                candidate=Net(args,tok);c=candidate.c
            else:
                old=net.c.copy()
                for k in ['rolls','lr','mode','dataset','T','batch','ce','views','pred','reg','slices','K','schedule','wd','clip']:
                    if k in args:old[k]=args[k]
                c=configure(old,net.tok);candidate=net
                require(c['K']==net.c['K'],'Na continuação, mantenha os loops de treino originais.')
            kind=weights_for(c,source)
        for p in fileset(c['dataset'])[:2]:splits.append(Split(p,candidate.tok,kind))
        train,dev=splits
        if mode=='resume':require(net.fingerprint==train.hash,'Dataset alterado. Use uma nova sessão.')
        if stop.is_set():raise ValueError('Preparação cancelada')
        with lock:
            if mode!='resume':
                if candidate is not net:net.close();net=candidate
                net.c=c;net.kind=kind;net.fingerprint=train.hash;net.origin=net.step;net.goal=net.step+extras
                net.history=[]
                info.update(name=unique(),saved=0,sample='')
                store()
            prepared=True;info.update(phase='training',msg='')
        log('Treino local • '+c['mode']+' • '+str(net.core)+' parâmetros • meta '+str(net.goal))
        freq=min(250,max(10,(net.goal-net.origin)//10));last_save=time.monotonic();last_sample=net.step
        t=time.perf_counter();nt=0;changes=0
        if not net.history:
            initial=net.validate(dev);net.history.append(dict(step=net.step,**initial))
        while net.step<net.goal and not stop.is_set():
            start=time.monotonic()
            if c['thermal']:
                tmp=temperature()
                if tmp is None:raise ValueError('Sensor de CPU inacessível. Use limite térmico 0.')
                if tmp>=c['thermal']:
                    log('Pausa térmica • %.1f °C'%tmp);stop.set();break
            r=net.run(train);nt+=r['nt'];changes+=1
            if c['duty']<100:stop.wait((time.monotonic()-start)*(100/c['duty']-1))
            now=time.perf_counter();dt=now-t
            checkpoint=(r['step']%freq==0 or net.step==net.goal)
            if checkpoint or dt>.55 or changes>=10 or net.step==net.origin+1:
                r.update(tps=nt/max(dt,1e-6) if nt else None,sps=changes/max(dt,1e-6))
                if checkpoint:
                    r.update(net.validate(dev));r['accuracy_val']=r.pop('accuracy')
                    log('Passo %d • perda %.4f • validação %.4f'%(net.step,r['loss'],r['v_loss']))
                net.history.append(r)
                if len(net.history)>500:del net.history[0]
                if checkpoint and c['ce'] and (net.step-last_sample>=100 or net.step==net.goal):
                    is_chat=c['mode'] in ('dialog','instruction')
                    prompt='Como funciona a chuva?' if is_chat else 'O '
                    sample=prompt+('  →  ' if is_chat else '')+''.join(x['piece'] for x in net.generate(prompt,c['K'],limit=72,seed=21,instruction=is_chat))
                    info.update(sample=sample);last_sample=net.step
                t=time.perf_counter();nt=changes=0
            if save_now.is_set() or time.monotonic()-last_save>40 or net.step%250==0:
                store();last_save=time.monotonic();t=time.perf_counter();nt=changes=0
        if net.step!=info['saved']:store()
        done=net.step==net.goal
        log(('Meta concluída' if done else 'Pausa confirmada')+' • salvo no passo '+str(net.step))
        info.update(phase='finished' if done else 'paused')
    except Exception as e:
        traceback.print_exc()
        with lock:
            if prepared and pathof(info['name']).exists():
                try:loadmodel(info['name'])
                except Exception as restore:log('Falha ao recuperar: '+str(restore))
            info.update(phase='error',msg=str(e));log('Falha • '+str(e))
    finally:
        for s in splits:s.close()

def busy():return info['phase'] in ('preparing','training','pausing','generating','measuring')
def action(op,a):
    with lock:
        if op=='pause' and busy():
            stop.set()
            if info['phase'] in ('training','preparing'):info.update(phase='pausing')
            return {}
        if op=='save' and info['phase']=='training':save_now.set();return {}
        require(not busy(),'Aguarde ou pause o processo atual.')
        if op in ('new','resume','more'):
            stop.clear();save_now.clear();info.update(phase='preparing',msg='')
            threading.Thread(target=fit,args=(op,a),daemon=False).start();return {}
        if op=='load':loadmodel(a['name']);return {}
        if op=='delete':
            p=pathof(a['name']);require(p.parent==DATA and a['name']!=info['name'],'Não é possível excluir o modelo ativo ou inicial.')
            p.unlink();p.with_suffix('.prev').unlink(missing_ok=True);return {}
        if op=='tokens':
            text=a['text'];require(type(text)==str and len(text)<=4096,'Use até 4096 caracteres.')
            ids=net.tok.encode(text)
            return dict(ids=ids,pieces=[net.tok.words[i].decode(errors='replace') for i in ids],match=net.tok.decode(ids)==text)
        if op=='latent':
            lines=a['lines'];require(type(lines)==list and 2<=len(lines)<=10 and all(type(x)==str and 0<len(x)<=512 for x in lines),'Use de 2 a 10 frases de até 512 caracteres.')
            k=a['loops'];X=[net.vector(x,k) for x in lines]
            def dot(x,y):return sum(i*j for i,j in zip(x,y))
            def dist(x,y):return math.sqrt(sum((i-j)**2 for i,j in zip(x,y)))
            sim=[[dot(x,y)/max(1e-12,math.sqrt(dot(x,x)*dot(y,y))) for y in X] for x in X]
            mu=[sum(p)/len(p) for p in zip(*X)]
            A=[[v-u for v,u in zip(x,mu)] for x in X];G=[[dot(x,y) for y in A] for x in A]
            rng=random.Random(4);points=[]
            for axis in range(2):
                v=[rng.random()-.5 for _ in X]
                for _ in range(50):
                    v=[dot(row,v) for row in G];norm=math.sqrt(dot(v,v));v=[a/max(norm,1e-12) for a in v]
                lam=max(0,dot(v,[dot(row,v) for row in G]));points.append([a*math.sqrt(lam) for a in v])
                G=[[g-lam*v[i]*v[j] for j,g in enumerate(row)] for i,row in enumerate(G)]
            layers=[net.probe(x,k) for x in lines]
            spectra=[spectrum(group) for group in zip(*layers)]
            return dict(spectra=spectra,hyp=geometry(X),sim=sim,distance=dist(X[0],X[1]),points=list(zip(*points)),var=sum(dot(x,x) for x in A)/len(X)/len(mu))
        if op=='test':
            require(net.step,'Treine antes de avaliar')
            require(fileset(net.c['dataset'])[2].is_file(),'A avaliação exige o corpus original deste modelo. Escolha o modelo V3 para avaliar com Conversas PT-BR.')
            sp=Split(fileset(net.c['dataset'])[2],net.tok,net.kind)
            try:
                r=net.validate(sp,16);log('Teste reservado • perda %.4f'%r['v_loss']);return r
            finally:sp.close()
        raise ValueError('Operação desconhecida')

class HTTP(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.0'
    def log_message(self,*args):pass
    def check(self):
        addr='127.0.0.1:'+str(self.server.server_port)
        require(self.headers.get('Host') in (addr,addr.replace('127.0.0.1','localhost')),'Abra o endereço local indicado no Termux.')
        if self.headers.get('Origin'):require(self.headers['Origin']=='http://'+self.headers['Host'],'Origem recusada.')
    def start(self,kind,n=None,code=200,attachment=None):
        self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
        if n is not None:self.send_header('Content-Length',str(n))
        if attachment:self.send_header('Content-Disposition','attachment; filename="'+attachment+'"')
        self.end_headers()
    def reply(self,obj,code=200):
        b=dump(obj);self.start('application/json; charset=utf-8',len(b),code);self.wfile.write(b)
    def do_GET(self):
        try:
            self.check();url=urlsplit(self.path);q={k:v[0] for k,v in parse_qs(url.query).items()};p=url.path
            if p=='/api/cloud':return self.reply(bridge.status())
            if p=='/api/hj4':
                model=q['name'];require(re.fullmatch('[A-Za-z0-9_-]{1,60}',model),'Nome inválido')
                source=bridge.HOME/(model+'.hj4')
                with source.open('rb') as f:
                    self.start('application/octet-stream',os.fstat(f.fileno()).st_size,attachment=source.name);shutil.copyfileobj(f,self.wfile)
                return
            if p=='/api/state':return self.reply(snapshot())
            if p=='/api/catalog':return self.reply(dict(sets=catalog(),models=listmodels(),presets=PRESETS,limit=LIMIT))
            if p=='/api/preview':
                key=q['key'];rows=[]
                with fileset(key)[0].open(encoding='utf8') as f:
                    for _ in range(4):rows.append(f.readline()[:420].strip())
                return self.reply(rows)
            if p=='/api/download':
                fpath=pathof(q['name'])
                with fpath.open('rb') as f:
                    self.start('application/octet-stream',os.fstat(f.fileno()).st_size,attachment=fpath.name);shutil.copyfileobj(f,self.wfile)
                return
            if p=='/api/tokenizer':
                b=dump(dict(format='JL-BPE-v1',special=SPECIAL,merges=net.tok.merges));self.start('application/json',len(b),attachment='tokenizer.json');self.wfile.write(b);return
            page={'/':('simple.html','text/html'),'/simple.css':('simple.css','text/css'),'/simple.js':('simple.js','application/javascript'),'/avancado':('index.html','text/html'),'/app.js':('app.js','application/javascript'),'/ui.css':('ui.css','text/css'),'/mark.svg':('mark.svg','image/svg+xml')}.get(p)
            if not page:return self.reply({'error':'Rota inexistente'},404)
            b=(BASE/'web'/page[0]).read_bytes().replace(b'__AUTH__',AUTH.encode())
            self.start(page[1]+'; charset=utf-8',len(b));self.wfile.write(b)
        except (ConnectionResetError,BrokenPipeError):return
        except Exception as e:self.reply(dict(error=str(e)),400)
    def do_POST(self):
        try:
            self.check();require(secrets.compare_digest(self.headers.get('X-Lab',''),AUTH),'Atualize o painel e tente de novo.')
            url=urlsplit(self.path);op=url.path.removeprefix('/api/');size=int(self.headers.get('Content-Length','0'))
            require(0<size<=({'hj4':201<<20,'v4chat':262144,'dataset':16<<20,'import':(830 if LIMIT>10500000 else 165)<<20}.get(op,65536)),'Arquivo vazio ou maior que o permitido.')
            if op=='hj4':
                target=bridge.HOME/(unique()+'.hj4');tmp=target.with_suffix('.upload')
                try:
                    with tmp.open('wb') as f:
                        while size:
                            block=self.rfile.read(min(1<<20,size));require(block,'Incompleto');size-=len(block);f.write(block)
                    bridge.Reader(tmp).close();os.replace(tmp,target)
                finally:tmp.unlink(missing_ok=True)
                return self.reply(dict(name=target.stem))
            if op=='import':
                with lock:
                    require(not busy(),'Pause o treino antes de importar.')
                    name=unique();p=pathof(name);tmp=p.with_suffix('.import')
                    try:
                        with tmp.open('wb') as f:
                            while size:
                                b=self.rfile.read(min(size,65536));require(b,'Download incompleto');f.write(b);size-=len(b)
                        obj=Net.load(tmp);obj.close();os.replace(tmp,p);loadmodel(name)
                    finally:tmp.unlink(missing_ok=True)
                return self.reply({})
            raw=self.rfile.read(size);require(len(raw)==size,'Envio incompleto.')
            if op=='dataset':
                q=parse_qs(url.query)
                with lock:
                    require(not busy(),'Pause o treino antes de importar.')
                    return self.reply(import_data(raw,q['name'][0],q['kind'][0]))
            a=json.loads(raw);require(type(a)==dict,'Pedido inválido')
            if op=='cloud-url':return self.reply(bridge.session_url())
            if op=='cloud':return self.reply(bridge.action(a))
            if op=='v4chat':return self.reply(bridge.chat(a))
            if op=='generate':
                with lock:
                    require(not busy(),'Pause o treino para gerar.')
                    info.update(phase='generating');stop.clear()
                try:
                    self.start('application/x-ndjson')
                    try:
                        bits=a.pop('bits',32)
                        require(bits in (4,8,32),'Formato inválido')
                        runner=net
                        if bits!=32:
                            require(net.step==info['saved'],'Salve o modelo antes de quantizar')
                            runner=Net.load(pathof(info['name']))
                            size=runner.compact(bits)
                            log('INT%d • %d bytes de pesos e escalas • cópia temporária'%(bits,size))
                        for part in runner.generate(**a,cancel=stop.is_set):
                            self.wfile.write(dump(part)+b'\n');self.wfile.flush()
                    except (BrokenPipeError,ConnectionResetError):pass
                    except Exception as e:self.wfile.write(dump(dict(error=str(e)))+b'\n')
                finally:
                    if 'runner' in locals() and runner is not net:runner.close()
                    info.update(phase='idle')
                return
            return self.reply(action(op,a))
        except (BrokenPipeError,ConnectionResetError):return
        except Exception as e:self.reply(dict(error=str(e)),400)

def serve(port=8768):
    prepare_chat();begin();srv=ThreadingHTTPServer(('127.0.0.1',port),HTTP)
    log('Abra no navegador: http://127.0.0.1:%d'%srv.server_port)
    try:srv.serve_forever(.25)
    except KeyboardInterrupt:stop.set();log('Encerrando. Aguarde o último salvamento.')
    finally:srv.server_close()
if __name__=='__main__':serve(int(os.environ.get('PORT','8768')))
