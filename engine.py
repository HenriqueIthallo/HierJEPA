from account import account
import ctypes as c, hashlib, importlib.util, json, math, os, random, re, secrets, shutil, struct, subprocess, sys, threading, time, zipfile
from pathlib import Path
from mobile import tok,lib,Reader,base

data=Path(os.getenv('HJ5_DATA',Path.home()/'.hierjepa5/data'))
jobs=data/'runs'; models=data/'models'; sets=data/'datasets'
for p in (jobs,models,sets):p.mkdir(exist_ok=True,parents=True)
pilot=base/'piloto/modelo.hj5'
lib.reset5.argtypes=[c.c_void_p];lib.reset5.restype=None
lib.learn5.argtypes=[c.c_void_p,c.c_int,c.c_int,c.c_float];lib.learn5.restype=c.c_float
lib.save5.argtypes=[c.c_void_p,c.c_char_p]
def check(flag,msg):
    if not flag:raise ValueError(msg)
def atomic(p,x):
    q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False));q.replace(p)
def name(s):
    check(isinstance(s,str) and re.fullmatch('[a-zA-Z0-9_-]{1,64}',s),'Use letras sem acento, números, hífen ou sublinhado')
    return s
def model(s):
    f=pilot if s=='piloto' else models/(name(s)+'.hj5')
    check(f.is_file(),'Modelo ausente');return f
def header(p):
    with p.open('rb') as f:raw=f.read(24)
    check(len(raw)==24,'Arquivo incompleto')
    magic,d,n,mem,pred,loops=struct.unpack('<4s5I',raw)
    if magic==b'HJ41':
        params=1037*d+13*d*d
        check(16<=d<=1856 and p.stat().st_size==8+4*params,'Arquivo HJ41 inválido')
        return dict(old=True,params=params+d*d,adapter=False,loops=1,mem=False,pred=False)
    check(magic==b'HJ51' and 16<=d<=1024 and d%16==0 and 1<=n<=12 and mem<=1 and pred<=1 and 1<=loops<=4,'Use um arquivo HJ51 da V5')
    params=1024*d+(11*n+3)*d*d
    size=24+params*3//4
    check(p.stat().st_size in (size,size+4+4096*d),'Tamanho inconsistente')
    return dict(params=params,size=size,adapter=p.stat().st_size>size,loops=loops,mem=bool(mem),pred=bool(pred))
def records(raw):
    lines=raw.decode('utf-8-sig').splitlines()
    seen=set();out=[]
    for i,line in enumerate(lines,1):
        if not line.strip():continue
        try:
            obj=json.loads(line) if line.lstrip().startswith('{') else {'text':line}
            if 'messages' in obj:
                m=obj['messages']
                assert len(m)>=2 and len(m)%2==0
                for j,v in enumerate(m):
                    assert v['role']==('user','assistant')[j%2] and isinstance(v['content'],str) and v['content'].strip()
                key=m[0]['content']
            else:
                key=obj['text'];assert isinstance(key,str) and key.strip()
        except Exception:raise ValueError(f'Confira a linha {i} do dataset')
        k=' '.join(key.casefold().split())
        if k not in seen:out.append(obj);seen.add(k)
    check(len(out)>=3,'Inclua pelo menos 3 textos ou perguntas diferentes')
    return out
def install_set(s,raw):
    p=sets/name(s);check(not p.exists(),'Nome já utilizado')
    rows=records(raw);random.Random(51).shuffle(rows)
    n=max(1,len(rows)//10)
    p.mkdir()
    for part,group in [('train',rows[n:]),('dev',rows[:n])]:
        (p/(part+'.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in group))
    atomic(p/'meta.json',dict(total=len(rows),dev=n))
if not (sets/'exemplo').exists():
    examples=[{'messages':[{'role':'user','content':f'{q} {i}'},{'role':'assistant','content':str(i)}]} for q in ('Repita','Copie','Diga','Escreva','Mostre','Responda apenas com') for i in range(10)]
    install_set('exemplo','\n'.join(map(json.dumps,examples)).encode())
def rows(p):
    with p.open() as f:
        for line in f:
            row=json.loads(line)
            if 'text' in row:yield [257],tok.encode(row['text'])+[258]
            else:
                buf=[257]
                for j,m in enumerate(row['messages']):
                    buf.append(261+j%2);t=tok.encode(m['content'].strip())
                    if j%2:
                        yield buf.copy(),t+[258];buf+=t+[258]
                    else:buf+=t
lock=threading.RLock()
busy=False
current={}
def clean_error(text):
    if 'timed out' in text:return 'A sessão demorou para responder. Confira a conexão e a conta.'
    if 'Command ' in text or '/root/' in text:return 'Falha na comunicação com o Colab.'
    if 'outra tarefa' in text:return 'GPU marcada como ocupada. Confira a sessão antes de retomar.'
    return text[:240]

def readjob(folder):
    job=json.loads((folder/'run.json').read_text())
    job['error']=clean_error(job.get('error') or '')
    for ev in job.get('events',[]):
        if ev['kind']=='erro':ev['text']=clean_error(ev['text'])
    return job
def history():
    return sorted(jobs.glob('*/run.json'),reverse=True)
if history():
    current=readjob(max(history(),key=lambda f:f.stat().st_mtime_ns).parent)
    if not current.get('finished') and not current.get('error') and current.get('phase')!='Pausado':
        current['phase']='Confira a sessão antes de retomar'
def update(**kw):
    with lock:
        now=time.time()
        event=kw.pop('_event',None)
        if kw.get('error'):event=('erro',kw['error'])
        if kw.get('phase') and kw['phase']!=current.get('phase'):
            kw['since']=now
            if not event:event=('stage',kw['phase'])
        if event:
            kw['events']=current.get('events',[])[-239:]+[dict(at=now,kind=event[0],text=event[1])]
        current.update(kw)
        atomic(jobs/current['id']/'run.json',current)

def point(**kw):
    with lock:
        now=time.time()
        kw['at']=now
        a=current['points'][-239:]+[kw]
        text=f"Passo {kw['step']:,} · {kw.get('category','ajuste')} · CE {kw['ce']:.4f} · {kw['speed']:,.0f} tok/s"
        text=text.replace(',','_').replace('.',',').replace('_','.')
        update(points=a,signal=now,phase='Treinando',prep=None,_event=('train',text),**kw)

def colab_url():
    with lock:
        check(current.get('reserved') and current['cfg']['mode']=='cloud','Sessão indisponível')
        session=current['session']
    p=subprocess.run(['colab','url','-s',session],capture_output=True,text=True,timeout=20,stdin=subprocess.DEVNULL)
    for line in p.stdout.splitlines():
        if not p.returncode and line.startswith('https://colab.research.google.com/notebooks/empty.ipynb?dbu='):
            return {'url':line.strip()}
    raise ValueError('Confira a sessão no Termux.')

def receive(s):
    now=time.time()
    if s=='HJ_PULSE':
        update(signal=now)
    elif s.startswith('HJ_STAGE '):
        data=json.loads(s[9:])
        phase=data['phase']
        prep=None
        label=phase
        if data.get('done') is not None:
            prep={k:data.get(k) for k in ('done','total','kind','split_tokens')}
            label+=(' · '+str(data.get('kind') or 'dados')+' · '+format(data['done'],',').replace(',','.')+' exemplos')
        meta={k:data[k] for k in ('parameters','hardware','precision') if k in data}
        update(phase=phase,prep=prep,signal=now,_event=('stage',label),**meta)
    elif s.startswith('GOAL '):
        goal=int(s[5:])
        check(goal>0,'Meta inválida')
        update(cfg=dict(current['cfg'],steps=goal),signal=now,goalKnown=True,_event=('stage','Meta de '+format(goal,',').replace(',','.')+' passos'))
    elif s.startswith('METRIC '):point(**json.loads(s[7:]))
    elif s.startswith('CATEGORIES '):
        cats=json.loads(s[11:])
        update(categories=cats,signal=now,_event=('save',' · '.join(f'{k} {v:.4f}'.replace('.',',') for k,v in cats.items())))
    elif s.startswith('SAVED '):
        step=int(s[6:])
        update(saved=step,signal=now,_event=('save','Checkpoint salvo no passo '+str(step)))
    elif s.startswith('VAL '):
        val=float(s[4:])
        ps=current['points']
        update(val=val,valStep=current['saved'],signal=now,points=ps[:-1]+[dict(ps[-1],val=val)] if ps else [],
            _event=('save',f'Validação {val:.4f}'.replace('.',',')))
    elif 'HJ_GPU_MISMATCH' in s:return 'A GPU do Colab difere da selecionada. Confira o ambiente de execução.'
    elif 'HJ_DRIVE_LOST' in s:return 'O Drive foi desconectado. Toque em Retomar para reconectar automaticamente.'
    elif 'HJ_CK_MISSING' in s:return 'Checkpoint ausente no Drive. Confira a conta e a pasta da execução.'
    elif 'HJ_CK_STALE' in s:return 'Checkpoint anterior ao último passo salvo. Retomada cancelada.'
    elif 'HJ_FP16' in s:return 'Gradientes instáveis em FP16. Treino interrompido sem avançar o passo.'
    elif 'CUDA out of memory' in s:
        return 'Memória de GPU insuficiente. Reduza o contexto.'
    elif 'Coloque HierJEPA-PT550.zip' in s:
        return 'HierJEPA-PT550.zip ausente na raiz de Meu Drive.'
    elif 'No space left on device' in s:
        return 'Falta espaço no disco do Colab ou no Drive.'
    elif 'Pacote inconsistente' in s or 'BadZipFile' in s:
        return 'O ZIP falhou na verificação. Confira o arquivo no Drive.'
    elif 'BlockingIOError' in s:
        return 'Confira se já existe um processo de treino ativo no Colab.'
    elif 'Cache corrompido' in s:
        return 'Falha de integridade no cache de tokens.'

def state():
    with lock:
        return dict(monitor=4,ram=ram(),current=current.copy(),busy=busy,cloud=bool(shutil.which('colab')),torch=importlib.util.find_spec('torch') is not None,
          models=[dict(name='piloto' if p==pilot else p.stem,bytes=p.stat().st_size,**header(p)) for p in [pilot,*sorted(models.glob('*.hj5'),reverse=True)]],
          datasets=[dict(name=p.parent.name,**json.loads(p.read_text())) for p in sorted(sets.glob('*/meta.json'))],
          runs=[p.parent.name for p in history()[:100]])
def local(folder,cfg):
    source=model(cfg['model']);dest=folder/'modelo.hj5'
    check(not header(source).get('old'),'V4 aceita apenas inferência')
    r=Reader(dest if dest.exists() else source)
    check(not r.old,'Formato incompatível')
    try:
        ds=sets/cfg['dataset']
        train=list(rows(ds/'train.jsonl'));dev=list(rows(ds/'dev.jsonl'))[:4]
        t0=time.monotonic();tokens=0
        def sample(pair,lr):
            nonlocal tokens
            a,b=pair
            b=b[:min(128,cfg['ctx']-1)]
            a=a[-(cfg['ctx']-len(b)):]
            lib.reset5(r.ptr)
            for i in a[:-1]:r.step(i,False)
            loss=0
            for x,y in zip(a[-1:]+b,b):
                v=lib.learn5(r.ptr,x,y,lr)
                check(v>=0 and math.isfinite(v),'Erro numérico no ajuste');loss+=v
            tokens+=len(a)+len(b)-1
            return loss/len(b)
        start=current.get('saved',0)
        for i in range(start+1,cfg['steps']+1):
            ce=sample(train[random.Random(i).randrange(len(train))],cfg['lr'])
            pause=(folder/'pause').exists()
            save=pause or i%cfg['save']==0 or i==cfg['steps']
            if save:
                val=sum(sample(row,0) for row in dev)/len(dev)
                tmp=folder/'out.tmp'
                with source.open('rb') as f,tmp.open('wb') as w:w.write(f.read(header(source)['size']))
                check(not lib.save5(r.ptr,bytes(tmp)),'Erro ao salvar')
                tmp.replace(dest)
                update(saved=i,val=val,valStep=i,_event=('save',f'Passo {i} · salvo · validação {val:.4f}'.replace('.',',')))
            if save or i==1 or i%5==0:
                point(step=i,ce=ce,speed=tokens/max(.001,time.monotonic()-t0),tokens=tokens,ctx=cfg['ctx'],eta=(cfg['steps']-i)*(time.monotonic()-t0)/(i-start),**({'val':val} if save else {}))
            if pause:break
    finally:r.close()
def cli(*args,interactive=False):
    p=subprocess.run(['colab',*args],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=900)
    if args[0]=='new' and p.returncode:
        detail=(p.stdout or '')+(p.stderr or '')
        if 'Allocation refused' in detail:raise ValueError('O Colab recusou a reserva. Pode haver outra sessão ativa ou limite de capacidade.')
        if 'timed out' in detail:raise ValueError('Reserva sem confirmação. Confira as sessões antes de tentar novamente.')
        if 'Backend rejected accelerator' in detail:raise ValueError('O Colab recusou a GPU solicitada. Confira a cota da conta.')
    check(not p.returncode,'Falha no Colab em '+args[0]+'. Confira a conta e a sessão no terminal.')
    return p.stdout or ''
# Run in the CLI subprocess only. Its setup call has no timeout in 0.8.1.
COLAB_EXEC = r"""
import signal, sys
from pathlib import Path
from colab_cli.commands import execution
from colab_cli.cli import main

class GuardedRuntime(execution.ColabRuntime):
    first_call = True
    def execute_code(self, code, *args, **kwargs):
        setup = (self.first_call and code.startswith('import os, warnings; ')
                 and "os.chdir('/content')" in code and 'output_hook' not in kwargs
                 and not args)
        self.first_call = False
        if not setup:
            if Path('pause').exists():
                raise SystemExit(77)
            try:
                return super().execute_code(code, *args, **kwargs)
            except (RuntimeError, TimeoutError, ConnectionError) as exc:
                if isinstance(exc, RuntimeError) and 'Connection was lost' not in str(exc):
                    raise
                raise SystemExit(76) from None

        def expired(*unused):
            raise TimeoutError('Colab setup')
        previous = signal.signal(signal.SIGALRM, expired)
        try:
            signal.alarm(60)
            kwargs['timeout'] = 45
            return super().execute_code(code, **kwargs)
        except (TimeoutError, ConnectionError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and 'Connection was lost' not in str(exc):
                raise
            signal.alarm(0)
            self.stop()
            print('HJ_SETUP_RETRY',flush=True)
            raise SystemExit(75) from None
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)

execution.ColabRuntime = GuardedRuntime
sys.argv[0] = 'colab'
main()
"""

def execute_remote(session,script,folder):
    for attempt in range(3):
        if attempt:
            update(phase=f'Conexão inicial interrompida. Reconectando à mesma GPU ({attempt+1}/3)')
            time.sleep(2**attempt)
        check(not (folder/'pause').exists(),'Pausa solicitada antes do envio do treino.')
        update(phase='Aguardando resposta do Colab',dispatched=time.time())
        cmd=[sys.executable,'-P','-u','-c',COLAB_EXEC,'exec','-s',session,'--timeout','180','-f',str(script.resolve())]
        if listen(cmd,folder,remote=True) != 75:return
    raise ValueError('O Colab não respondeu após 3 tentativas. O treino não foi enviado. Confira a sessão e a rede.')

def listen(cmd,folder,remote=False):
    failure=None;retry_setup=False
    with subprocess.Popen(cmd,cwd=folder if remote else None,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',env=dict(os.environ,PYTHONUNBUFFERED='1')) as proc:
        for line in proc.stdout:
            s=re.sub(r'\x1b\[[0-9;]*m','',line).strip()
            if not s:continue
            if remote and s=='HJ_SETUP_RETRY':retry_setup=True;continue
            print(s,flush=True)
            try:failure=receive(s) or failure
            except (ValueError,KeyError,TypeError):
                update(_event=('erro','Medição incompleta. Aguardando a próxima.'))
        status=proc.wait()
        if remote:
            if status==75 and retry_setup and not current.get('signal'):return 75
            if status==77:raise ValueError('Pausa solicitada antes do envio do treino.')
            if status in (75,76):
                raise ValueError('Sinal perdido após o envio. O treino pode continuar no Colab. Confira a sessão antes de retomar.')
        check(status==0,failure or 'Falha durante '+current.get('phase','execução')+'. Confira a saída no Termux.')
def link_active(gpu,automatic=False,owned=False):
    update(phase='Buscando '+gpu+' ativa na conta do Colab')
    alias=current.get('alias') or 'hj'+secrets.token_hex(5)
    args=['--owned',current['session']] if owned else [alias,gpu,current.get('fingerprint',''),current['id']]
    proc=subprocess.run([sys.executable,str(base/'active_gpu.py'),*args],
                        stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=90)
    if automatic and proc.returncode in (2,5) and 'HJ_PREVIOUS_GONE' in proc.stdout.splitlines():
        return None
    errors={2:'Nenhuma '+gpu+' ativa nesta conta. Confira a conta no painel.',
            3:'Mais de uma '+gpu+' ativa. Não foi possível escolher com segurança.',
            4:'A sessão não está acessível pela CLI.',
            5:'A sessão mudou. Verifique a máquina antes de continuar.',
            6:'GPU marcada como ocupada. Confira a sessão antes de retomar.'}
    check(proc.returncode==0,errors.get(proc.returncode,'Falha ao consultar sessões. Confira a conta no painel.'))
    result=json.loads(next(line[11:] for line in proc.stdout.splitlines() if line.startswith('HJ_SESSION ')))
    if owned:return result['session']
    update(session=result['session'],alias=alias,fingerprint=result['fingerprint'],reserved=True,linked=True)
    return result['session']

def choose_session(folder,cfg,auto_t4=False):
    session=current['session']
    automatic=bool(auto_t4 and cfg['gpu']=='T4' and cfg['drive'] and current.get('saved'))
    if current.get('use_active'):
        session=link_active(cfg['gpu'],automatic)
    elif current.get('reserved'):
        if automatic:session=link_active('T4',True,owned=True)
    else:session=None
    check(not (folder/'pause').exists(),'Pausa antes do treino.')
    if session:return session
    if current.get('saved'):check(cfg['drive'],'Sem checkpoint no Drive')
    session='hj'+secrets.token_hex(5)
    update(phase='Solicitando '+cfg['gpu']+' pela CLI',reserved=False,linked=False,
           session=session,alias=None,fingerprint='',use_active=False,hardware=None,precision=None)
    cli('new','-s',session,'--gpu',cfg['gpu'])
    update(reserved=True,phase=cfg['gpu']+' reservada pela CLI')
    check(not (folder/'pause').exists(),'Pausa antes do treino. A GPU continua reservada.')
    return session

def full(folder,cfg,auto_t4=False):
    from task import args
    ds=sets/cfg['dataset']
    if cfg['mode']=='cpu':
        if not (folder/'cache/index.json').exists():
            if (folder/'cache').exists():shutil.rmtree(folder/'cache')
            listen([sys.executable,'prepare.py',str(ds),str(folder/'cache')],folder)
        update(phase='Carregando o treinador na CPU')
        listen([sys.executable,'-u','train.py',*args(cfg,folder)],folder)
        return
    check(shutil.which('colab'),'Abra hierjepa5 colab para retomar')
    session=choose_session(folder,cfg,auto_t4)
    remote='/content/'+folder.name
    if cfg['drive']:
        update(phase='Verificando acesso ao Drive')
        mount=account.mount(session,lambda msg:update(phase=msg),(folder/'pause').exists)
        update(phase='Drive já conectado à GPU' if mount=='existing' else 'Acesso ao Drive confirmado')
        if (folder/'pause').exists():raise ValueError('Pausa antes do envio do treino.')
    update(phase='Enviando código ao Colab' if cfg.get('pt550') else 'Enviando dados ao Colab')
    with zipfile.ZipFile(folder/'send.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in ['hj5.py','prepare.py','tokens.py','sequences.py','train.py','bpe.json','task.py']:z.write(base/f,f)
        if not cfg.get('pt550'):
            for f in ('train.jsonl','dev.jsonl'):z.write(ds/f,'dataset/'+f)
        z.writestr('config.json',json.dumps(dict(cfg,minstep=current.get('saved',0))))
    cli('upload','-s',session,str(folder/'send.zip'),remote+'.zip')
    if (folder/'pause').exists():raise ValueError('Pausa antes do treino. Confira a GPU reservada.')
    script=folder/'run.py'
    script.write_text(f"""from pathlib import Path
import zipfile,subprocess,sys,json
print('HJ_STAGE '+json.dumps(dict(phase='Colab respondeu. Extraindo código')),flush=True)
root=Path({remote!r})
(root/'pause').unlink(missing_ok=True)
with zipfile.ZipFile(str(root)+'.zip') as z:z.extractall(root)
with subprocess.Popen([sys.executable,'-u','task.py'],cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace') as worker:
    for msg in worker.stdout:print(msg,end='',flush=True)
    if worker.wait():raise RuntimeError('Treinador interrompido')
""")
    execute_remote(session,script,folder)
    pull(folder)
def pull(folder):
    update(phase='Recuperando resultado e modelo')
    remote='/content/'+folder.name
    for f in ['result.json','modelo.hj5']:
        tmp=folder/(f+'.download')
        cli('download','-s',current['session'],remote+'/'+f,str(tmp))
        tmp.replace(folder/f)
    info=json.loads((folder/'result.json').read_text())
    check(info['sha']==hashlib.sha256((folder/'modelo.hj5').read_bytes()).hexdigest(),'Download incompleto')
    if info.get('goal'):update(cfg=dict(current['cfg'],steps=info['goal']))
    update(saved=info['step'],step=info['step'])
def work(op,auto_t4=False):
    global busy
    folder=jobs/current['id'];cfg=current['cfg']
    try:
        if op=='detach':
            update(reserved=False,linked=False,phase='Desvinculada. Confira a GPU no Colab.');return
        if op=='stop':
            check(not current.get('linked'),'Encerre esta sessão pelo Colab')
            cli('stop','-s',current['session']);update(reserved=False,phase='GPU encerrada');return
        if op=='pull':pull(folder)
        elif cfg['mode']=='light':local(folder,cfg)
        else:full(folder,cfg,auto_t4)
        dest=folder/'modelo.hj5'
        header(dest);Reader(dest).close()
        tmp=models/(folder.name+'.tmp');shutil.copyfile(dest,tmp);tmp.replace(tmp.with_suffix('.hj5'))
        complete=current.get('saved',0)>=current['cfg']['steps']
        update(phase='Concluído' if complete else 'Pausado',finished=complete)
        if complete and current.get('linked'):
            update(reserved=False,linked=False,phase='Concluído. A GPU continua ativa no Colab.')
        elif complete and current.get('reserved'):
            cli('stop','-s',current['session']);update(reserved=False)
    except Exception as e:update(phase='Verifique a execução',error=clean_error(str(e)))
    finally:
        with lock:busy=False
def action(a):
    global current,busy
    op=a['op']
    with lock:
        if op=='pause':
            check(busy,'Nenhum treino ativo')
            f=jobs/current['id']/'pause';f.touch()
            if current.get('reserved'):cli('upload','-s',current['session'],str(f),'/content/'+current['id']+'/pause')
            update(phase='Pausa solicitada');return
        check(not busy,'Já existe uma operação ativa')
        if op in ('start','select'):check(not current.get('reserved'),'Encerre a sessão anterior')
        if op=='select':
            current=readjob(jobs/name(a['id']));return
        if op=='start':
            cfg={k:a[k] for k in ('mode','model','dataset','steps','save','ctx','loops','lr','size','memory','predict','reg','gpu','drive')}
            check(cfg['mode'] in ['light','cpu','cloud'] and cfg['size'] in ['mini','50M'] and cfg['gpu'] in ['T4','L4','A100'],'Perfil inválido')
            for k,lo,hi in [('steps',1,500000),('ctx',16,131072),('save',1,10000),('loops',1,4)]:
                check(type(cfg[k])==int and lo<=cfg[k]<=hi,'Confira '+k)
            check(0<float(cfg['lr'])<=2,'Taxa inválida')
            cfg['lr']=float(cfg['lr'])
            if cfg['mode']=='cloud':check(a.get('confirmed') is True,'Confirme o envio ao Colab')
            model(cfg['model'])
            cfg['pt550']=a.get('pt550') is True
            if cfg['pt550']:
                check(cfg['mode']=='cloud' and cfg['drive'] is True,'Selecione Colab com Drive')
                cfg.update(dataset='PT550',epochs=int(a['epochs']))
                check(1<=cfg['epochs']<=10,'Épocas inválidas')
            else:check((sets/name(cfg['dataset'])/'meta.json').is_file(),'Dataset ausente')
            check(cfg['mode']!='cloud' or shutil.which('colab'),'Abra hierjepa5 colab')
            check(cfg['mode']!='cpu' or importlib.util.find_spec('torch'),'Abra hierjepa5 cpu')
            key=time.strftime('v5-%Y%m%d-%H%M%S-')+secrets.token_hex(2)
            (jobs/key).mkdir()
            current=dict(id=key,cfg=cfg,phase='Preparando',session='hj'+secrets.token_hex(5),use_active=cfg['mode']=='cloud' and a.get('use_active') is True,points=[],step=0,saved=0)
        elif op in ('resume','attach'):
            check(current and not current.get('finished'),'Selecione uma execução incompleta')
            if 'resume_gpu' in a:
                cfg=current['cfg']
                check(op=='resume' and a.get('id')==current['id'] and a.get('confirmed') is True,'Confira a execução selecionada')
                check(cfg['mode']=='cloud' and cfg.get('drive') and current.get('saved',0)>0,'É preciso um checkpoint no Drive')
                check(not current.get('reserved'),'Encerre ou desvincule a sessão anterior primeiro')
                gpu=a['resume_gpu']
                check(gpu in ('T4','L4','A100') and type(a.get('use_active')) is bool,'Seleção de GPU inválida')
                check(shutil.which('colab'),'Abra hierjepa5 colab')
                update(cfg=dict(cfg,gpu=gpu),session='hj'+secrets.token_hex(5),alias=None,fingerprint='',
                       use_active=a['use_active'],reserved=False,linked=False,hardware=None,precision=None,
                       phase='Retomada pelo Drive em '+gpu)
            if op=='attach':
                check(a.get('confirmed') is True and current['cfg']['mode']=='cloud' and not current.get('reserved') and not current.get('saved') and not current.get('step'),'Vínculo indisponível')
                check(shutil.which('colab'),'Abra hierjepa5 colab')
                update(use_active=True)
            if current['cfg']['mode']=='cpu':check(importlib.util.find_spec('torch'),'Abra hierjepa5 cpu')
            (jobs/current['id']/'pause').unlink(missing_ok=True)
            if current['cfg']['mode']=='cloud':check(current.get('reserved') or current['cfg']['drive'],'Sem cache no Drive')
        elif op=='detach':check(current.get('linked') and current.get('reserved'),'Sem vínculo')
        elif op in ['stop','pull']:check(current.get('reserved'),'Sem sessão')
        else:raise ValueError('Operação desconhecida')
        update(error='',phase='Preparando',prep=None,started=time.time(),signal=None,dispatched=None,_event=('stage',{'pull':'Recuperando arquivos','resume':'Retomando','stop':'Encerrando sessão','detach':'Desvinculando','attach':'Vinculando GPU'}.get(op,'Preparando execução')))
        busy=True
        auto_t4=op=='resume' and a.get('auto_t4') is True and a.get('id')==current['id']
        threading.Thread(target=work,args=(op,auto_t4),daemon=True).start()

def ram():
    try:
        return int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0])/1024
    except Exception:return None
