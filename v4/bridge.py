"""Controle local do Google Colab CLI. Nunca recebe segredos via HTTP."""
import os,shutil,tempfile,hashlib,json,re,threading,time,subprocess,zipfile,sys,secrets
from pathlib import Path
from .mobile import reply,Reader
from .monitor import Monitor,stream,clean
ROOT=Path(__file__).resolve().parents[1]
HOME=Path(os.environ.get('JEPA_HOME',ROOT/'local'))/'cloud4'
HOME.mkdir(exist_ok=True,parents=True)
STATE=HOME/'job.json'
lock=threading.RLock()
pause=threading.Event()
running=False
profiles=['teste','piloto','10M','30M','50M']
def read():
    state=json.loads(STATE.read_text()) if STATE.exists() else {'phase':'Pronto','session':'','run':''}
    if state.get('session'):state['phase']='Verifique a sessão antes de retomar'
    return state
job=read()
monitor=Monitor(HOME)
def session_url():
    with lock:name=job.get('session')
    if not name or not re.fullmatch(r'hj[0-9a-f]{10}',name):raise ValueError('Nenhuma sessão selecionada.')
    # colab url only reads the CLI session registry. Never persist or log the URL.
    if not shutil.which('colab'):raise ValueError('Abra hierjepa4 colab para acessar a sessão.')
    proc=subprocess.run(['colab','url','-s',name],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=20)
    for line in proc.stdout.splitlines():
        if proc.returncode==0 and line.startswith('https://colab.research.google.com/notebooks/empty.ipynb?dbu='):
            return {'url':line.strip()}
    raise ValueError('Sessão ainda indisponível no registro do Colab. Tente novamente em instantes.')

def update(**kw):
    with lock:
        if 'run' in kw:monitor.reset()
        if kw.get('phase','').startswith('Executando bloco'):
            monitor.begin_block()
        if kw.get('phase'):monitor.log('painel',kw['phase'])
        if kw.get('error'):monitor.log('erro',kw['error'])
        job.update(kw);tmp=STATE.with_suffix('.part')
        tmp.write_text(json.dumps(job));os.replace(tmp,STATE)
def status():
    with lock:
        return dict(job,working=running,monitor=monitor.snapshot(),pausing=pause.is_set() and running,cli=bool(shutil.which('colab')),models=sorted([p.stem for p in HOME.glob('*.hj4')],reverse=True))
def run(*args,interactive=False,timeout=900):
    if not shutil.which('colab'):raise ValueError('Abra pelo comando hierjepa4 colab no Termux.')
    cmd=['colab',*args]
    monitor.log('cli','colab '+args[0])
    if interactive:
        code=subprocess.run(cmd,timeout=timeout).returncode
        tail=''
    else:
        code,tail=stream(cmd,monitor.receive if args[0]!='sessions' else lambda _:None,timeout)
    if code:
        if args[0]=='sessions':
            raise RuntimeError('Confira o terminal e use Reconectar ao Google com um código novo da mesma conta.')
        raise RuntimeError('Falha em colab '+args[0]+' (saída '+str(code)+'). Confira o registro de atividade ou o terminal.')
    return tail
def pack(path):
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for f in ['tokens.py','bpe.json','model.py','data.py','train.py','events.py','performance.py','transfer.py']:
            z.write(ROOT/'v4'/f,'v4/'+f)
        z.write(ROOT/'corpus'/'Conversas-PTBR-12k.jsonl.gz','corpus/Conversas-PTBR-12k.jsonl.gz')
def download(name):
    remote=job['remote']
    dest=HOME/(job['run']+'.hj4')
    tmp=dest.with_suffix('.part')
    run('download','-s',name,remote,str(tmp))
    if hashlib.sha256(tmp.read_bytes()).hexdigest()!=job['sha']:raise ValueError('Arquivo incompleto.')
    Reader(tmp).close();os.replace(tmp,dest)
def link_cli(op,name,gpu):
    # Proxy credentials stay inside the CLI subprocess and its private store.
    if not re.fullmatch(r'hj[a-f0-9]{10}',name):raise ValueError('Nome inválido.')
    proc=subprocess.run([sys.executable,str(ROOT/'v4/link_cli.py'),op,name,gpu],
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=90)
    if proc.returncode==2:raise ValueError('Nenhuma '+gpu+' livre para vincular. Confira a GPU real, a conta e se o notebook está conectado.')
    if proc.returncode==3:raise ValueError('Há várias máquinas deste tipo. Nenhuma foi vinculada.')
    if proc.returncode:raise ValueError('Falha no vínculo experimental. Conecte a mesma conta e confira a versão da CLI.')
def stop(name):
    if job.get('linked'):raise ValueError('Desvincule o notebook antes de trocar de máquina.')
    run('stop','-s',name);update(session='',pending='',phase='Sessão encerrada')
def block_script(dest,rid,job,chunk):
    options=dict(profile=job['profile'],goal=job['goal'],large=job['large'],chunk=chunk,
                 min_step=max(job.get('confirmed',0),(job.get('result') or {}).get('step',0)),**job.get('tuning',{}))
    params=dict(gpu=job.get('gpu'),portable=bool(job.get('portable')),attempt=job.get('pending') or secrets.token_hex(8),drive=job['drive'],options=options)
    return (ROOT/'v4'/'runner.py').read_text()+f"\nexecute({dest!r},{params!r})\n"

def tuning(args):
    seconds=args.get('interval',300)
    precision=args.get('precision','auto')
    if seconds not in (120,300,600,900) or precision not in ('auto','fp32','fp16'):
        raise ValueError('Ajustes de desempenho inválidos.')
    return dict(interval=seconds,precision=precision,compare=args.get('compare') is True,fused=args.get('fused',True) is True)

def selected_gpu(args):
    gpu=args.get('gpu','T4')
    if gpu not in ('T4','L4','A100'):raise ValueError('GPU inválida.')
    return gpu

def prepare_switch(name):
    rid=job['run']
    step=(job.get('result') or {}).get('step',0)
    if not name or not job.get('drive') or not step or step!=job.get('confirmed',step) or not re.fullmatch('hj[0-9a-f]+',rid):
        raise ValueError('Pause e confirme o checkpoint no Drive antes de preparar a troca.')
    update(phase='Verificando checkpoint e copiando cache para o Drive')
    with tempfile.TemporaryDirectory() as td:
        script=Path(td)/'stage.py'
        script.write_text((ROOT/'v4'/'transfer.py').read_text()+f"\nstage('/content/{rid}','/content/drive/MyDrive/HierJEPA/{rid}',{step})\n")
        out=run('exec','-s',name,'--timeout','1800','-f',str(script),timeout=1850)
        if not re.search(r'CACHE5 '+str(step)+r'\b',out):raise RuntimeError('Cópia não confirmada. Preserve a máquina.')
    update(portable=step,phase='Cópia verificada • escolha a próxima GPU')


def pause_remote(name,rid,tag):
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/'pause'
        src.write_text(tag)
        for delay in (0,3,8):
            time.sleep(delay)
            if job.get('pending')!=tag or not running:return
            try:
                run('upload','-s',name,str(src),f'/content/{rid}/pause-{tag}',timeout=45)
                monitor.log('painel','Pedido entregue. Aguarde o checkpoint e a confirmação.')
                return
            except Exception:pass
        if job.get('pending')==tag:
            pause.clear()
            monitor.log('erro','Pausa sem confirmação. Confira a rede e tente novamente.')

def remember(row):
    if row.get('kind')=='salvo' and type(row.get('step')) is int:
        update(confirmed=row['step'])

def receive(line):
    monitor.receive(line)
    if line.startswith('HJ4 '):
        try:row=json.loads(line[4:])
        except ValueError:return
        if isinstance(row,dict):remember(row)

def snapshot_remote(name,root,tag):
    with tempfile.TemporaryDirectory() as td:
        f=Path(td)/'live.json'
        code,_=stream(['colab','download','-s',name,root+'/live-'+tag+'.json',str(f)],lambda _:None,45)
        if code or not f.is_file() or f.stat().st_size>2**20:raise IOError('Sem leitura da máquina.')
        data=json.loads(f.read_bytes())
        if data.get('attempt')!=tag:raise ValueError('Sessão diferente.')
        return data

def recover(name,root,tag):
    update(phase='Executando • recuperando sinal')
    failures=0
    while True:
        try:data=snapshot_remote(name,root,tag)
        except (OSError,ValueError,subprocess.TimeoutExpired):
            failures+=1
            if failures>=6:
                raise RuntimeError('Sem contato. Reconecte ao Google e use Acompanhar sessão. O treino pode estar ativo.')
            if failures==1:monitor.log('painel','Tentando recuperar o registro remoto sem iniciar outro treino.')
            time.sleep(min(30,3*2**failures))
            continue
        failures=0
        for row in data['events']:
            if row.get('attempt')==tag:monitor.receive('HJ4 '+json.dumps(row))
        saved=monitor.snapshot()['meta'].get('saved',0)
        if saved>job.get('confirmed',0):update(confirmed=saved)
        if data['state']=='finished':return data['sha'],data['result']
        if data['state']=='error':
            update(pending='')
            raise RuntimeError('O processo remoto terminou com erro. Confira o registro antes de continuar.')
        if time.time()-data['at']>180:
            raise RuntimeError('Sem atividade recente. Verifique a máquina e use Acompanhar sessão.')
        monitor.remote_signal(data['at'])
        time.sleep(8)

def finish(name,dest,sha,result):
    if not re.fullmatch('[a-f0-9]{64}',sha) or result.get('goal')!=job['goal'] or result.get('profile')!=job['profile']:
        raise RuntimeError('Resposta da máquina incompatível. Confira a sessão.')
    update(result=result,confirmed=result['step'],sha=sha,remote=dest+'/mobile.hj4',pending='',
           phase='Baixando pesos para o celular')
    download(name)
    if result['step']>=job['goal']:
        if job.get('linked'):update(phase='Concluído • encerre a GPU pelo Colab')
        else:stop(name);update(phase='Concluído • modelo no celular')
    else:update(phase='Pausado • máquina ainda ativa')

def task(op,args):
    global running
    try:
        update(operation=op)
        name=job['session']
        if op=='connect':
            update(phase='Confira o login no terminal')
            run('sessions',interactive=True,timeout=300)
            update(phase='Login confirmado • verifique a sessão' if name else 'Colab conectado')
            if name and job.get('pending'):
                dest='/content/'+job['run']
                update(operation='watch')
                return finish(name,dest,*recover(name,dest,job['pending']))
            return
        if op=='stop' and name:return stop(name)
        if op=='pull' and name:
            download(name);update(phase='Modelo baixado');return
        if op=='watch' and name and job.get('pending'):
            dest='/content/'+job['run']
            return finish(name,dest,*recover(name,dest,job['pending']))
        if job.get('pending'):raise ValueError('Use Acompanhar sessão antes de iniciar outra execução.')
        if op=='detach':
            if not name or not job.get('linked'):raise ValueError('Nenhum vínculo ativo.')
            link_cli('detach',name,job['gpu'])
            update(session='',linked=False,phase='Desvinculado • confira e encerre a GPU pelo Colab')
            return
        if op=='bind':
            gpu=selected_gpu(args)
            if name or not job.get('drive') or not job.get('portable') or not job.get('run') or args.get('confirm') is not True:
                raise ValueError('Vínculo exige confirmação, cache verificado no Drive e nenhuma sessão local ativa.')
            update(phase='Procurando '+gpu+' existente na conta da CLI')
            run('sessions',interactive=True,timeout=300)
            alias='hj'+secrets.token_hex(5)
            link_cli('bind',alias,gpu)
            update(session=alias,linked=True,gpu=gpu,sha='',remote='',phase='GPU vinculada à CLI • toque em Continuar')
            return
        if op=='stage':return prepare_switch(name)
        if op not in ('new','resume'):raise ValueError('Nenhuma sessão ativa.')
        options=tuning(args)
        gpu=selected_gpu(args)
        if op=='new':
            if name:raise ValueError('Encerre a máquina anterior.')
            profile=args['profile'];goal=args['steps']
            if profile not in profiles or type(goal)!=int or not 1<=goal<=500000:raise ValueError('Perfil ou duração inválidos.')
            update(run=time.strftime('hj%Y%m%d%H%M%S')+secrets.token_hex(2),result={},pending='',portable=0,confirmed=0,chunk=0,profile=profile,goal=goal,large=args.get('large') is True,drive=args.get('drive') is True,remote='',sha='')
        if not job.get('run'):raise ValueError('Comece um treino primeiro.')
        if name and gpu!=job.get('gpu','T4'):
            if not job.get('portable') or job['portable']!=job.get('result',{}).get('step'):
                raise ValueError('Prepare a troca de GPU primeiro.')
            if args.get('switch') is not True:raise ValueError('Confirme a troca de máquina.')
            update(phase='Liberando a máquina anterior após a cópia')
            stop(name)
            name=''
        if not name:
            if op=='resume' and not job['drive']:raise ValueError('Sem cópia no Drive. Inicie um novo teste.')
            name='hj'+secrets.token_hex(5)
            update(phase='Solicitando '+gpu,gpu=gpu,sha='',remote='')
            update(session=name,linked=False)
            try:run('new','-s',name,'--gpu',gpu)
            except Exception:
                try:listing=run('sessions',timeout=45)
                except Exception:listing=None
                if listing is not None and name not in listing:update(session='')
                raise RuntimeError('Reserva de '+gpu+' não confirmada. Confira as sessões do Colab antes de tentar novamente.')
        else:
            sessions=run('sessions')
            if name not in sessions:raise ValueError('Sessão ausente. Verifique no Colab antes de desvincular.')
        update(tuning=options)
        if job['drive']:
            update(phase='Autorize o Drive no terminal')
            run('drivemount','-s',name,interactive=True)
        if job['large'] and not job.get('portable'):
            update(phase='Preparando leitor de dados');run('install','-s',name,'datasets')
        rid=job['run'];dest='/content/'+rid
        with tempfile.TemporaryDirectory() as td:
            bundle=Path(td)/'code.zip'
            update(phase='Enviando código e dados públicos');pack(bundle)
            run('upload','-s',name,str(bundle),dest+'.zip')
            chunk=job['chunk']+1
            tag=secrets.token_hex(8)
            with lock:
                if pause.is_set():
                    update(phase='Pausado antes da execução • máquina ainda ativa')
                    return
                update(phase=f'Executando bloco {chunk}',pending=tag,chunk=chunk)
            script=Path(td)/'execute.py'
            script.write_text(block_script(dest,rid,job,chunk))
            monitor.log('cli','colab exec • treino contínuo')
            try:
                code,out=stream(['colab','exec','-s',name,'--timeout','120','-f',str(script)],receive,7*86400)
            except (subprocess.TimeoutExpired,OSError):code,out=1,''
            marker=re.search(r'EXPORT4 ([a-f0-9]{64})',out)
            report=re.search(r'STATUS4 (\{.*\})',out)
            if not code and marker and report:
                finish(name,dest,marker[1],json.loads(report[1]))
            else:
                monitor.log('painel','Fluxo interrompido. Conferindo o estado remoto.')
                finish(name,dest,*recover(name,dest,tag))
    except Exception as e:
        message='Tempo de espera excedido. Confira a máquina no Colab antes de tentar novamente.' if isinstance(e,subprocess.TimeoutExpired) else clean(e)[:240]
        update(phase='Falha na operação',error=message)
    finally:
        with lock:
            running=False;monitor.persist(True)
def action(a):
    global running
    op=a['op']
    with lock:
        if op=='pause':
            if not running or pause.is_set():return {}
            pause.set()
            monitor.log('painel','Pausa solicitada. Aguarde a confirmação.')
            if job.get('pending'):
                threading.Thread(target=pause_remote,args=(job['session'],job['run'],job['pending']),daemon=True).start()
            return {}
        if running:raise ValueError('Aguarde a operação em curso.')
        if op=='forget':
            if job.get('session') and job['session'] in run('sessions'):raise ValueError('A sessão continua ativa. Encerre primeiro.')
            update(session='',pending='',linked=False,phase='Sessão desvinculada',error='');return {}
        if op not in ('connect','stop','pull','new','resume','watch','stage','bind','detach'):raise ValueError('Operação inválida.')
        running=True;pause.clear();update(error='')
        threading.Thread(target=task,args=(op,a),daemon=True).start();return {}
def chat(a):
    name=a['model']
    if not re.fullmatch('[a-zA-Z0-9_-]{1,60}',name):raise ValueError('Modelo inválido')
    return reply(HOME/(name+'.hj4'),a['text'],a.get('history',[]))
sample=HOME/'Ensaio-300.hj4'
if not sample.exists():shutil.copyfile(ROOT/'v4/ensaio.hj4',sample)
