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
        raise RuntimeError('Falha em colab '+args[0]+' (saída '+str(code)+'). Confira o registro de atividade ou o terminal.')
    return tail
def pack(path):
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for f in ['tokens.py','bpe.json','model.py','data.py','train.py','events.py']:
            z.write(ROOT/'v4'/f,'v4/'+f)
        z.write(ROOT/'corpus'/'Conversas-PTBR-12k.jsonl.gz','corpus/Conversas-PTBR-12k.jsonl.gz')
def download(name):
    remote=job['remote']
    dest=HOME/(job['run']+'.hj4')
    tmp=dest.with_suffix('.part')
    run('download','-s',name,remote,str(tmp))
    if hashlib.sha256(tmp.read_bytes()).hexdigest()!=job['sha']:raise ValueError('Arquivo incompleto.')
    Reader(tmp).close();os.replace(tmp,dest)
def stop(name):
    run('stop','-s',name);update(session='',phase='Sessão encerrada')
def block_script(dest,rid,job,chunk):
    return f"""import sys,zipfile,hashlib,os,subprocess,json
from pathlib import Path
root=Path('{dest}')
with zipfile.ZipFile(str(root)+'.zip') as z:z.extractall(root)
target=Path('/content/drive/MyDrive/HierJEPA/{rid}') if {job['drive']} else root/'job'
if {job['drive']} and not Path('/content/drive/MyDrive').is_dir():raise RuntimeError('Drive ausente')
if {chunk}>1 and not list(target.glob('s*.ok')):raise RuntimeError('Checkpoint ausente')
params=[str(target),str(root/'dataset'),'{job['profile']}',{job['goal']},{job['large']},120,8192,23,0.08,{chunk}]
import queue,threading,time
def record(line):
    if not line.startswith('HJ4 '):return
    try:
        event=json.loads(line[4:])
        if event.get('kind') not in ('treino','motor','dados','salvo','validacao','etapa'):return
        path=root/'atividade.log'
        if path.exists() and path.stat().st_size>1024*1024:path.replace(root/'atividade.prev.log')
        with path.open('a',encoding='utf8') as f:
            print(time.strftime('%H:%M:%S UTC',time.gmtime()),event['msg'],file=f)
    except (ValueError,OSError,KeyError) as e:
        print('Aviso ao registrar atividade:',type(e).__name__,flush=True)

def run_training():
    # A Jupyter kernel can redirect sys.stdout without redirecting fd 1.
    # Always forward child lines to the notebook's actual output stream.
    code='import sys,json,torch; assert torch.cuda.is_available(), "GPU indisponível"; from train import train; train(*json.loads(sys.argv[1]))'
    messages=queue.Queue()
    with subprocess.Popen([sys.executable,'-u','-c',code,json.dumps(params)],cwd=root/'v4',
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace') as child:
        def collect():
            try:
                for line in child.stdout:messages.put(line)
            finally:messages.put(None)
        threading.Thread(target=collect,daemon=True).start()
        try:
            while True:
                try:line=messages.get(timeout=15)
                except queue.Empty:
                    if child.poll() is None:print('HJ4 '+json.dumps(dict(kind='sinal')),flush=True)
                    continue
                if line is None:break
                print(line,end='',flush=True)
                record(line)
            if child.wait():raise RuntimeError('O treinador foi interrompido. Verifique as linhas anteriores.')
        finally:
            if child.poll() is None:child.terminate()
run_training()
file=target/'mobile.hj4'
import shutil
if file.parent!=root:shutil.copyfile(file,root/'mobile.hj4')
print('EXPORT4 '+hashlib.sha256((root/'mobile.hj4').read_bytes()).hexdigest())
print('STATUS4 '+(target/'status.json').read_text())
"""

def task(op,args):
    global running
    try:
        update(operation=op)
        name=job['session']
        if op=='connect':
            update(phase='Confira o login no terminal')
            run('sessions',interactive=True,timeout=300)
            update(phase='Login confirmado • verifique a sessão' if name else 'Colab conectado')
            return
        if op=='stop' and name:return stop(name)
        if op=='pull' and name:
            download(name);update(phase='Modelo baixado');return
        if op not in ('new','resume'):raise ValueError('Nenhuma sessão ativa.')
        if op=='new':
            if name:raise ValueError('Encerre a máquina anterior.')
            profile=args['profile'];goal=args['steps']
            if profile not in profiles or type(goal)!=int or not 1<=goal<=500000:raise ValueError('Perfil ou duração inválidos.')
            update(run=time.strftime('hj%Y%m%d%H%M%S')+secrets.token_hex(2),result={},chunk=0,profile=profile,goal=goal,large=args.get('large') is True,drive=args.get('drive') is True,remote='',sha='')
        if not job.get('run'):raise ValueError('Comece um treino primeiro.')
        if not name:
            if op=='resume' and not job['drive']:raise ValueError('Sem cópia no Drive. Inicie um novo teste.')
            name='hj'+secrets.token_hex(5)
            update(phase='Solicitando GPU')
            update(session=name)
            run('new','-s',name,'--gpu','T4')
        else:
            sessions=run('sessions')
            if name not in sessions:raise ValueError('Sessão ausente. Verifique no Colab antes de desvincular.')
        if job['drive']:
            update(phase='Autorize o Drive no terminal')
            run('drivemount','-s',name,interactive=True)
        if job['large']:
            update(phase='Preparando leitor de dados');run('install','-s',name,'datasets')
        rid=job['run'];dest='/content/'+rid
        with tempfile.TemporaryDirectory() as td:
            bundle=Path(td)/'code.zip'
            update(phase='Enviando código e dados públicos');pack(bundle)
            run('upload','-s',name,str(bundle),dest+'.zip')
            while not pause.is_set():
                chunk=job['chunk']+1
                update(phase=f'Executando bloco {chunk}')
                script=Path(td)/'execute.py'
                script.write_text(block_script(dest,rid,job,chunk))
                out=run('exec','-s',name,'--timeout','7200','-f',str(script),timeout=7300)
                marker=re.search(r'EXPORT4 ([a-f0-9]{64})',out)
                report=re.search(r'STATUS4 (\{.*\})',out)
                if not marker or not report:
                    raise RuntimeError('Sem resultado confirmado. Consulte o registro da sessão.')
                result=json.loads(report[1])
                update(result=result,sha=marker[1],remote=dest+'/mobile.hj4',chunk=chunk)
                if result['step']>=job['goal']:break
        if job.get('sha'):
            update(phase='Baixando pesos para o celular')
            download(name)
            if job['result']['step']>=job['goal']:
                stop(name);update(phase='Concluído • modelo no celular')
            else:update(phase='Pausado • máquina ainda ativa')
        else:update(phase='Pausado antes do primeiro bloco')
    except Exception as e:
        if job.get('session') and op=='new' and not job.get('sha') and not monitor.snapshot()['meta'].get('saved') and not isinstance(e,subprocess.TimeoutExpired):
            try:stop(job['session'])
            except Exception:pass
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
            if running and not pause.is_set():monitor.log('painel','Pausa solicitada. Aguardando o fim do bloco em execução.')
            pause.set();return {}
        if running:raise ValueError('Aguarde a operação em curso.')
        if op=='forget':
            if job.get('session') and job['session'] in run('sessions'):raise ValueError('A sessão continua ativa. Encerre primeiro.')
            update(session='',phase='Sessão desvinculada',error='');return {}
        if op not in ('connect','stop','pull','new','resume'):raise ValueError('Operação inválida.')
        running=True;pause.clear();update(error='')
        threading.Thread(target=task,args=(op,a),daemon=True).start();return {}
def chat(a):
    name=a['model']
    if not re.fullmatch('[a-zA-Z0-9_-]{1,60}',name):raise ValueError('Modelo inválido')
    return reply(HOME/(name+'.hj4'),a['text'],a.get('history',[]))
sample=HOME/'Ensaio-300.hj4'
if not sample.exists():shutil.copyfile(ROOT/'v4/ensaio.hj4',sample)
