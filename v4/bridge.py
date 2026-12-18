"""Controle local do Google Colab CLI. Nunca recebe segredos via HTTP."""
import os,shutil,tempfile,hashlib,json,re,threading,time,subprocess,zipfile,sys,secrets
from pathlib import Path
from .mobile import reply,Reader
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
def update(**kw):
    with lock:
        job.update(kw);tmp=STATE.with_suffix('.part')
        tmp.write_text(json.dumps(job));os.replace(tmp,STATE)
def status():
    with lock:
        return dict(job,working=running,cli=bool(shutil.which('colab')),models=sorted([p.stem for p in HOME.glob('*.hj4')],reverse=True))
def run(*args,interactive=False,timeout=900):
    if not shutil.which('colab'):raise ValueError('Abra pelo comando hierjepa colab no Termux.')
    proc=subprocess.run(['colab',*args],stdin=None if interactive else subprocess.DEVNULL,stdout=None if interactive else subprocess.PIPE,stderr=None if interactive else subprocess.STDOUT,text=True,timeout=timeout)
    if proc.returncode:
        if proc.stdout:print(re.sub(r'https?://[^ ]+|(?i:bearer) +[^ ]+', '[privado]',proc.stdout[-1400:]),file=sys.stderr)
        raise RuntimeError('Falha em colab '+args[0]+'. Veja o terminal local. Confirme login e sessão.')
    return proc.stdout or ''
def pack(path):
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for f in ['tokens.py','bpe.json','model.py','data.py','train.py']:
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
def task(op,args):
    global running
    try:
        name=job['session']
        if op=='connect':
            update(phase='Confira o login no terminal')
            run('sessions',interactive=True,timeout=300)
            update(phase='Colab conectado')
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
                update(phase='Preparando dados e treinando' if chunk==1 else 'Treinando')
                script=Path(td)/'execute.py'
                script.write_text(f"""import sys,zipfile,hashlib,os,subprocess,json
from pathlib import Path
root=Path('{dest}')
with zipfile.ZipFile(str(root)+'.zip') as z:z.extractall(root)
target=Path('/content/drive/MyDrive/HierJEPA/{rid}') if {job['drive']} else root/'job'
if {job['drive']} and not Path('/content/drive/MyDrive').is_dir():raise RuntimeError('Drive ausente')
if {chunk}>1 and not list(target.glob('s*.ok')):raise RuntimeError('Checkpoint ausente')
params=[str(target),str(root/'dataset'),'{job['profile']}',{job['goal']},{job['large']},120,8192,23,0.08,{chunk}]
subprocess.run([sys.executable,'-c','import sys,json,torch; assert torch.cuda.is_available(); from train import train; train(*json.loads(sys.argv[1]))',json.dumps(params)],cwd=root/'v4',check=True)
file=target/'mobile.hj4'
import shutil
if file.parent!=root:shutil.copyfile(file,root/'mobile.hj4')
print('EXPORT4 '+hashlib.sha256((root/'mobile.hj4').read_bytes()).hexdigest())
print('STATUS4 '+(target/'status.json').read_text())
""")
                out=run('exec','-s',name,'--timeout','7200','-f',str(script),timeout=7300)
                marker=re.search(r'EXPORT4 ([a-f0-9]{64})',out)
                report=re.search(r'STATUS4 (\{.*\})',out)
                if not marker or not report:
                    print(out[-1600:],file=sys.stderr);raise RuntimeError('Sem resultado confirmado. Consulte o terminal.')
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
        if job.get('session') and op=='new' and not job.get('sha') and not isinstance(e,subprocess.TimeoutExpired):
            try:stop(job['session'])
            except Exception:pass
        update(phase='Verifique o terminal',error=str(e)[:240])
    finally:
        with lock:running=False
def action(a):
    global running
    op=a['op']
    with lock:
        if op=='pause':pause.set();return {}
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
