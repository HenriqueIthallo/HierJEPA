"""Run inside one ordinary Colab cell. Keep checkpointing without phone-side scheduling."""
from collections import deque
from pathlib import Path
import hashlib,json,os,queue,shutil,subprocess,sys,threading,time,zipfile,fcntl

def execute(root,settings):
    root=Path(root)
    root.mkdir(exist_ok=True,parents=True)
    tag=settings['attempt']
    live=root/f'live-{tag}.json'
    log=root/'atividade.log'
    seq=0
    recent=deque(maxlen=200)
    state=dict(attempt=tag,state='running')
    def write():
        tmp=live.with_suffix('.part')
        tmp.write_text(json.dumps(dict(state,at=time.time(),events=list(recent)),allow_nan=False))
        os.replace(tmp,live)
    def send(text):
        try:print(text,flush=True)
        except (BrokenPipeError,OSError):pass
    def event(row):
        nonlocal seq
        seq+=1
        row.update(seq=seq,at=time.time(),attempt=tag)
        if row.get('kind')!='sinal':
            recent.append(row)
            if log.exists() and log.stat().st_size>1048576:log.replace(root/'atividade.prev.log')
            with log.open('a',encoding='utf-8') as f:
                print(time.strftime('%H:%M:%S UTC',time.gmtime()),row.get('msg',''),file=f)
        write()
        send('HJ4 '+json.dumps(row,ensure_ascii=False))
    def train():
        with zipfile.ZipFile(str(root)+'.zip') as z:z.extractall(root)
        target=Path('/content/drive/MyDrive/HierJEPA')/root.name if settings['drive'] else root/'job'
        if settings['drive'] and not Path('/content/drive/MyDrive').is_dir():raise RuntimeError('Drive ausente')
        if settings.get('portable'):
            event(dict(kind='etapa',msg='Conferindo e restaurando o cache do Drive'))
            cache=target/'cache-v5'
            import runpy
            ns=runpy.run_path(str(root/'v4'/'transfer.py'))
            ns['mirror'](cache,root/'dataset',json.loads((cache/'index.json').read_text()))
        opts=dict(settings['options'],folder=str(target),cache=str(root/'dataset'),pause_file=str(root/f'pause-{tag}'))
        code='import sys,json,torch; assert torch.cuda.is_available(), "GPU indisponível"; from train import train; train(**json.loads(sys.argv[1]))'
        if settings.get('gpu'):
            opts['expected_gpu']=settings['gpu']
        q=queue.Queue()
        with subprocess.Popen([sys.executable,'-u','-c',code,json.dumps(opts)],cwd=root/'v4',
             stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf8',errors='replace') as child:
            def collect():
                try:
                    for s in child.stdout:q.put(s)
                finally:q.put(None)
            threading.Thread(target=collect,daemon=True).start()
            try:
                while True:
                    try:line=q.get(timeout=15)
                    except queue.Empty:
                        if child.poll() is None:event(dict(kind='sinal'))
                        continue
                    if line is None:break
                    if line.startswith('HJ4 '):
                        event(json.loads(line[4:]))
                    elif not line.startswith('HIER_RESULT '):send(line.rstrip())
                if child.wait():raise RuntimeError('Treinador interrompido. Consulte o registro.')
            finally:
                if child.poll() is None:child.terminate()
        export=root/'mobile.hj4'
        tmp=root/'mobile.part'
        shutil.copyfile(target/'mobile.hj4',tmp)
        with tmp.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        os.replace(tmp,export)
        result=json.loads((target/'status.json').read_text())
        state.update(state='finished',sha=sha,result=result)
        write()
        send('EXPORT4 '+sha)
        send('STATUS4 '+json.dumps(result))
    try:
        with (root/'training.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if live.exists():raise RuntimeError('Tentativa já iniciada.')
            event(dict(kind='etapa',msg='Execução contínua iniciada na máquina'))
            train()
    except BaseException as e:
        state.update(state='error')
        event(dict(kind='erro',msg=f'Falha na máquina ({type(e).__name__}). Confira o último checkpoint.'))
        raise
