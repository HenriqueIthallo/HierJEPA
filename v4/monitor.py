"""Monitor local do treino. Sem URLs de acesso, comandos interativos ou texto do corpus."""
from collections import deque
from pathlib import Path
import json,math,os,re,threading,time,subprocess

def clean(text):
    s=re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]','',str(text)).strip()
    if re.search(r'(?i)(authorization|oauth|password|passwd|refresh.token|access.token|api.key|client.secret|goog[0-9]|bearer|cookie|ya29\.|hf_\w+|\btoken\b|authenticate|credentials|[\w.-]+@[\w.-]+|private.key|\bsecret\b|api[-_]token|auth[-_ ]?code|verification code|4/[A-Za-z0-9_-]{8,})',s):
        return '[linha privada omitida]'
    s=re.sub(r'(?i)(?:https?|wss?)://\S+|/content/drive/\S+|[A-Za-z0-9_.=-]{38,}','[privado]',s)
    return ''.join(c for c in s if c.isprintable())[:400]

class Monitor:
    def __init__(self,home):
        self.lock=threading.RLock()
        self.path=Path(home)/'monitor.json'
        self.events=deque(maxlen=200)
        self.points=deque(maxlen=240)
        self.meta={}
        self.last=0
        try:
            old=json.loads(self.path.read_bytes())
            self.events.extend(old['events']);self.points.extend(old['points'])
            self.meta=old['meta']
        except (ValueError,OSError,KeyError,TypeError):pass
    def reset(self):
        with self.lock:
            self.events.clear();self.points.clear();self.meta.clear()
            self.last=0
    def remote_signal(self,stamp):
        with self.lock:self.meta['signal']=min(stamp,time.time())
    def begin_block(self):
        with self.lock:
            self.meta.pop('stage',None)
            self.meta.pop('signal',None)
            self.meta['requested']=time.time()
    def snapshot(self):
        with self.lock:
            return dict(events=list(self.events),points=list(self.points),meta=self.meta.copy())
    def persist(self,force=False):
        with self.lock:
            if not force and time.monotonic()-self.last<5:return
            try:
                tmp=self.path.with_suffix('.part')
                tmp.write_text(json.dumps(self.snapshot(),ensure_ascii=False,allow_nan=False))
                tmp.replace(self.path)
                self.last=time.monotonic()
            except OSError:pass
    def log(self,kind,text,at=None):
        with self.lock:
            msg=clean(text)
            if not msg:return
            self.events.append(dict(at=at or time.time(),kind=kind,text=msg))
            self.persist()
    def receive(self,line):
        line=line.strip()
        if not line or line.startswith(('EXPORT4 ','STATUS4 ','HIER_RESULT ')):return
        if not line.startswith('HJ4 '):
            self.log('erro' if re.search(r'error|failed|exception|fatal',line,re.I) else 'cli',line)
            return
        try:
            row=json.loads(line[4:])
            if not isinstance(row,dict):raise ValueError()
            kind=row.get('kind')
            if kind not in ('dados','treino','validacao','salvo','motor','etapa','erro','sinal'):raise ValueError()
            numbers={k:v for k,v in row.items() if k in ('step','goal','tokens','ce','val','rate','overall','jepa','lr','grad','loss','context','params','vram','capacity','batch','chunk','elapsed','ram','done','total','fused','micro','peak','util','compiled') and type(v) in (float,int) and math.isfinite(v)}
        except (ValueError,TypeError,OverflowError):
            self.log('erro','Evento incompleto. Aguardando o próximo.');return
        with self.lock:
            tag=row.get('attempt')
            seq=row.get('seq')
            now=time.time()
            if isinstance(tag,str) and type(seq) is int:
                if tag==self.meta.get('attempt') and seq<=self.meta.get('seq',0):return
                if tag!=self.meta.get('attempt'):
                    for key in ('util','peak','vram','precision','compiled','micro','fused','device','capacity'):self.meta.pop(key,None)
                self.meta.update(attempt=tag,seq=seq)
                if type(row.get('at')) in (float,int) and 0<row['at']<now:now=row['at']
            self.meta['signal']=now
            if row.get('precision') in ('FP32','FP16','BF16'):self.meta['precision']=row['precision']
            if kind=='sinal':return
            if kind=='motor':self.meta['device']=clean(row.get('device',''))
            for k in ('params','capacity','chunk','vram','ram','fused','micro','peak','compiled','util'):
                if k in numbers:self.meta[k]=numbers[k]
            if kind in ('etapa','dados','treino','validacao','salvo','motor'):
                self.meta['stage']='Treinando' if kind=='treino' else clean(row.get('msg',''))
            if kind in ('treino','validacao','salvo') and 'step' in numbers:
                step=numbers['step']
                while self.points and self.points[-1]['step']>step:self.points.pop()
                if self.points and self.points[-1]['step']==step:numbers={**self.points.pop(),**numbers}
                self.points.append(dict(numbers,at=now))
                if kind=='salvo':self.meta['saved']=step
                if 'val' in numbers:self.meta.update(val=numbers['val'],valStep=step)
            self.log(kind,row.get('msg',''),now)
            if kind=='salvo':self.persist(True)

def stream(cmd,on_line,timeout):
    # Drain stdout and stderr together, keeping only a bounded tail for the final protocol.
    proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
        env=dict(os.environ,PYTHONUNBUFFERED='1',NO_COLOR='1'),text=True,encoding='utf8',errors='replace',bufsize=1)
    expired=threading.Event()
    def expire():
        if proc.poll() is None:
            expired.set();proc.kill()
    timer=threading.Timer(timeout,expire);timer.daemon=True;timer.start()
    tail=deque(maxlen=64)
    try:
        for line in proc.stdout:
            tail.append(line[-4096:])
            on_line(line)
        proc.wait()
    finally:
        timer.cancel()
        if proc.poll() is None:proc.kill()
        proc.wait();proc.stdout.close()
    if expired.is_set():raise subprocess.TimeoutExpired(cmd,timeout)
    return proc.returncode,''.join(tail)
