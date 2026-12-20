"""Bridge the installed Colab CLI's OAuth prompt to the loopback panel."""
import time,os,threading,subprocess,sys,shutil
from urllib.parse import urlsplit

def google(link,drive):
    try:
        u=urlsplit(link)
        return u.scheme=='https' and u.netloc in (('accounts.google.com','colab.research.google.com','drive.google.com') if drive else ('accounts.google.com',))
    except ValueError:return False

def mounted(session):
    # Only inspect the mount root. Do not store Drive listings or CLI output.
    try:
        r=subprocess.run(['colab','ls','-s',session,'content/drive'],
                         stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                         text=True,errors='replace',timeout=25)
        return r.returncode==0 and 'MyDrive/' in r.stdout.splitlines()
    except (OSError,subprocess.TimeoutExpired):
        return False

def drive_problem(line):
    text=line.lower()
    if 'credentials could not be propagated' in text or 'credential propagation' in text:
        return 'O Google não liberou o Drive para a GPU. Autorize com a mesma conta do Colab.'
    if 'connection was lost' in text or 'connectionerror' in text or 'websocketconnectionclosed' in text:
        return 'Conexão com a GPU perdida ao abrir o Drive. Confira a sessão no Colab.'
    if 'timeouterror' in text or 'timed out' in text or 'readtimeout' in text:
        return 'Tempo esgotado ao abrir o Drive. Tente retomar pelo painel.'
    if 'session' in text and ('not found' in text or 'no active' in text):
        return 'Sessão indisponível. Confira a GPU ativa no Colab.'
    if 'mount failed' in text or 'mountpoint must' in text:
        return 'O Colab não conseguiu montar o Drive. Tente retomar pelo painel.'

class DriveUnavailable(ValueError):
    pass

class Account:
    def __init__(self):
        self.lock=threading.RLock()
        self.state='unknown'
        self.url=''
        self.proc=None
    def snapshot(self):
        with self.lock:return dict(status=self.state,url=self.url)
    def request(self,action,code='',busy=False):
        with self.lock:
            if action=='status':return self.snapshot()
            if action=='cancel':
                if self.state not in ('code','drive'):raise ValueError('Aguarde a verificação.')
                if self.proc:self.proc.kill()
                self.url='';self.state='cancelled'
            elif action=='submit':
                if not self.proc or self.state not in ('code','drive'):raise ValueError('Autorização expirada.')
                if self.state=='drive':code=''
                elif not isinstance(code,str) or not 1<=len(code.strip())<=2048 or not code.strip().isprintable() or any(c.isspace() for c in code.strip()):raise ValueError('Confira o código do Google.')
                self.state='checking';self.url=''
                try:
                    self.proc.stdin.write(code.strip()+'\n')
                    self.proc.stdin.flush()
                except OSError:self.state='failed'
            elif action in ('login','check','logout'):
                if busy:raise ValueError('Aguarde a operação em andamento.')
                if self.proc or self.state=='checking':return self.snapshot()
                if not shutil.which('colab'):raise ValueError('Abra hierjepa5 colab.')
                self.state='checking';self.url=''
                threading.Thread(target=self.worker,args=(action,),daemon=True).start()
            else:raise ValueError('Ação inválida')
            return self.snapshot()
    def worker(self,op,session=None):
        drive=op=='drive'
        args=['colab','drivemount','-s',session] if drive else ['colab','logout'] if op=='logout' else [sys.executable,os.path.abspath(__file__),op]
        final='failed'
        problem=None
        confirmed=prompted=blocked=False
        with self.lock:previous=self.state
        if drive:
            with self.lock:self.state='checking'
        try:
            with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,errors='replace',start_new_session=True,env=dict(os.environ,PYTHONUNBUFFERED='1')) as p:
                with self.lock:self.proc=p
                timeout=threading.Timer(90 if drive else 600 if op=='login' else 40,p.kill)
                timeout.daemon=True;timeout.start()
                try:
                    for line in p.stdout:
                        if drive:
                            text=line.strip().lower()
                            if text.startswith(('mounted at /content/drive','drive already mounted at /content/drive')):
                                confirmed=True
                            reason=drive_problem(line)
                            if reason:
                                if reason.startswith(('O Google','Sessão indisponível')):
                                    blocked=True
                                if blocked or not problem:problem=reason
                        link=line.strip()
                        if google(link,drive):
                            if drive and not prompted:
                                prompted=True
                                timeout.cancel()
                                timeout=threading.Timer(600,p.kill)
                                timeout.daemon=True;timeout.start()
                            with self.lock:
                                self.url=link
                                self.state='code' if 'accounts.google.com'==urlsplit(link).hostname and 'token_usage=remote' in link else 'drive' if drive else 'code'
                        elif 'Could not save the OAuth token' in line:final='storage'
                    rc=p.wait()
                    if drive and rc<0 and not problem:problem='Autorização do Drive interrompida ou expirada.'
                    if rc==13:final='storage'
                    if rc==0 and final!='storage':final='out' if op=='logout' else 'ready'
                    elif rc==12:final='out'
                finally:timeout.cancel()
        except Exception:final='failed'
        finally:
            with self.lock:
                cancelled=self.state=='cancelled'
                self.url='';self.proc=None
                if drive and final not in ('storage','out'):
                    self.state=previous
                elif not cancelled:self.state=final
        if drive:
            if cancelled:raise ValueError('Autorização do Drive cancelada.')
            if final in ('storage','out'):raise ValueError('Verifique a conta do Colab antes de retomar.')
            if confirmed and final=='ready' and not problem:return
            if mounted(session):return
            if blocked or prompted:
                raise ValueError(problem or 'Drive sem confirmação. Toque em Retomar para verificar o acesso.')
            raise DriveUnavailable(problem or 'Drive indisponível após três tentativas. Tente retomar pelo painel.')

    def mount(self,session,report=lambda msg:None,paused=lambda:False):
        for attempt in range(3):
            if attempt:
                report(f'Drive sem resposta. Reconectando na mesma GPU ({attempt+1}/3)')
                time.sleep(2**attempt)
            if paused():raise ValueError('Pausa solicitada antes de conectar o Drive.')
            with self.lock:
                if self.proc or self.state!='ready':raise ValueError('Conclua o login primeiro.')
            if mounted(session):return 'existing'
            if paused():raise ValueError('Pausa solicitada antes de conectar o Drive.')
            report(f'Conectando o Drive automaticamente ({attempt+1}/3)')
            try:
                self.worker('drive',session)
                return 'mounted'
            except DriveUnavailable:
                if attempt==2:raise

account=Account()
if __name__=='__main__':
    from colab_cli import auth
    if sys.argv[1]=='check':
        def missing(*args,**kwargs):raise SystemExit(12)
        auth._run_remote_flow=missing
    auth.get_credentials()
    if not auth._get_token_from_keyring():raise SystemExit(13)
