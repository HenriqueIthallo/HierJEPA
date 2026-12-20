"""Bridge the installed Colab CLI's OAuth prompt to the loopback panel."""
import os,threading,subprocess,sys,shutil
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
        return 'O Google não liberou o Drive para a GPU. Autorize com a mesma conta do Colab ou monte o Drive no notebook.'
    if 'connection was lost' in text or 'connectionerror' in text or 'websocketconnectionclosed' in text:
        return 'Conexão com a GPU perdida ao abrir o Drive. Confira a sessão no Colab.'
    if 'timeouterror' in text or 'timed out' in text or 'readtimeout' in text:
        return 'Tempo esgotado ao abrir o Drive. Verifique se ele já aparece no notebook.'
    if 'session' in text and ('not found' in text or 'no active' in text):
        return 'Sessão indisponível. Confira a GPU ativa no Colab.'
    if 'mount failed' in text or 'mountpoint must' in text:
        return 'O Colab não conseguiu montar o Drive. Confira a pasta drive no notebook.'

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
        with self.lock:previous=self.state
        if drive:
            with self.lock:self.state='checking'
        try:
            with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,errors='replace',start_new_session=True,env=dict(os.environ,PYTHONUNBUFFERED='1')) as p:
                with self.lock:self.proc=p
                timeout=threading.Timer(600 if op in ('login','drive') else 40,p.kill)
                timeout.daemon=True;timeout.start()
                try:
                    for line in p.stdout:
                        if drive and not problem:problem=drive_problem(line)
                        link=line.strip()
                        if google(link,drive):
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
            if mounted(session):return
            if problem:raise ValueError(problem)
            raise ValueError('O Colab não confirmou acesso a /content/drive/MyDrive. Monte o Drive no notebook da mesma GPU e retome.')

    def mount(self,session):
        with self.lock:
            if self.proc or self.state!='ready':raise ValueError('Conclua o login primeiro.')
        if mounted(session):return 'existing'
        self.worker('drive',session)
        return 'mounted'

account=Account()
if __name__=='__main__':
    from colab_cli import auth
    if sys.argv[1]=='check':
        def missing(*args,**kwargs):raise SystemExit(12)
        auth._run_remote_flow=missing
    auth.get_credentials()
    if not auth._get_token_from_keyring():raise SystemExit(13)
