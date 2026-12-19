"""Bridge the installed Colab CLI's OAuth prompt to the loopback panel."""
import os,threading,subprocess,sys,shutil
from urllib.parse import urlsplit

def google(link,drive):
    try:
        u=urlsplit(link)
        return u.scheme=='https' and u.netloc in (('accounts.google.com','colab.research.google.com','drive.google.com') if drive else ('accounts.google.com',))
    except ValueError:return False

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
        try:
            with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  text=True,errors='replace',start_new_session=True,env=dict(os.environ,PYTHONUNBUFFERED='1')) as p:
                with self.lock:self.proc=p
                timeout=threading.Timer(600 if op in ('login','drive') else 40,p.kill)
                timeout.daemon=True;timeout.start()
                try:
                    for line in p.stdout:
                        link=line.strip()
                        if google(link,drive):
                            with self.lock:
                                self.url=link
                                self.state='code' if 'accounts.google.com'==urlsplit(link).hostname and 'token_usage=remote' in link else 'drive' if drive else 'code'
                        elif 'Could not save the OAuth token' in line:final='storage'
                    rc=p.wait()
                    if rc==13:final='storage'
                    if rc==0 and final!='storage':final='out' if op=='logout' else 'ready'
                    elif rc==12:final='out'
                finally:timeout.cancel()
        except Exception:final='failed'
        finally:
            with self.lock:
                self.url='';self.proc=None
                if self.state!='cancelled':self.state=final
        if drive and final!='ready':raise ValueError('Autorização do Drive interrompida. Confira a conta no painel.')
    def mount(self,session):
        with self.lock:
            if self.proc:raise ValueError('Conclua o login primeiro.')
            self.state='checking'
        self.worker('drive',session)

account=Account()
if __name__=='__main__':
    from colab_cli import auth
    if sys.argv[1]=='check':
        def missing(*args,**kwargs):raise SystemExit(12)
        auth._run_remote_flow=missing
    auth.get_credentials()
    if not auth._get_token_from_keyring():raise SystemExit(13)
