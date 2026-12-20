import codecs, urllib.parse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from engine import *
import analysis5
input_model=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else None
os.chdir(base)
key=secrets.token_hex(24)
url='127.0.0.1:8775'
def chat(a):
    history=a['history']
    check(len(history)%2==1,'Histórico incompleto')
    ids=[257]
    for j,text in enumerate(history):
        ids.extend([261+j%2,*tok.encode(text)])
        if j%2:ids.append(258)
    cap=8192 if header(model(a['model'])).get('old') else 131072
    check(len(ids)<cap,f'Limpe a conversa. Limite de {cap} tokens.')
    r=Reader(model(a['model']))
    try:
        for t in ids:r.step(t,False)
        last=262
        decoder=codecs.getincrementaldecoder('utf8')('replace')
        for i in range(min(int(a['limit']),512,cap-len(ids))):
            scores=r.step(last,True,.95)
            last=max(range(1024),key=scores.__getitem__)
            if 256<=last<264:break
            yield dict(text=decoder.decode(tok.words[last]),loops=r.loops,tokens=i+1)
        yield dict(text=decoder.decode(b'',final=True),done=True)
    finally:r.close()
class Handler(BaseHTTPRequestHandler):
    def headers5(self,mime,status=200):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
    def send(self,obj,status=200):
        self.headers5('application/json',status);self.wfile.write(json.dumps(obj).encode())
    def do_GET(self):
        if self.path!='/' or self.headers.get('Host')!=url:return self.send_error(404)
        self.headers5('text/html; charset=utf-8')
        self.wfile.write((base/'index.html').read_bytes().replace(b'__TOKEN__',key.encode()))
    def do_POST(self):
        if self.headers.get('X-Local')!=key or self.headers.get('Host')!=url:return self.send_error(403)
        stream=False
        try:
            op,_,s=self.path[1:].partition('?')
            size=int(self.headers.get('Content-Length',0))
            check(0<=size<=({'upload':200,'dataset':24}.get(op,2)<<20),'Arquivo grande demais')
            if op=='upload':
                f=models/(name(s)+'.hj5')
                check(s!='piloto' and not f.exists(),'Escolha outro nome')
                tmp=models/(secrets.token_hex(8)+'.part')
                try:
                    with tmp.open('wb') as out:
                        while size:
                            block=self.rfile.read(min(size,262144));check(block,'Download incompleto')
                            out.write(block);size-=len(block)
                    header(tmp);Reader(tmp).close()
                    with lock:
                        check(not f.exists(),'Nome duplicado');tmp.replace(f)
                finally:tmp.unlink(missing_ok=True)
                return self.send({})
            raw=self.rfile.read(size)
            if op=='dataset':
                install_set(s,raw);return self.send({})
            a=json.loads(raw)
            if op=='analysis':return self.send(analysis5.action(a))
            if op=='colab-url':return self.send(colab_url())
            if op=='state':return self.send(state())
            if op=='account':
                return self.send(account.request(a.get('action','status'),a.get('code',''),state()['busy']))
            if op=='run':
                if a['op'] in ('resume','start','attach','pull'):
                    mode=a.get('mode') if a['op']=='start' else state()['current'].get('cfg',{}).get('mode')
                    if mode=='cloud':check(account.snapshot()['status']=='ready','Entre pelo cartão Google Colab.')
                if a['op'] in ('resume','start','attach'):check(not analysis5.running,'Aguarde a análise')
                action(a)
            elif op=='download':
                if a['kind']=='model':f=model(a['name'])
                else:
                    f=jobs/name(a['name'])/'estado.pt'
                    check(f.is_file(),'O checkpoint completo fica na CPU ou no Drive. Para inferência exporte o .hj5.')
                with f.open('rb') as src:
                    self.headers5('application/octet-stream');stream=True;shutil.copyfileobj(src,self.wfile)
                return
            elif op=='chat':
                self.headers5('application/x-ndjson');stream=True
                for obj in chat(a):
                    self.wfile.write(json.dumps(obj).encode()+b'\n');self.wfile.flush()
                return
            elif op=='remove':
                with lock:
                    check(not state()['busy'] and a['name']!='piloto','Modelo protegido ou treino em andamento')
                    check(not any((not (r:=json.loads(p.read_text())).get('finished') and r['cfg']['model']==a['name']) for p in history()),'Modelo usado em execução incompleta')
                    model(a['name']).unlink()

            else:raise ValueError('Ação inválida')
            self.send({})
        except (ConnectionError,BrokenPipeError):pass
        except Exception as e:
            if stream:self.wfile.write(json.dumps({'error':str(e)}).encode()+b'\n')
            else:self.send({'error':str(e)},400)
    def log_message(self,*args):pass
if __name__=='__main__':
    if len(sys.argv)>1:
        src=input_model;header(src)
        target=models/('externo-'+hashlib.sha256(src.read_bytes()).hexdigest()[:10]+'.hj5')
        if not target.exists():shutil.copyfile(src,target)
    http=ThreadingHTTPServer(('127.0.0.1',8775),Handler)
    print('HierJEPA 5.2 beta 10 • http://'+url,flush=True)
    try:http.serve_forever()
    except KeyboardInterrupt:print('Painel encerrado.')
    finally:http.server_close()
