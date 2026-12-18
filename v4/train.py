from model import *
from data import prepare
import argparse, numpy as np, shutil
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,value):
    tmp=p.with_suffix('.writing');tmp.write_text(json.dumps(value,allow_nan=False));os.replace(tmp,p)
def restore(folder,device):
    for p in sorted(folder.glob('s*.ok'),reverse=True):
        file=p.with_suffix('.pt')
        if file.is_file() and sha(file)==p.read_text():
            return torch.load(file,map_location=device,weights_only=True)
    if list(folder.glob('s*.ok')):raise ValueError('Nenhuma cópia válida. Preserve a pasta para recuperação.')
def train(folder,cache,profile='teste',goal=3,large=False,seconds=0,ctx=8192,seed=23,aux=.08,chunk=0):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    cache=Path(cache);meta=prepare(cache,large)
    if bool(meta['extra'])!=bool(large):raise ValueError('Use um cache distinto para cada conjunto.')
    if meta['bpe']!=sha(BASE/'bpe.json') or any(sha(cache/(k+'.bin'))!=meta[k+'_sha'] for k in ('train','dev')):raise ValueError('Cache incompatível ou incompleto')
    d=WIDTH[profile];device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu':torch.set_num_threads(min(4,os.cpu_count() or 1))
    if d>1856 and (device=='cpu' or torch.cuda.mem_get_info()[0]<count(d)*23+ctx*d*300):
        raise MemoryError('Perfil grande demais para a memória disponível.')
    torch.manual_seed(seed)
    data={k:np.memmap(cache/(k+'.bin'),mode='r',dtype='<i2').reshape(-1,2) for k in ('train','dev')}
    config=[profile,large,seed,ctx,meta['train_sha'],meta['dev_sha'],meta['bpe'],aux]
    cp=restore(folder,'cpu')
    if cp and cp['config']!=config:raise ValueError('Configuração alterada. Escolha outra sessão.')
    m=Model(d).to(device);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01,foreach=False)
    step=tokens=last=0
    if cp:
        step,tokens,last=cp['step'],cp['tokens'],cp['chunk']
        m.load_state_dict(cp['weights']);opt.load_state_dict(cp['opt']);del cp
    if (chunk and last>=chunk) or step>=goal:
        if not (folder/'status.json').exists() or json.loads((folder/'status.json').read_text())['step']!=step:
            write(folder/'status.json',dict(step=step,goal=goal,profile=profile,tokens=tokens,chunk=last))
        m.export(folder/'mobile.hj4')
        return json.loads((folder/'status.json').read_text())
    bf=device=='cuda' and torch.cuda.is_bf16_supported()
    def batch(k,b,t,r):
        rows=[]
        for _ in range(b):
            for trial in range(100):
                i=r.randrange(len(data[k])-t)
                v=data[k][i:i+t+1]
                if (v[1:,1]>=0).any():break
            else:raise ValueError('Janela sem respostas.')
            rows.append(v)
        a=torch.tensor(np.stack(rows),device=device,dtype=torch.long)
        return a[:,:-1,0],a[:,1:,1]
    def save():
        file=folder/f's{step:010d}.pt'
        tmp=file.with_suffix('.tmp')
        torch.save(dict(config=config,weights=m.state_dict(),opt=opt.state_dict(),step=step,tokens=tokens,chunk=chunk),tmp)
        checksum=sha(tmp);os.replace(tmp,file)
        if sha(file)!=checksum:raise IOError('Falha de verificação do checkpoint')
        file.with_suffix('.ok').write_text(checksum)
        for old in sorted(folder.glob('s*.ok'))[:-2]:
            old.unlink();old.with_suffix('.pt').unlink(missing_ok=True)
    start=time.monotonic();initial=tokens;lastsave=start
    if step>=goal:return json.loads((folder/'status.json').read_text())
    while step<goal:
        # The last part always uses individual sequences of the requested length.
        t=ctx if step>=int(goal*.65) or goal<=4 else min(ctx,512 if step<goal*.3 else 2048)
        b=max(1,min(16,8192//t))
        x,y=batch('train',b,t,random.Random(seed+step))
        opt.zero_grad(set_to_none=True)
        lr=(.001 if d<=224 else .00035)*min(1.,(step+1)/min(100,max(1,goal//20)))
        for g in opt.param_groups:g['lr']=lr
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf):
            loss,ce,pred=m(x,y,aux)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        step+=1;tokens+=t*b
        now=time.monotonic();end=step==goal or seconds and now-start>=seconds or (folder/'pause').exists()
        if end or (not seconds and (step%100==0 or now-lastsave>=300)):
            with torch.no_grad():
                vx,vy=batch('dev',1,ctx,random.Random(419))
                val=m(vx,vy,0)[1].item()
            result=dict(step=step,goal=goal,profile=profile,params=count(d),tokens=tokens,context=t,ce=ce.item(),jepa=pred.item(),val=val,device=device,rate=round((tokens-initial)/max(.001,time.monotonic()-start),1),chunk=chunk,counts=meta)
            if not math.isfinite(val):raise ValueError('Validação inválida')
            save();write(folder/'status.json',result)
            with (folder/'metrics.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
            print('HIER_RESULT '+json.dumps(result),flush=True)
            lastsave=time.monotonic()
            if end:break
    m.export(folder/'mobile.hj4')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('--cache',default='cache-v4');p.add_argument('--profile',choices=WIDTH,default='teste')
    p.add_argument('--steps',type=int,default=3);p.add_argument('--large',action='store_true');p.add_argument('--context',type=int,choices=[512,2048,4096,8192],default=8192)
    a=p.parse_args();train(a.folder,a.cache,a.profile,a.steps,a.large,ctx=a.context)
