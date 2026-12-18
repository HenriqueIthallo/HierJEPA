from model import *
from data import prepare
from events import emit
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
    d=WIDTH[profile];gpu=torch.cuda.is_available()
    name=torch.cuda.get_device_name(0) if gpu else 'CPU'
    emit('motor',f'{name} • {profile} • {count(d):,} parâmetros'.replace(',','.'),device=name,params=count(d),chunk=chunk,
         capacity=round(torch.cuda.get_device_properties(0).total_memory/2**20) if gpu else None)
    cache=Path(cache);meta=prepare(cache,large)
    emit('dados',f"Conferindo dados • {meta['train']:,} tokens de treino e {meta['dev']:,} de validação".replace(',','.'))
    if bool(meta['extra'])!=bool(large):raise ValueError('Use um cache distinto para cada conjunto.')
    if meta['bpe']!=sha(BASE/'bpe.json') or any(sha(cache/(k+'.bin'))!=meta[k+'_sha'] for k in ('train','dev')):raise ValueError('Cache incompatível ou incompleto')
    d=WIDTH[profile];device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cpu':torch.set_num_threads(min(4,os.cpu_count() or 1))
    if d>1856 and (device=='cpu' or torch.cuda.mem_get_info()[0]<count(d)*23+ctx*d*300):
        raise MemoryError('Perfil grande demais para a memória disponível.')
    torch.manual_seed(seed)
    data={k:np.memmap(cache/(k+'.bin'),mode='r',dtype='<i2').reshape(-1,2) for k in ('train','dev')}
    config=[profile,large,seed,ctx,meta['train_sha'],meta['dev_sha'],meta['bpe'],aux]
    emit('etapa','Verificando checkpoints e preparando o modelo')
    cp=restore(folder,'cpu')
    if cp and cp['config']!=config:raise ValueError('Configuração alterada. Escolha outra sessão.')
    m=Model(d).to(device);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01,foreach=False)
    step=tokens=last=0
    if cp:
        step,tokens,last=cp['step'],cp['tokens'],cp['chunk']
        emit('etapa',f'Retomando do passo {step}')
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
    first=step;tick=start;prev=tokens
    emit('etapa',f'Iniciando bloco {chunk} no passo {step} de {goal}')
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
        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        step+=1;tokens+=t*b
        now=time.monotonic();end=step==goal or seconds and now-start>=seconds or (folder/'pause').exists()
        if step==first+1 or step<=3 or now-tick>=3 or end:
            if device=='cuda':torch.cuda.synchronize()
            stamp=time.monotonic()
            speed=round((tokens-prev)/max(.001,stamp-tick),1)
            vram=round(torch.cuda.memory_allocated()/2**20,1) if gpu else None
            try:ram=round(int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/2**20)
            except Exception:ram=None
            emit('treino',f'Passo {step}/{goal} • CE {ce.item():.4f} • {speed:.0f} tokens/s',
                 step=step,goal=goal,tokens=tokens,rate=speed,ce=ce.item(),loss=loss.item(),jepa=pred.item(),
                 grad=grad.item(),lr=lr,context=t,batch=b,elapsed=round(stamp-start,2),vram=vram,ram=ram,chunk=chunk)
            tick=stamp;prev=tokens
        if end or (not seconds and (step%100==0 or now-lastsave>=300)):
            emit('etapa',f'Validando o passo {step}')
            with torch.no_grad():
                vx,vy=batch('dev',1,ctx,random.Random(419))
                val=m(vx,vy,0)[1].item()
            result=dict(step=step,goal=goal,profile=profile,params=count(d),tokens=tokens,context=t,ce=ce.item(),jepa=pred.item(),val=val,device=device,rate=round((tokens-initial)/max(.001,time.monotonic()-start),1),chunk=chunk,counts=meta)
            if not math.isfinite(val):raise ValueError('Validação inválida')
            emit('validacao',f'Validação • passo {step} • CE {val:.4f}',step=step,val=val,ce=ce.item(),tokens=tokens)
            emit('etapa','Gravando e verificando o checkpoint')
            save();write(folder/'status.json',result)
            emit('salvo',f'Checkpoint conferido no passo {step}',step=step)
            with (folder/'metrics.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
            print('HIER_RESULT '+json.dumps(result),flush=True)
            lastsave=time.monotonic()
            if end:break
    emit('etapa','Exportando os pesos para o celular')
    m.export(folder/'mobile.hj4')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('--cache',default='cache-v4');p.add_argument('--profile',choices=WIDTH,default='teste')
    p.add_argument('--steps',type=int,default=3);p.add_argument('--large',action='store_true');p.add_argument('--context',type=int,choices=[512,2048,4096,8192],default=8192)
    a=p.parse_args();train(a.folder,a.cache,a.profile,a.steps,a.large,ctx=a.context)
