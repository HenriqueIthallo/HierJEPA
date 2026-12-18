from model import *
from data import prepare
from events import emit
import performance as perf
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
def train(folder,cache,profile='teste',goal=3,large=False,seconds=0,ctx=8192,seed=23,aux=.08,chunk=0,precision="auto",interval=300,compare=False,pause_file=None,min_step=0,fused=True,expected_gpu=None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    d=WIDTH[profile];gpu=torch.cuda.is_available()
    name=torch.cuda.get_device_name(0) if gpu else 'CPU'
    if expected_gpu and expected_gpu not in name.upper():
        raise RuntimeError(f'GPU recebida {name} diferente da solicitada {expected_gpu}.')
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
    m=Model(d).to(device)
    fused=bool(fused and gpu)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01,foreach=False,fused=fused)
    emit('etapa','AdamW fundido' if fused else 'AdamW padrão')
    if not cp and min_step:raise ValueError('Checkpoint ausente. Retomada cancelada para proteger o progresso.')
    dtype=perf.precision(device,precision)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16,init_scale=4096.)
    mode={torch.float16:'FP16',torch.bfloat16:'BF16',torch.float32:'FP32'}[dtype]
    emit('etapa',f'{mode} • lote automático • salvar a cada {interval} s',precision=mode)
    step=tokens=last=0
    if cp:
        step,tokens,last=cp['step'],cp['tokens'],cp['chunk']
        if step<min_step:raise ValueError('Checkpoint anterior ao passo salvo. Confira a pasta antes de continuar.')
        emit('etapa',f'Retomando do passo {step}')
        m.load_state_dict(cp['weights'])
        # AdamW restores old flags and assigns step tensors according to those flags.
        for group in cp['opt']['param_groups']:group.update(fused=fused,foreach=False)
        opt.load_state_dict(cp['opt'])
        if scaler.is_enabled() and cp.get('scaler'):scaler.load_state_dict(cp['scaler'])
        del cp
    if (chunk and last>=chunk) or step>=goal:
        if not (folder/'status.json').exists() or json.loads((folder/'status.json').read_text())['step']!=step:
            write(folder/'status.json',dict(step=step,goal=goal,profile=profile,tokens=tokens,chunk=last))
        m.export(folder/'mobile.hj4')
        return json.loads((folder/'status.json').read_text())
    def save():
        file=folder/f's{step:010d}.pt'
        tmp=file.with_suffix('.tmp')
        torch.save(dict(config=config,weights=m.state_dict(),opt=opt.state_dict(),scaler=scaler.state_dict(),step=step,tokens=tokens,chunk=chunk),tmp)
        checksum=sha(tmp);os.replace(tmp,file)
        if sha(file)!=checksum:raise IOError('Falha de verificação do checkpoint')
        ok=file.with_suffix('.ok')
        staging=ok.with_suffix('.pending');staging.write_text(checksum);os.replace(staging,ok)
        for old in sorted(folder.glob('s*.ok'))[:-2]:
            old.unlink();old.with_suffix('.pt').unlink(missing_ok=True)
    pipeline=perf.Pipeline(data['train'],goal,ctx,seed,gpu)
    pause=Path(pause_file) if pause_file else folder/'pause'
    if gpu:torch.cuda.reset_peak_memory_stats()
    start=time.monotonic();initial=tokens;lastsave=start
    probe=start;probe_tokens=tokens;measured=False
    previous=None;mb=None;fn=m;util=None
    first=step;tick=start;prev=tokens
    emit('etapa',f'Iniciando bloco {chunk} no passo {step} de {goal}')
    try:
        while step<goal:
            b,t=perf.shape(step,goal,ctx)
            x,y=pipeline.next(step)
            if previous!=t:
                previous=t
                mb=perf.initial_micro(b,t,d,torch.cuda.mem_get_info()[0]) if gpu else b
                fn=perf.benchmark(m,x,y,aux,mb,dtype) if compare else m
                emit('etapa',f'Contexto {t} • lote {b} • microlote {mb}')
                tick=probe=time.monotonic();prev=probe_tokens=tokens;probe_step=step;measured=False
            lr=(.001 if d<=224 else .00035)*min(1.,(step+1)/min(100,max(1,goal//20)))
            for g in opt.param_groups:g['lr']=lr
            retries=0
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    loss,ce,pred=perf.backward(fn,x,y,aux,mb,dtype,scaler)
                except torch.cuda.OutOfMemoryError:
                    if mb==1 and fn is m:raise
                    if fn is m:mb//=2
                    fn=m
                    emit('etapa',f'Memória insuficiente • repetindo o mesmo passo com microlote {mb}')
                except Exception as exc:
                    if fn is m:raise
                    fn=m
                    emit('erro',f'Falha na compilação ({type(exc).__name__}). Repetindo sem compilação.')
                else:
                    scaler.unscale_(opt)
                    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=False)
                    if not torch.isfinite(grad+loss.detach()).item():
                        if not scaler.is_enabled() or retries>=8:raise FloatingPointError('Perda ou gradiente inválido. Último checkpoint preservado.')
                        scaler.update(new_scale=scaler.get_scale()/2)
                        retries+=1
                        emit('etapa',f'Reduzindo a escala FP16 para {scaler.get_scale():g} e repetindo o passo')
                        continue
                    scaler.step(opt);scaler.update()
                    break
                opt.zero_grad(set_to_none=True)
                if gpu:torch.cuda.empty_cache()
            step+=1;tokens+=t*b
            now=time.monotonic();end=step==goal or seconds and now-start>=seconds or pause.exists()
            checkpoint=end or now-lastsave>=interval
            if step==first+1 or step<=3 or now-tick>=3 or checkpoint:
                if device=='cuda':torch.cuda.synchronize()
                stamp=time.monotonic()
                speed=round((tokens-prev)/max(.001,stamp-tick),1)
                vram=round(torch.cuda.memory_allocated()/2**20,1) if gpu else None
                try:ram=round(int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/2**20)
                except Exception:ram=None
                if not measured and step-probe_step>=10 and stamp-probe>=5:
                    measured=True
                    emit('etapa',f'Medição automática • {t} de contexto • {(tokens-probe_tokens)/(stamp-probe):.0f} tokens/s')
                util=pipeline.measure()
                peak=round(torch.cuda.max_memory_allocated()/2**20,1) if gpu else None
                emit('treino',f'Passo {step}/{goal} • CE {ce.item():.4f} • {speed:.0f} tokens/s',
                     step=step,goal=goal,tokens=tokens,rate=speed,overall=round((tokens-initial)/max(.001,stamp-start),1),ce=ce.item(),loss=loss.item(),jepa=pred.item(),
                     grad=grad.item(),lr=lr,context=t,peak=peak,util=util,fused=int(fused),micro=mb,precision=mode,compiled=int(fn is not m),batch=b,elapsed=round(stamp-start,2),vram=vram,ram=ram,chunk=chunk)
                tick=stamp;prev=tokens
            if checkpoint:
                emit('etapa',f'Validando o passo {step}')
                with torch.no_grad():
                    vx,vy=perf.transfer(perf.sample(data['dev'],1,ctx,419),device)
                    val=m(vx,vy,0)[1].item()
                result=dict(step=step,goal=goal,profile=profile,params=count(d),tokens=tokens,context=t,ce=ce.item(),jepa=pred.item(),val=val,device=device,rate=round((tokens-initial)/max(.001,time.monotonic()-start),1),chunk=chunk,counts=meta)
                if not math.isfinite(val):raise ValueError('Validação inválida')
                emit('validacao',f'Validação • passo {step} • CE {val:.4f}',step=step,val=val,ce=ce.item(),tokens=tokens)
                emit('etapa','Gravando e verificando o checkpoint')
                save();write(folder/'status.json',result)
                emit('salvo',f'Checkpoint conferido no passo {step}',step=step)
                with (folder/'metrics.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
                print('HIER_RESULT '+json.dumps(result),flush=True)
                tick=lastsave=time.monotonic()
                if end or pause.exists():break
    finally:pipeline.close()
    emit('etapa','Exportando os pesos para o celular')
    m.export(folder/'mobile.hj4')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder');p.add_argument('--cache',default='cache-v4');p.add_argument('--profile',choices=WIDTH,default='teste')
    p.add_argument('--steps',type=int,default=3);p.add_argument('--large',action='store_true');p.add_argument('--context',type=int,choices=[512,2048,4096,8192],default=8192)
    p.add_argument('--precision',choices=['auto','fp16','fp32'],default='auto')
    p.add_argument('--compare',action='store_true')
    p.add_argument('--interval',type=int,choices=[120,300,600,900],default=300)
    a=p.parse_args();train(a.folder,a.cache,a.profile,a.steps,a.large,ctx=a.context,precision=a.precision,compare=a.compare,interval=a.interval)
