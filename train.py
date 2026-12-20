import argparse, random, hashlib, json, time
from pathlib import Path
import numpy as np
from sequences import Sequences
from prepare import stage

def resources(device):
    result={}
    try:
        import os
        result['rss']=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/1048576
    except (OSError,ValueError,IndexError):pass
    if device=='cuda':
        free,total=torch.cuda.mem_get_info()
        result.update(vram=(total-free)/1048576,capacity=total/1048576)
        try:result['util']=torch.cuda.utilization()
        except Exception:pass
    return result
from hj5 import Model,tok,torch

TRAIN=['Escreva o dígito {}','Copie {}','Diga só {}','Qual foi o número {}?','A senha é {}. Repita a senha.','Mostre apenas o número {}.','Guarde {} e diga qual era.','Número {}. Repita.']
TEST=['O código é {}. Qual é o código? Responda só com um dígito.','Repita apenas este número: {}']
def prompt(s):return [257,261,*tok.encode(s),262]
def exercise(b,device,step):
    pairs=[]
    for i in range(b):
        j=random.randrange(10)
        a=prompt(random.choice(TRAIN).format(j))
        if step%10==9:
            a=prompt("A senha é "+str(j)+"."+random.choice([" casa"," livro"," palavra"])*random.randint(4,90)+" Repita a senha.")
        pairs.append((a+[48+j],[-1]*(len(a)-1)+[48+j,258]))
    return tuple(torch.nn.utils.rnn.pad_sequence([torch.tensor(z) for z in col],batch_first=True,padding_value=p).to(device) for col,p in zip(zip(*pairs),(256,-1)))

@torch.no_grad()
def evaluate(m,mem,pred,loops):
    m.eval()
    for pattern in TEST:
        rows=[prompt(pattern.format(i)) for i in range(10)]
        h=m.encode(torch.nn.utils.rnn.pad_sequence([torch.tensor(r) for r in rows],True,256).to(m.emb.weight.device),mem)
        last=h[range(10),[len(r)-1 for r in rows]]
        logits=m.read(last,loops,pred)
        print(pattern,'livre',int((logits.argmax(-1)==torch.arange(48,58,device=h.device)).sum()),'/10 | entre dígitos',(logits[:,48:58].argmax(-1)).tolist(),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('piloto'))
    p.add_argument('--data',type=Path,help='Pasta do cache V4')
    p.add_argument('--size',choices=['mini','50M'],default='mini')
    p.add_argument('--epochs',type=int,default=0)
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--save',type=int,default=100)
    p.add_argument('--contexts',default='512,2048,8192')
    p.add_argument('--loops',type=int,choices=range(1,5),default=4)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--no-memory',action='store_true')
    p.add_argument('--no-jepa',action='store_true')
    p.add_argument('--no-reg',action='store_true')
    a=p.parse_args()
    ctx=list(map(int,a.contexts.split(',')))
    assert 1<=min(ctx)<=max(ctx)<=131072 and a.steps>0 and a.save>0
    if not a.data and a.size!='mini':p.error('Informe --data para treino de linguagem')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    random.seed(51); torch.manual_seed(51)
    m=Model(*((736,8) if a.size=='50M' else (64,2))).to(device)
    fp16=device=='cuda' and 'T4' in torch.cuda.get_device_name(0)
    bf16=device=='cuda' and not fp16 and torch.cuda.is_bf16_supported()
    scaler=torch.amp.GradScaler('cuda',init_scale=1024.) if fp16 else None
    stage('Rede inicializada',hardware=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',
          parameters=sum(t.numel() for t in m.parameters()),precision='FP16' if fp16 else 'BF16' if bf16 else 'FP32')
    opt=torch.optim.AdamW(m.parameters(),lr=.00035 if a.data else .003)
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/'estado.pt'
    mem,pred,reg=not a.no_memory,not a.no_jepa,0 if a.no_reg else .01
    config=(a.size,mem,pred,reg,a.loops,ctx,str(a.data))
    if a.data:
        stage('Conferindo integridade dos dados')
        index=json.loads((a.data/'index.json').read_text())
        if index['bpe']!=hashlib.sha256(Path(__file__).with_name('bpe.json').read_bytes()).hexdigest():raise ValueError('BPE diferente da V4')
        for key in ("train","dev"):
            with (a.data/(key+".bin")).open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()!=index[key+"_sha"]:raise ValueError("Cache corrompido")
        data={key:np.memmap(a.data/(key+'.bin'),mode='r',dtype='<i2').reshape(-1,2) for key in ['train','dev']}
        config+=tuple(index[k+'_sha'] for k in data)
        train=Sequences(a.data,'train',data['train'],index)
        dev=Sequences(a.data,'dev',data['dev'],index)
        budget=8192 if device=='cuda' else 256
        config+=('isolated-v1',budget,index.get('train_idx'),index.get('dev_idx'))
        if a.epochs:
            if len(ctx)!=1 or a.epochs<1:p.error('Escolha um contexto único para épocas completas')
            stage('Organizando lotes por tamanho e categoria')
            train.schedule(ctx[0],budget,0)
            a.steps=len(train.batches)*a.epochs
            print('GOAL',a.steps,flush=True)
    elif a.epochs:p.error('Épocas exigem --data')
    start=0
    if a.resume:
        stage('Restaurando o último checkpoint')
        state=torch.load(ck,map_location='cpu',weights_only=True)
        previous=state['config']
        if previous!=config and not (a.data and previous==config[:-4]):raise ValueError('Configuração incompatível')
        m.load_state_dict(state['model']);opt.load_state_dict(state['opt'])
        if fp16 and state.get('scaler'):scaler.load_state_dict(state['scaler'])
        stage('Checkpoint restaurado no passo '+str(state['step']))
        random.setstate(state['rng']);start=state['step'];del state
    elif ck.exists():p.error('Use --resume ou escolha outra pasta')
    def precision():
        return torch.autocast('cuda',dtype=torch.float16 if fp16 else torch.bfloat16,enabled=fp16 or bf16)
    stage('Aguardando o primeiro lote')
    begin=time.monotonic(); processed=0
    last=begin;last_tokens=0;hardware={};sampled=None
    latest_write=0
    for i in range(start,a.steps):
        m.train()
        t=ctx[i*len(ctx)//a.steps]
        if a.data:
            x,y,processed_now,category=train.batch(t,budget,i,device)
        else:
            x,y=exercise(32,device,i);processed_now=x.numel();category='piloto'
        loops=random.Random(i+17).randint(1,a.loops)
        for attempt in range(12):
            opt.zero_grad(set_to_none=True)
            with precision():loss,ce,j,v=m(x,y,loops,mem,pred,reg)
            if not fp16:
                loss.backward()
                gradient=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                break
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gradient=torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            if not torch.isfinite(loss):raise RuntimeError('HJ_FP16')
            if not torch.isfinite(gradient):
                scaler.update(new_scale=scaler.get_scale()/2)
                continue
            scaler.step(opt)
            scaler.update()
            break
        else:raise RuntimeError('HJ_FP16')
        processed+=processed_now
        pause=(a.out/'pause').exists() or Path('pause').exists()
        if i==start or pause or (i+1)%a.save==0 or i+1==a.steps or ((i+1)%5==0 and time.monotonic()-last>=2):
            ce_now=ce.item()
            now=time.monotonic()
            if sampled is None or now-sampled>=10:
                hardware=resources(device);sampled=now
            elapsed=max(.001,now-begin)
            metrics=dict(step=i+1,category=category,ce=ce_now,jepa=j.item(),tokens=processed,
                         speed=(processed-last_tokens)/max(.001,now-last),average=processed/elapsed,
                         elapsed=elapsed,eta=(a.steps-i-1)*elapsed/(i+1-start),ctx=x.size(1),batch=x.size(0),
                         loss=loss.item(),grad=gradient.item(),lr=opt.param_groups[0]['lr'],
                         gpu=torch.cuda.max_memory_allocated()/1048576 if device=='cuda' else None,**hardware)
            print("METRIC",json.dumps(metrics,allow_nan=False),flush=True)
            last_tokens=processed;last=now
            if not latest_write or now-latest_write>=15 or pause or i+1==a.steps:
                (a.out/'latest.json').write_text(json.dumps(metrics))
                latest_write=now
        if pause or (i+1)%a.save==0 or i+1==a.steps:
            stage('Salvando checkpoint')
            tmp=ck.with_suffix('.part')
            torch.save(dict(config=config,goal=a.steps,step=i+1,model=m.state_dict(),opt=opt.state_dict(),rng=random.getstate(),scaler=scaler.state_dict() if fp16 else None),tmp)
            tmp.replace(ck)
            print("SAVED",i+1,flush=True)
            if a.data:
                stage('Validando por categoria')
                m.eval();totals={};counts={}
                with torch.no_grad(),precision():
                    for kind,(vx,vy) in dev.validation(min(4096,t),device):
                        count=int((vy!=-1).sum())
                        value=m(vx,vy,a.loops,mem,pred,reg)[1].item()
                        totals[kind]=totals.get(kind,0)+count*value
                        counts[kind]=counts.get(kind,0)+count
                details={k:totals[k]/counts[k] for k in counts}
                print('CATEGORIES',json.dumps(details,allow_nan=False),flush=True)
                print('VAL',sum(totals.values())/sum(counts.values()),flush=True)
            if pause:break
    stage('Exportando modelo INT4')
    m.export(a.out/'modelo.hj5',mem,pred,a.loops)
if __name__=='__main__':main()
