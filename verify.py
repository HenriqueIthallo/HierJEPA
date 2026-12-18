import tempfile
from pathlib import Path
from train import torch,Model,TEST,prompt
from mobile import Reader,reply
import numpy as np
torch.set_num_threads(2)
torch.manual_seed(3)
m=Model()
x=torch.randint(0,1024,(1,293))
y=x.roll(-1,1)
loss,ce,j,v=m(x,y,4)
loss.backward()
assert j>0 and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
print('Gradientes finitos, JEPA em 16 e 128 tokens',j.item())
m.eval()
with torch.no_grad(),tempfile.TemporaryDirectory() as d:
    f=Path(d)/'teste.hj5'
    m.export(f)
    for p in m.parameters():
        a=p.view(-1,16)
        s=a.abs().amax(1,keepdim=True).clamp_min(1e-8)/7
        a.copy_((a/s).round().clamp(-7,7)*s)
    z=m.read(m.encode(x),4)
    changed=x.clone();changed[:,113:]=0
    torch.testing.assert_close(z[:,:113],m.read(m.encode(changed),4)[:,:113])
    r=Reader(f)
    actual=torch.tensor([r.step(t) for t in x[0].tolist()])
    r.close()
    print('Causalidade OK. Erro máximo C++ vs PyTorch com pesos INT4',float((actual-z[0]).abs().max()))
    torch.testing.assert_close(actual,z[0],atol=2e-5,rtol=1e-4)
    small=Model(16,1)
    small.export(f)
    r=Reader(f)
    for i in range(131071):r.step(65,False)
    assert np.isfinite(r.step(66)).all()
    try:r.step(67)
    except ValueError:pass
    else:raise AssertionError('Limite de contexto')
    r.close()
    print('Leitura incremental de 131.072 tokens OK em modelo mínimo aleatório')
m.train()
a=torch.randint(0,1024,(1,4096))
m(a,a.roll(-1,1))[0].backward()
print('Retropropagação com recomputação em 4096 OK')
if Path('piloto/modelo.hj5').exists():
    for pattern in (*TEST,'O código é {}.'+' texto'*128+' Qual é o código?','O código é {}.'+' texto'*1024+' Qual é o código?'):
        n=sum(reply('piloto/modelo.hj5',pattern.format(i))==str(i) for i in range(10))
        print('INT4, resposta completa',pattern[:25],len(prompt(pattern.format(0))),'tokens',n,'/10')
