from pathlib import Path
import sys,tempfile
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'v4'),str(root)]
from train import *
from v4.mobile import Reader
torch.set_num_threads(3);torch.manual_seed(41)
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp);file=p/'mobile.hj4'
    m=Model(64);m.export(file)
    ids=torch.randint(0,1024,(1,8192))
    with torch.no_grad():
        logits=m.encode(ids)[0]@m.emb.weight.T
        assert torch.equal(logits[:4096],(m.encode(torch.cat([ids[:,:4096],ids[:,4096:].flip(1)],1))[0]@m.emb.weight.T)[:4096])
        reader=Reader(file);diff=0.
        for i,j in enumerate(ids[0].tolist()):
            use=i in (0,1,31,32,127,2047,4096,8191)
            v=reader.step(j,use)
            if use:diff=max(diff,(logits[i]-torch.tensor(v)).abs().max().item())
        reader.close();assert diff<1e-4
        print('8192 causal, C++ max error',diff)
    loss=m(ids,ids.roll(-1,1))[0];loss.backward()
    assert m.future.weight.grad.norm()>0 and all(torch.isfinite(q.grad).all() for q in m.parameters())
    print('gradientes finitos',loss.item())
    cache=Path(sys.argv[1])
    train(p/'a',cache,goal=4)
    train(p/'b',cache,goal=4,seconds=1e-9)
    train(p/'b',cache,goal=4)
    assert sha(p/'a/mobile.hj4')==sha(p/'b/mobile.hj4')
    (p/'b/s0000000004.pt').write_bytes(b'corrupt')
    assert restore(p/'b','cpu')['step']==1
    print('resume e fallback OK')
