"""Teste de recuperação de chaves em português. Não entra no treino."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'v4'))
from model import *
torch.set_num_threads(3)
m=Model(64)
with open(root/'v4/ensaio.hj4','rb') as f,torch.no_grad():
    assert f.read(8)==struct.pack('<4sI',b'HJ41',64)
    for w in [m.emb.weight,m.gate]+[l.weight for l in m.layers]:
        w.copy_(torch.frombuffer(bytearray(f.read(4*w.numel())),dtype=torch.float32).reshape(w.shape))
m.eval()
with torch.no_grad():
    for n in [512,2048,4096,8000]:
        suffix=tok.encode(' Qual era o código?')+[262]
        pad=tok.encode(' O céu é azul e a árvore está no parque. ')*n
        def make(i):
            prefix=[257,261]+tok.encode('O código é ')+[48+i]
            return prefix+pad[:n-len(suffix)]+suffix
        h=m.encode(torch.tensor([make(i) for i in range(10)]))[:,-1]
        logits=h@m.emb.weight[48:58].T
        print(n,'tokens depois da chave • acertos entre 10 dígitos',int((logits.argmax(1)==torch.arange(10)).sum()),'/10')
