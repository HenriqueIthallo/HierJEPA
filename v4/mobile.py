import ctypes as c,math,json,random
from pathlib import Path
from .tokens import Tokenizer
base=Path(__file__).resolve().parent
tok=Tokenizer(json.loads((base/'bpe.json').read_bytes()))
dll=c.CDLL(str(base.parent/'libjepa.so'))
dll.hj_open.argtypes=[c.c_char_p];dll.hj_open.restype=c.c_void_p
dll.hj_step.argtypes=[c.c_void_p,c.c_int,c.c_void_p];dll.hj_step.restype=c.c_int
dll.hj_close.argtypes=[c.c_void_p];dll.hj_close.restype=None
class Reader:
    def __init__(self,path):
        self.ptr=dll.hj_open(bytes(path))
        if not self.ptr:raise ValueError('Modelo HJ41 inválido ou acima do limite móvel (50M).')
    def step(self,t,last=True):
        buf=(c.c_float*1024)() if last else None
        if dll.hj_step(self.ptr,t,buf)<0:raise ValueError('Fora da janela de 8192.')
        if last:return list(buf)
    def close(self):
        if self.ptr:dll.hj_close(self.ptr);self.ptr=None
def reply(file,text,history):
    ids=[257]
    for q,a in history:ids.extend([261,*tok.encode(q),262,*tok.encode(a),258])
    ids.extend([261,*tok.encode(text),262])
    if len(ids)>8128:raise ValueError('Pouco espaço para responder. Limpe a conversa ou reduza a mensagem.')
    reader=Reader(file);out=[]
    try:
        for t in ids[:-1]:reader.step(t,False)
        t=262
        for _ in range(min(160,8192-len(ids))):
            logit=reader.step(t)
            top=sorted([*range(256),258,*range(264,1024)],key=lambda i:-logit[i])[:24]
            t=random.choices(top,weights=[math.exp((logit[i]-logit[top[0]])/.8) for i in top])[0]
            if t==258:break
            out.append(t)
        return dict(answer=tok.decode(out),used=len(ids)+len(out))
    finally:reader.close()
