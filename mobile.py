import ctypes as c
import json,sys
from pathlib import Path
from tokens import Tokenizer

base=Path(__file__).resolve().parent
tok=Tokenizer(json.loads((base/'bpe.json').read_text()))
lib=c.CDLL(str(base/'libhj5.so'))
lib.open5.argtypes=[c.c_char_p];lib.open5.restype=c.c_void_p
lib.step5.argtypes=[c.c_void_p,c.c_int,c.POINTER(c.c_float),c.c_float]
lib.close5.argtypes=[c.c_void_p];lib.close5.restype=None
lib.hj_open.argtypes=[c.c_char_p];lib.hj_open.restype=c.c_void_p
lib.hj_step.argtypes=[c.c_void_p,c.c_int,c.c_void_p];lib.hj_step.restype=c.c_int
lib.hj_close.argtypes=[c.c_void_p];lib.hj_close.restype=None
class Reader:
    def __init__(self,file):
        with Path(file).open('rb') as f:self.old=f.read(4)==b'HJ41'
        self.ptr=(lib.hj_open if self.old else lib.open5)(bytes(Path(file)))
        if not self.ptr:raise ValueError('Arquivo HJ51 inválido ou ausente')
    def step(self,t,last=True,limit=0.):
        a=(c.c_float*1024)() if last else None
        if not self.ptr or not 0<=t<1024:raise ValueError('Estado inválido')
        self.loops=lib.hj_step(self.ptr,t,a) if self.old else lib.step5(self.ptr,t,a,limit)
        if self.loops<0:raise ValueError('Janela esgotada ou erro de memória')
        if self.old:self.loops=1
        if last:return list(a)
    def close(self):
        if self.ptr:(lib.hj_close if self.old else lib.close5)(self.ptr);self.ptr=None

def reply(file,q,limit=.95):
    ids=[257,261,*tok.encode(q),262]
    if len(ids)>=131072:raise ValueError('Sem espaço para resposta')
    r=Reader(file)
    try:
        for i in ids[:-1]:r.step(i,False)
        last=262;out=[]
        for _ in range(min(128,131072-len(ids)+1)):
            z=r.step(last,True,limit)
            last=max(range(1024),key=z.__getitem__)
            if 256<=last<264:break
            out.append(last)
        return tok.decode(out)
    finally:r.close()
if __name__=='__main__':
    file=sys.argv[1] if len(sys.argv)>1 else base/'piloto/modelo.hj5'
    print('HierJEPA 5 • cada pergunta inicia um contexto novo. Enter para sair.')
    while True:
        try:q=input('Você > ')
        except EOFError:break
        if not q:break
        print('HJ5 >',reply(file,q))
