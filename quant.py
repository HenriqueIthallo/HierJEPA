"""Compara pesos compactados sem alterar o arquivo FP32."""
from jl import *
def evaluate(path,bits):
    net=Net.load(path)
    sp=Split(fileset(net.c['dataset'])[1],net.tok,net.kind)
    size=net.n*4 if bits==32 else net.compact(bits)
    rng=random.Random(941);loss=ok=n=0;start=time.perf_counter()
    for i in range(20):
        row=sp.row(rng,net.c['T'],net.c['mode'] in ('instruction','dialog'),False)
        for j in range(1,row[3]):
            logits=net.logits(row[3+j],net.c['K'],j==1)
            if j<row[2]:continue
            y=row[4+j];peak=max(logits)
            loss+=peak+math.log(sum(math.exp(x-peak) for x in logits))-logits[y];n+=1
            ok+=peak==logits[y]
    sp.close()
    print(json.dumps(dict(bits=bits,bytes=size,ce=loss/n,acc=ok/n,targets=n,targets_sec=n/(time.perf_counter()-start))),flush=True)
if __name__=='__main__':
    prepare_chat()
    path=Path(sys.argv[1]) if len(sys.argv)>1 else BASE/'hier.jepa'
    for bits in (32,8,4):evaluate(path,bits)
