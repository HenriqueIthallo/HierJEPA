import tempfile,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jl import *
prepare_chat()
for source in ['v3','moe']:
    m=Net.load(BASE/(source+'.jepa'))
    sp=Split(fileset('chat')[0],m.tok,'chat')
    with tempfile.TemporaryDirectory() as root:
        original=m.pack(0)
        m.run(sp);assert original!=m.pack(0)
        p=Path(root)/'model.jepa';m.save(p)
        other=Net.load(p)
        assert m.run(sp)==other.run(sp)
        assert all(m.pack(i)==other.pack(i) for i in range(3))
        print(source,'resume OK')
        sp.close()
    ids=[BOS,USER,70,71,72,ASSIST]+m.tok.encode('Teste com acentuação e várias palavras em português brasileiro.')
    for i in range(1,len(ids)):
        row=[len(ids),i,i,i+1]+ids
        a=m.update([row],False)
        alt=row[:4+i+1]+[42]*(len(ids)-i-1)
        assert a['ce']==m.update([alt],False)['ce']
        s=m.logits(ids[i-1],2,i==1);peak=max(s)
        assert abs(peak+math.log(sum(math.exp(x-peak) for x in s))-s[ids[i]]-a['ce'])<1e-4
    print(source,'cache e causalidade OK')
    for bits in (4,8):
        packed=Net.load(BASE/(source+'.jepa'))
        n=packed.compact(bits)
        out=list(packed.generate('Olá',2,limit=20,instruction=True,planner='branch'))
        assert out[-1]['done'] and n<4*m.n
        print(source,bits,'bits',n,'bytes OK')
