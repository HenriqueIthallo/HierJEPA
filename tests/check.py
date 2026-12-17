import sys,os,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).absolute().parents[1]))
with tempfile.TemporaryDirectory() as tmp:
    os.environ['JEPA_HOME']=tmp
    from jl import *
    prepare_chat()
    print('Conversa: 10.800 / 600 / 600')
    assert all(parameters(dict(d=d,m=d,z=d//2,L=L),v)==expected for (d,L,v),expected in [
        ((32,2,264),22896),((176,6,1024),981992),((960,9,1024),33039840)])
    m=Net(dict(d=32,m=32,z=16,K=2,L=2,mode="text",lr=.003,wd=0))
    r=[[8,5,1,8,257,97,98,99,97,98,99,258]]
    h=sha(m.pack(0));ce=m.update(r,False)['ce'];assert sha(m.pack(0))==h
    for i in range(500):m.update(r)
    assert sha(m.pack(0))!=h
    after=m.update(r,False)['ce']
    assert after<.1
    text=''.join(x['piece'] for x in m.generate('',2,temp=0,limit=16))
    print('Overfit',m.core,ce,after,repr(text));assert text=='abcabc'
    print('Teste de retomada com predição, SIGReg e AdamW')
    a=Net();tr=Split(fileset('gsd')[0],a.tok,'text')
    for i in range(10):a.run(tr)
    p=DATA/'test.jepa';a.save(p);b=Net.load(p)
    for i in range(10):assert a.run(tr)==b.run(tr)
    for i in range(3):assert a.pack(i)==b.pack(i)
    print('Pesos e momentos idênticos no passo',b.step)
    wrong=bytearray(p.read_bytes());wrong[-70]^=1;p.write_bytes(wrong)
    try:Net.load(p);assert False
    except ValueError: print('Corrupção detectada')
    for file in ('exemplo','dialogos'):
        m=Net.load(BASE/(file+'.jepa'))
        t=m.tok;sample='São Paulo 🧑🏽‍💻\r\n  Ação. 命'
        assert sample==t.decode(t.encode(sample))
        print(file,m.core,m.step,m.tokens,'tokens')
        sp=Split(fileset(m.c['dataset'])[0],t,m.kind)
        for interval_len in (8,32,64,192):
            for j in range(200):
                row=sp.row(random.Random(j),interval_len,file=='dialogos',False)
                assert row[0] <= interval_len+1 and 1<=row[2]<row[3]<=row[0]
        sp.close()
    print('BPE, bytes, janela e máscaras OK')
    m=Net(dict(mode='future',d=48,z=20,m=32,K=1))
    tr=Split(fileset('dom')[0],m.tok,'text')
    assert m.run(tr)['ce'] is None and m.text_steps==0
    pairs=Net(dict(mode='views',d=16,z=8,m=16,K=0,views=.2))
    assert pairs.update(r*2)['reg']>0
    m=Net(dict(d=176,m=176,z=88,L=6,T=16,batch=2),t)
    assert m.core==981992
    sp=Split(fileset('gsd')[0],t,'text');original=m.pack(0);loss=m.run(sp)
    assert m.pack(0)!=original
    print('Nano',m.core,'um passo híbrido',loss['loss'])
    print('Todos os testes foram aprovados.')

