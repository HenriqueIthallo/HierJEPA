import tempfile,sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jl import *
from diagnostics import spectrum
prepare_chat()
for src,kind in [('chat','chat'),('gsd','text'),('dom','text')]:
    seen=set()
    for path in fileset(src):
        keys=set()
        for line in path.open():
            key=json.loads(line)[0] if src=='chat' else line
            keys.add(' '.join(key.casefold().split()))
        print(path.name,len(keys),len(keys&seen),'interseções')
        assert not keys&seen
        seen.update(keys)
cfg=dict(hop=2,span=4,d=32,m=32,z=16,L=2,sadl=.01,mtp=.04,threads=2)
tr=Split(fileset('gsd')[0],Tokenizer(),'text')
with tempfile.TemporaryDirectory() as td:
    for target in range(4):
        m=Net(dict(cfg,target=target,qat=4 if target==0 else 0))
        for _ in range(3):m.run(tr)
        p=Path(td)/'temp.jepa';m.save(p);b=Net.load(p)
        assert m.run(tr)==b.run(tr)
        assert all(m.pack(i)==b.pack(i) for i in range(4 if target==2 else 3))
        print('resume',target,'OK')
    m=Net(cfg);m.kind='text';m.fingerprint=tr.hash
    ids=[257,12,59,4,7,9,33,82,81,20]
    for k in range(1,len(ids)):
        row=[len(ids),k,1,k+1]+ids
        a=m.update([row],False)
        alt=row[:4+k+1]+[42]*(len(ids)-k-1)
        assert a['ce']==m.update([alt],False)['ce']
        scores=[m.logits(t,2,i==0) for i,t in enumerate(ids[:k])][-1]
        peak=max(scores);loss=peak+math.log(sum(math.exp(x-peak) for x in scores))-scores[ids[k]]
        row[2]=k
        assert abs(loss-m.update([row],False)['ce'])<1e-4
    print('Causalidade e cache OK')
    for plan in ['auto','direct','hier','graph','branch','both']:
        ans=list(m.generate('Oi',2,planner=plan,budget=2,limit=6))
        assert ans[-1]['done']
    rows=[[8,4,1,8,257,97,98,99,97,98,99,258],[8,4,1,8,257,97,98,99,97,98,99,258]]
    m=Net(dict(cfg,threads=1,sadl=0,mtp=0,lr=.003))
    before=m.update(rows,False)['ce']
    for i in range(360):m.update(rows)
    after=m.update(rows,False)['ce'];print('V2 overfit',before,after)
    assert after<.1
    assert ''.join(x['piece'] for x in m.generate('',2,temp=0,limit=16))=='abcabc'
m=Net.load(BASE/'hier.jepa')
print('Postos por nível', [round(spectrum(group)['rank'],3) for group in zip(*(m.probe(s,1) for s in ['A água cai do céu','O céu está azul','Gatos gostam de dormir','O gato dorme','Dois mais dois','Cálculo de área','O oceano é azul','Como choverá amanhã?']))])
print('OK')
