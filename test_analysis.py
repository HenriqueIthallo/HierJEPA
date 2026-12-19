import tempfile,os,time
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    os.environ['HJ5_DATA']=tmp
    import analysis5 as a
    def run(mode,cancel=False):
        a.action(dict(op='start',mode=mode,count=10,trials=12,model='piloto'))
        if cancel:a.action(dict(op='cancel'))
        while a.running:time.sleep(.05)
        r=a.action(dict(op='status'))
        assert r['stage']==('Cancelado' if cancel else 'Concluído'),r
        if not cancel:assert r['total']==r['done']
        return r
    r=run('adversary')
    for x in r['rows']:print(x['label'],x['hits'],round(x['kl'],5),flush=True)
    assert r['rows'][0]['hits']==10 and r['rows'][1]['hits']==0
    assert r['worst']>=r['rows'][-5]['kl']
    assert all(x==1 or i in r['outside'] for i,x in enumerate(r['scales']))
    run('memory',True)
    m=run('memory')
    print([(x['length'],x['hits']) for x in m['rows']])
    assert [x['hits'] for x in m['rows']]==[10,10,2]
