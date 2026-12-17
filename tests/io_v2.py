import os,tempfile,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
with tempfile.TemporaryDirectory() as path:
    os.environ['JEPA_HOME']=path
    from importar import *
    import server
    for src in ['txt','json','jsonl']:
        p=Path(path)/('dados.'+src)
        rows=[dict(input='pergunta '+str(i%12),output='resposta '+str(i)) for i in range(20)]
        data={'txt':'\n'.join(x['input'] for x in rows),'json':json.dumps(rows),'jsonl':'\n'.join(map(json.dumps,rows))}[src]
        p.write_text(data)
        assert ingest(str(p))['rows']==[10,1,1]
        assert server.import_data(p.read_bytes(),p.name,'instruction' if src!='txt' else 'text')['rows']==[10,1,1]
    print('TXT JSON JSONL OK')
    prepare_chat()
    server.begin()
    server.net.fingerprint=None
    for name in ['Nano','Micro']:
        d,L,v=PRESETS[name]
        m=Net(dict(d=d,m=d,L=L,z=d//2,hop=4,span=16,sadl=.01,mode='dialog',dataset='chat',T=16,batch=2,K=1),server.net.tok)
        tr=Split(fileset('chat')[0],m.tok,'chat')
        print(name,m.n,m.run(tr)['loss'])
        tr.close();m.close()
    key=server.unique();dest=server.pathof(key)
    server.net.save(dest);server.net.save(dest)
    dest.write_bytes(b'bad')
    server.loadmodel(key)
    assert server.net.step==1000
    print('recuperação OK')
