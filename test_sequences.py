from pathlib import Path
from tempfile import TemporaryDirectory
from prepare import encode,prepare,tok
from sequences import Sequences
from hj5 import Model
import numpy as np,torch,json
torch.set_num_threads(2)
def example(i):
    return dict(messages=[dict(role=('user','assistant')[j%2],content=t) for j,t in enumerate([f'Olá {i}','Olá!','Qual o número?',str(i)])])
ids,labels,_=encode(example(7))
assert [v for v in labels if v!=-1]==tok.encode('Olá!')+[258]+tok.encode('7')+[258]
assert ids.count(261)==ids.count(262)==2
with TemporaryDirectory() as tmp:
    root=Path(tmp)
    for i,split in enumerate(['train','dev']):
        (root/(split+'.jsonl')).write_text('\n'.join(map(json.dumps,[example(i),dict(text='Texto '+str(i)+' abcd'*100),dict(example(i+2),category='matematica')])))
    prepare(root,root/'c');meta=json.loads((root/'c/index.json').read_text())
    a=np.memmap(root/'c/train.bin',mode='r',dtype='<i2').reshape(-1,2)
    obj=Sequences(root/'c','train',a,meta)
    for t in [16,32,512]:
        obj.schedule(t,256,0);hits=np.zeros(len(a),int)
        for i in range(len(obj.batches)):
            x,y,_,kind=obj.batch(t,256,i,'cpu')
            assert (x==257).sum(1).max()<=1
            assert (y[x==256]==-1).all()
            _,g,idx=obj.batches[i]
            for j in idx:
                lo,hi,cut=g[j];hits[cut:hi]+=1
                assert not (a[lo+1:hi,0]==257).any()
        assert np.all(hits[a[:,1]!=-1]==1)
    m=Model().eval();a=torch.tensor([ids],dtype=torch.long)
    b=torch.nn.functional.pad(a,(0,40),value=256)
    torch.testing.assert_close(m.encode(a),m.encode(b)[:,:a.size(1)],atol=1e-5,rtol=1e-4)
print('OK: papéis, isolamento, cobertura por época, padding e causalidade')
