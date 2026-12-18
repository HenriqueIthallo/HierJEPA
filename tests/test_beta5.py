"""Local CPU migration test with small text fixtures, no account required."""
import hashlib,json,os,sys,tempfile,unittest
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'v4'))
if __name__=='__main__':os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,numpy as np
from data import dialogs
from train import train,restore
from transfer import stage,mirror,digest

def fixture(cache):
    cache.mkdir(parents=True)
    meta=dict(extra=0,bpe=digest(root/'v4/bpe.json'))
    text=(root/'README.md').read_text()
    for i,k in enumerate(('train','dev')):
        tokens,labels=dialogs([k,text[i*1500:(i+1)*1500]])
        data=np.tile(np.array([tokens,labels],dtype='<i2').T,(1+25000//len(tokens),1))
        data.tofile(cache/(k+'.bin'))
        meta[k]=len(data)
        meta[k+'_sha']=digest(cache/(k+'.bin'))
    (cache/'index.json').write_text(json.dumps(meta))
    return meta

class Migration(unittest.TestCase):
    def test_transfer(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d:
            old,drive,new=[Path(d)/s for s in ('old','drive','new')]
            cache=old/'dataset'
            meta=fixture(cache)
            train(drive,cache,goal=5,seconds=.0001,chunk=1)
            self.assertEqual(restore(drive,'cpu')['step'],1)
            with self.assertRaises(ValueError):stage(old,drive,2)
            stage(old,drive,1)
            copy=drive/'cache-v5'
            mirror(copy,new,meta)
            train(drive,new,goal=5,chunk=2,min_step=1)
            cp=restore(drive,'cpu')
            self.assertEqual(cp['step'],5)
            self.assertTrue(cp['opt']['state'])
            train(old/'control',cache,goal=5,chunk=1)
            control=restore(old/'control','cpu')
            for k,w in cp['weights'].items():torch.testing.assert_close(w,control['weights'][k])
            (copy/'dev.bin').write_bytes(b'bad')
            with self.assertRaises(ValueError):mirror(copy,old/'broken',meta)
            self.assertFalse((old/'broken/index.json').exists())
if __name__=='__main__':unittest.main()
