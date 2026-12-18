"""Offline beta 4 validation. Pass a prepared V4 small cache. No CLI, login or Drive."""
from pathlib import Path
import hashlib,json,os,subprocess,sys,tempfile,time,unittest
from unittest.mock import patch
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'v4'),str(root)]
import torch
from model import Model
import performance as perf
from train import train,restore
from v4.monitor import Monitor
cache=Path(sys.argv.pop(1)).resolve() if __name__=='__main__' and len(sys.argv)>1 else None
torch.set_num_threads(2)

class Beta4(unittest.TestCase):
    def test_precision_and_memory(self):
        self.assertEqual(perf.precision('cpu','auto'),torch.float32)
        with patch('torch.cuda.get_device_capability',return_value=(7,5)):
            self.assertEqual(perf.precision('cuda','auto'),torch.float16)
        self.assertEqual(perf.initial_micro(16,512,1856,14*2**30),16)
        self.assertLess(perf.initial_micro(16,512,1856,2**30),16)
        for i in (0,45000,100000):
            b,t=perf.shape(i,122071,8192)
            self.assertEqual(b*t,8192)

    def test_partitioned_gradient(self):
        torch.manual_seed(123)
        net=Model(64)
        x=torch.randint(0,1024,(4,256));y=x.roll(-1,1)
        y[0,:240]=-1;y[1,:100]=-1
        scaler=torch.amp.GradScaler('cuda',enabled=False)
        def get(n):
            net.zero_grad(set_to_none=True)
            vals=perf.backward(net,x,y,.08,n,torch.float32,scaler)
            return torch.stack(vals),torch.cat([p.grad.flatten() for p in net.parameters()])
        a,b=get(4)
        for n in (1,2):
            u,v=get(n)
            torch.testing.assert_close(a,u,atol=2e-6,rtol=1e-5)
            torch.testing.assert_close(b,v,atol=1e-6,rtol=1e-4)

    @unittest.skipUnless(cache,'Supply cache')
    def test_remote_pause_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,JEPA_HOME='',CUDA_VISIBLE_DEVICES=''):
            os.environ['JEPA_HOME']=tmp
            from v4 import bridge
            dest=Path(tmp)/'hjtest'
            dest.mkdir()
            (dest/'dataset').symlink_to(cache,target_is_directory=True)
            bridge.pack(dest.with_suffix('.zip'))
            tag='abc012'
            job=dict(profile='teste',drive=False,goal=26,large=False,pending=tag,tuning={'interval':.3})
            def script(chunk):
                return bridge.block_script(str(dest),dest.name,job,chunk).replace('assert torch.cuda.is_available(), "GPU indisponível"; ','')
            live=dest/f'live-{tag}.json'
            # No listener connected. Read only the persisted remote journal.
            with subprocess.Popen([sys.executable,'-u','-c',script(1)],stdout=subprocess.DEVNULL) as proc:
                deadline=time.monotonic()+90
                while time.monotonic()<deadline and proc.poll() is None:
                    if live.exists() and any(r['kind']=='salvo' for r in json.loads(live.read_bytes())['events']):
                        (dest/f'pause-{tag}').write_text(tag)
                        break
                    time.sleep(.02)
                self.assertEqual(proc.wait(timeout=90),0)
            data=json.loads(live.read_bytes())
            self.assertEqual(data['state'],'finished')
            step=data['result']['step']
            self.assertTrue(0<step<26)
            self.assertGreaterEqual(len(list((dest/'job').glob('s*.ok'))),2)
            mon=Monitor(tmp)
            with patch.object(bridge,'snapshot_remote',return_value=data),patch.object(bridge,'monitor',mon),patch.object(bridge,'update'):
                sha,result=bridge.recover('local',str(dest),tag)
                count=len(mon.events)
                bridge.recover('local',str(dest),tag)
                self.assertEqual(len(mon.events),count)
                self.assertEqual(mon.meta['saved'],step)
                self.assertEqual(sha,hashlib.sha256((dest/'mobile.hj4').read_bytes()).hexdigest())
            job.update(pending='def123',confirmed=step,tuning={'interval':300})
            subprocess.run([sys.executable,'-u','-c',script(2)],stdout=subprocess.DEVNULL,timeout=90,check=True)
            self.assertEqual(restore(dest/'job','cpu')['step'],26)
            self.assertEqual(json.loads((dest/'live-def123.json').read_bytes())['state'],'finished')

    @unittest.skipUnless(cache,'Supply cache')
    def test_resume_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,'Checkpoint ausente'):
                train(Path(tmp),cache,goal=5,min_step=4)
            self.assertFalse(list(Path(tmp).glob('*.pt')))

if __name__=='__main__':unittest.main(verbosity=2)
