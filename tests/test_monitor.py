"""Run with python tests/test_monitor.py [path-to-prepared-small-cache]. No Colab login."""
import hashlib,json,os,sys,subprocess,tempfile,time,unittest,re
from pathlib import Path
from unittest.mock import patch
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from v4.monitor import Monitor,stream,clean
cache=Path(sys.argv.pop(1)).resolve() if __name__=='__main__' and len(sys.argv)>1 else None

class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.d=Path(self.temp.name)
        self.mon=Monitor(self.d)

    def test_privacy(self):
        for s in ('https://example.org/testing','Bearer testing','/content/drive/MyDrive/testing',
                  'access_token=testing','api-key: testing','testing@somewhere.io','password=testing'):
            self.assertNotIn('testing',clean(s))
        self.mon.receive('EXPORT4 testing')
        self.mon.receive('STATUS4 testing')
        self.assertFalse(self.mon.events)
        self.mon.receive('HJ4 invalid')
        self.assertEqual(self.mon.events[-1]['kind'],'erro')

    def test_replay(self):
        for i in range(302):
            self.mon.receive('HJ4 '+json.dumps(dict(kind='treino',step=i,ce=1/(i+1),msg=str(i))))
        self.mon.receive('HJ4 {"kind":"validacao","step":301,"val":2.5,"msg":"val"}')
        self.mon.receive('HJ4 {"kind":"salvo","step":301,"msg":"ok"}')
        snap=Monitor(self.d).snapshot()
        self.assertEqual(len(snap['events']),200)
        self.assertEqual(len(snap['points']),240)
        self.assertEqual(snap['points'][-1]['val'],2.5)
        self.assertEqual(snap['meta']['saved'],301)
        self.mon.begin_block()
        self.assertNotIn('signal',self.mon.meta)
        self.mon.receive('HJ4 {"kind":"sinal"}')
        self.assertIn('signal',self.mon.meta)
        self.assertNotIn('stage',self.mon.meta)

    def test_stream(self):
        flag=self.d/'ack'
        def handle(line):
            self.mon.receive(line)
            if 'primeiro' in line:flag.touch()
        code="""import sys,time,pathlib
print('primeiro',flush=True)
for _ in range(60):
    if pathlib.Path(sys.argv[1]).exists():break
    time.sleep(.04)
else:sys.exit(8)
print('segundo',file=sys.stderr)
"""
        rc,tail=stream([sys.executable,'-c',code,str(flag)],handle,6)
        self.assertEqual(rc,0)
        self.assertIn('segundo',tail)
        with self.assertRaises(subprocess.TimeoutExpired):
            stream([sys.executable,'-c','import time;time.sleep(30)'],handle,.15)

    @unittest.skipUnless(cache,'Provide a V4 small cache to exercise full training and export')
    def test_trainer(self):
        with patch.dict(os.environ,JEPA_HOME=str(self.d),CUDA_VISIBLE_DEVICES=''):
            from v4 import bridge
            run=self.d/'cpu'
            run.mkdir()
            (run/'dataset').symlink_to(cache,target_is_directory=True)
            bridge.pack(run.with_suffix('.zip'))
            opts=dict(profile='teste',drive=False,goal=6,large=False)
            code=bridge.block_script(str(run),'cpu',opts,1)
            # This offline test intentionally bypasses only the remote GPU requirement.
            code=code.replace('assert torch.cuda.is_available(), "GPU indisponível"; ','')
            rc,out=stream([sys.executable,'-u','-c',code],self.mon.receive,120)
            self.assertEqual(rc,0,out)
            self.assertEqual(self.mon.meta['saved'],6)
            self.assertIn('Checkpoint conferido',(run/'atividade.log').read_text())
            self.assertEqual(self.mon.points[0]['step'],1)
            self.assertIn('val',self.mon.points[-1])
            self.assertEqual(hashlib.sha256((run/'mobile.hj4').read_bytes()).hexdigest(),
                             re.search('EXPORT4 ([a-f0-9]{64})',out)[1])
            result=json.loads(re.search(r'STATUS4 (\{.*\})',out)[1])
            self.assertEqual(result['step'],6)

if __name__=='__main__':unittest.main(verbosity=2)
