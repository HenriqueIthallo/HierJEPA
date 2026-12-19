"""Offline integration checks. Uses google-colab-cli 0.8.1 with a fake account."""
import os, tempfile, unittest, shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from colab_cli.common import State
from colab_cli.client import ListedAssignment
from colab_cli.state import StateStore
from active_gpu import resolve
class Tests(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.home=Path(td.name)
        self.state=State()
        self.state._store=StateStore(str(self.home/'sessions.json'))
        self.rows=[]
        self.state._client=SimpleNamespace(list_assignments=lambda:self.rows)
    def gpu(self,key):
        return ListedAssignment(accelerator='A100',endpoint=key,variant=1,machineShape=1,
            runtimeProxyInfo=dict(url='https://example.invalid/',token='fixture',tokenExpiresInSeconds=600))
    def test_selection(self):
        def request():return resolve(self.state,'alias','A100')
        self.assertEqual(request()[0],2)
        self.rows.extend([self.gpu('a'),self.gpu('b')])
        self.assertEqual(request()[0],3)
        self.assertFalse(self.state.store.list())
        self.rows.pop()
        code,info=request()
        self.assertEqual(code,0)
        self.assertEqual(self.state.sync_sessions()[0]['alias'].endpoint,'a')
        self.assertEqual(resolve(self.state,'another','A100')[1]['session'],'alias')
        self.assertEqual(len(self.state.store.list()),1)
        row=self.state.store.get('alias')
        row.running='job'
        self.state.store.add(row)
        self.assertEqual(request()[0],6)
        self.rows[:]=[self.gpu('b')]
        self.assertEqual(resolve(self.state,'alias','A100',info['fingerprint'])[0],5)
    def test_resume_failed_new(self):
        with patch.dict(os.environ,HJ5_DATA=str(self.home)):
            import engine as e
        paths=patch.multiple(e,jobs=self.home/'runs',models=self.home/'models',current={})
        paths.start();self.addCleanup(paths.stop)
        e.jobs.mkdir(exist_ok=True);e.models.mkdir(exist_ok=True)
        folder=e.jobs/'sample'
        folder.mkdir()
        e.current=dict(id='sample',step=0,saved=0,session='unused',points=[],error='Falha no Colab em new.',
            cfg=dict(mode='cloud',drive=True,pt550=True,dataset='PT550',steps=1,gpu='A100'))
        called=[]
        def record(*args,**kw):called.append(args[0])
        def pull(path):
            shutil.copyfile(e.pilot,path/'modelo.hj5')
            e.update(saved=10,cfg=dict(e.current['cfg'],steps=20))
        def run(cmd,**kw):
            return SimpleNamespace(returncode=0,stdout='HJ_SESSION {"session":"mine","fingerprint":"id"}')
        with patch.object(e,'cli',record),patch.object(e,'listen',lambda cmd,folder:called.append(cmd[1])),patch.object(e,'pull',pull),patch.object(e.shutil,'which',return_value='colab'),patch.object(e.subprocess,'run',run),patch.object(e.threading,'Thread',side_effect=lambda target,args,daemon:SimpleNamespace(start=lambda:target(*args))):
            e.action(dict(op='attach',confirmed=True))
            self.assertEqual(called,['drivemount','upload','exec'],e.current)
            self.assertFalse(e.current['finished'])
            self.assertTrue(e.current['linked'])
            e.current['cfg']['steps']=10
            with patch.object(e,'pull',lambda folder:None):e.action(dict(op='pull'))
            self.assertTrue(e.current['finished'])
            self.assertFalse(e.current['reserved'])
            self.assertNotIn('stop',called)
if __name__=='__main__':unittest.main()
