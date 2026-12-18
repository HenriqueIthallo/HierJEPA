"""Offline tests with google-colab-cli 0.8.1. No Google credentials."""
import sys,unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from colab_cli.client import ListedAssignment
from colab_cli.state import StateStore
from colab_cli.common import State
from v4.link_cli import bind

class Link(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.state=State()
        self.state._store=StateStore(str(Path(temp.name)/'sessions.json'))
        self.rows=[]
        self.state._client=SimpleNamespace(list_assignments=lambda:self.rows)
    def gpu(self,key):
        return ListedAssignment(accelerator='A100',endpoint=key,variant=1,machineShape=1,
            runtimeProxyInfo=dict(url='https://example.invalid/',token='fixture',tokenExpiresInSeconds=600))
    def test_missing(self):
        self.rows.append(self.gpu('x'))
        self.assertEqual(bind(self.state,'sample','L4'),2)
    def test_ambiguous(self):
        self.rows.extend([self.gpu('x'),self.gpu('y')])
        self.assertEqual(bind(self.state,'sample','A100'),3)
        self.assertFalse(self.state.store.list())
    def test_bound(self):
        self.rows.append(self.gpu('x'))
        self.assertEqual(bind(self.state,'sample','A100'),0)
        sessions,_=self.state.sync_sessions()
        self.assertEqual(sessions['sample'].endpoint,'x')
        self.assertEqual(sessions['sample'].machine_shape,'HIGH_RAM')
        self.assertEqual(bind(self.state,'sample2','A100'),2)
        self.state.store.remove('sample')
        self.assertFalse(self.state.store.list())
if __name__=='__main__':unittest.main()
