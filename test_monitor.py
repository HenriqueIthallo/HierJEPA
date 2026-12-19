"""Offline checks for status and filtered progress events."""
import os, tempfile, unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

class Monitor(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        with patch.dict(os.environ,HJ5_DATA=td.name):
            import engine as e
        self.e=e
        patcher=patch.multiple(e,jobs=Path(td.name),current=dict(id='test',step=0,points=[],cfg=dict(mode='cloud',steps=1)))
        patcher.start();self.addCleanup(patcher.stop)
        (e.jobs/'test').mkdir()
    def test_lifecycle(self):
        e=self.e
        e.receive('HJ_STAGE {"phase":"Tokenizando treino","done":12000,"total":555500}')
        self.assertEqual(e.current['prep']['done'],12000)
        self.assertEqual(e.current['step'],0)
        e.receive('HJ_PULSE')
        self.assertEqual(len(e.current['events']),1)
        e.receive('GOAL 100')
        e.receive('METRIC {"ce":1.2,"step":3,"speed":14000,"jepa":0.5}')
        self.assertIsNone(e.current['prep'])
        self.assertEqual(e.current['phase'],'Treinando')
        e.receive('SAVED 3')
        e.receive('CATEGORIES {"texto":1.3}')
        e.receive('VAL 1.3')
        self.assertEqual(e.current['points'][-1]['val'],1.3)
        self.assertEqual(e.current['valStep'],3)
        self.assertEqual(e.readjob(e.jobs/'test')['cfg']['steps'],100)
        self.assertTrue(e.receive('RuntimeError: CUDA out of memory'))
        e.receive('unrelated line with private text')
        self.assertNotIn('private text',str(e.current))
    def test_open(self):
        e=self.e
        e.current.update(reserved=True,session='local')
        url='https://colab.research.google.com/notebooks/empty.ipynb?dbu=example'
        with patch.object(e.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=url)):
            self.assertEqual(e.colab_url()['url'],url)
        self.assertNotIn(url,str(e.current))
        with patch.object(e.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout='https://example.org')):
            self.assertRaises(ValueError,e.colab_url)
if __name__=='__main__':unittest.main()
