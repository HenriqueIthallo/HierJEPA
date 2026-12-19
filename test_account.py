import unittest,io
from types import SimpleNamespace
from account import Account,google

class Login(unittest.TestCase):
    def test_google(self):
        self.assertTrue(google('https://accounts.google.com/o/oauth2/auth',False))
        for url in ['https://accounts.google.com.example.com','http://accounts.google.com','https://accounts.google.com@other.example']:
            self.assertFalse(google(url,True))
    def test_submission(self):
        a=Account()
        a.proc=SimpleNamespace(stdin=io.StringIO())
        self.assertRaises(ValueError,a.request,'submit','unexpected')
        a.state='code'
        self.assertRaises(ValueError,a.request,'submit','two\nlines')
        a.request('submit','fixture')
        self.assertEqual(a.proc.stdin.getvalue(),'fixture\n')
        self.assertNotIn('fixture',str(a.snapshot()))
        self.assertRaises(ValueError,a.request,'submit','duplicate')
    def test_drive(self):
        a=Account()
        a.proc=SimpleNamespace(stdin=io.StringIO())
        a.state='drive'
        a.request('submit')
        self.assertEqual(a.proc.stdin.getvalue(),'\n')
        self.assertRaises(ValueError,a.request,'logout',busy=True)
