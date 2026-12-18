import json,tempfile,unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from launch import read_certificate,Accelerator
from certify import judge,load_measurement
from decode import generate
from forecast import Forecast
from test_decode import Fake

class Window:
    def __init__(self):self.live=False
    @contextmanager
    def propose(self,m,ids):
        assert not self.live and 2<=len(ids)<=7
        self.live=True
        pos=len(m.history)
        m.eval(ids)
        m.rewind(pos)
        self.width=len(ids)
        try:yield self
        finally:self.live=False
    def column(self,i):
        assert self.live and 0<=i<self.width

class DifferentBatch(Fake):
    def eval(self,ids,all_rows=False):
        rows=super().eval(ids,all_rows)
        if len(ids)>1:
            for row in rows:row[:]=row[::-1]
        return rows

class Tests(unittest.TestCase):
    def test_never_commit_a_batched_logit(self):
        for width in (1,2,3,4,5,6):
            for n in (1,2,3,4,5,7,8,11,13,21):
                for mode in ('draft','lookup','guarded'):
                    m=DifferentBatch()
                    bank=Window()
                    prompt=[0,1,2,3,4,5,6,0,1,2,3]
                    ref=generate(DifferentBatch(),prompt,n,raw=True)
                    tokens=[]
                    r=generate(m,prompt,n,mode,Fake(),depth=width,raw=True,emit=tokens.append,
                               verifier=bank,policy=Forecast())
                    self.assertFalse(bank.live)
                    self.assertEqual(tokens,ref['tokens'])
                    self.assertEqual(r['sha'],ref['sha'])
                    self.assertEqual(m.history,prompt+ref['tokens'][:-1])
    def test_early_end(self):
        m=DifferentBatch()
        v=Window()
        r=generate(m,[2],12,'draft',Fake(),depth=6,verifier=v)
        self.assertEqual(r['tokens'],[3,4,5,6])
        self.assertEqual(m.history,[2,3,4,5])
        self.assertFalse(v.live)
    def test_limits(self):
        for mode,depth in [('joint',2),('draft',7),('guarded',3)]:
            with self.assertRaises(ValueError):
                generate(Fake(),[1],10,mode,Fake(),depth=depth,verifier=Window())
    def test_abandon(self):
        p=Forecast()
        p.observe('single',0,0,1.)
        p.observe('draft',3,0,2.)
        self.assertGreater(p.cooldown,0)
        self.assertEqual(p.propose([0,1],3,Fake())[1],[])
    def test_report_gate(self):
        r=dict(tokens=[1,2],sha='a'*64,raw=True,prompt_tokens=2,eog=False,wall_s=6,first_s=2,decode_s=4,peak=10)
        a=dict(r,wall_s=4,first_s=1,decode_s=3)
        self.assertTrue(judge({1:r},{1:a}))
        for change in (dict(sha='b'*64),dict(tokens=[1,3]),dict(prompt_tokens=3)):
            with self.assertRaises(ValueError):judge({1:r},{1:dict(a,**change)})
        for change in (dict(first_s=3),dict(wall_s=5.99),dict(decode_s=4)):
            self.assertFalse(judge({1:r},{1:dict(a,**change)}))
    def test_incomplete_run(self):
        with tempfile.TemporaryDirectory() as path:
            f=Path(path)/'a.jsonl'
            f.write_text(json.dumps(dict(key='id',options=dict(modes=['plain'],kernel=12,chunk=48,
                         tokens=8,repeats=1,cases=['one','two']))))
            with self.assertRaises(ValueError):load_measurement(f,'id','plain')
    def test_unknown_build(self):
        with tempfile.TemporaryDirectory() as folder,patch('launch.certified_id') as name:
            name.return_value=f=Path(folder)/'sample'
            for bad in ('','{}','{"tested":10}',json.dumps(dict(key='other',threads=1,tested=4,exact=True))):
                f.write_text(bad)
                self.assertFalse(read_certificate('expected'))
            f.write_text(json.dumps(dict(key='expected',threads=1,tested=4,exact=True,rust=True)))
            self.assertTrue(read_certificate('expected')['rust'])
    def test_safe_fallback(self):
        import argparse
        p=argparse.ArgumentParser()
        x=Accelerator()
        x.options(p)
        args=p.parse_args(['--fast'])
        r=dict(engine='portable',formats={'Q4_K':2048})
        x.prepare(Path('nonexistent'),r,args)
        self.assertEqual(x.resolve(None,r,args,6,None),6)
        self.assertEqual(r['iq_path'],'standard')
        self.assertEqual(x.generation(),{})

if __name__=='__main__':unittest.main()
