import unittest, json
from unittest.mock import patch
from pathlib import Path
import numpy as np
from decode import generate,lookup
from placement import plan,MiB

class Fake:
    context=512
    batch=64
    vocab=None
    def __init__(self):self.history=[]
    def encode(self,prompt,raw):return list(prompt)
    def eog(self,v,t):return t==6
    def text(self,ids):return str(ids)
    def rewind(self,n):del self.history[n:]
    def align(self,h):
        self.history=h[:-1]
        return self.eval(h[-1:])[0],0
    def eval(self,ids,all_rows=False):
        rows=[]
        for i in ids:
            self.history.append(i)
            rows.append(np.eye(7,dtype=np.float32)[(i+1)%7])
        return rows
    def propose(self,h,k):return [(h[-1]+min(j+1,2))%7 for j in range(k)]

class Tests(unittest.TestCase):
    def test_mismatch(self):
        for n in range(1,27):
            ref=generate(Fake(),[0],n,raw=True)
            for mode in ['auto','lookup','draft','adaptive','joint']:
                m=Fake()
                r=generate(m,[0],n,mode,Fake(),raw=True)
                self.assertEqual(ref['sha'],r['sha'])
                self.assertEqual(m.history,[0]+ref['tokens'][:-1])
    def test_joint_eog(self):
        r=generate(Fake(),[3,4,5],8,'joint',Fake(),depth=7)
        self.assertEqual(r['tokens'],[6])
        self.assertEqual(r['initial_count'],1)
    def test_eog(self):
        self.assertEqual(generate(Fake(),[3],20,'draft',Fake())['tokens'],[4,5,6])
    def test_profile(self):
        from tuning import select
        path=Path(__file__).parent/'results/calibrate70.jsonl'
        meta=json.loads(path.read_text().splitlines()[0])
        model=Path(meta['model'])
        self.assertEqual(select(path,model,meta,1024),6)
        self.assertEqual(select(path,model,dict(meta,planned_layers=0),512),6)
    def test_cost(self):
        from controller import Controller
        c=Controller(5)
        self.assertEqual(c.choose(6),0)
        c.observe('single',0,0,1.)
        c.observe('draft',2,2,1.5)
        self.assertEqual(c.choose(6),3)
        c.observe('draft',3,3,6.)
        self.assertEqual(c.choose(6),0)
    def test_lookup(self):
        self.assertEqual(lookup([1,2,3,4,5,6,1,2,3,4],2),[5,6])
    @patch('placement.memory',return_value=(3900*MiB,4096*MiB,20000*MiB))
    def test_plan(self,_):
        info=json.loads((Path(__file__).parent/'results/layout.json').read_text())
        for ctx in [512,2048,4096]:
            p=plan(info,ctx,3000)
            self.assertLessEqual(p['layer_weights_and_kv'],3000*MiB)
            self.assertEqual(p['host_weight_bytes']+p['layer_weight_bytes'],19097390048)
            self.assertEqual(p['layer_weights_and_kv']-p['layer_weight_bytes']+p['host_kv'],4096*80*ctx)
if __name__=='__main__':unittest.main()
