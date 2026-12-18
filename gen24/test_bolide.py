import tempfile,unittest
from pathlib import Path
from bolide import choose,Aligned
from discovery import parts

class Fake:
    batch=4
    def __init__(self):self.history=[]
    def rewind(self,n):del self.history[n:]
    def eval(self,ids):
        self.history.extend(ids)
        return [len(self.history)]

class Tests(unittest.TestCase):
    def test_shards(self):
        with tempfile.TemporaryDirectory() as folder:
            a,b=[Path(folder)/f'a-{i:05d}-of-00002.gguf' for i in (1,2)]
            b.touch()
            with self.assertRaises(FileNotFoundError):parts(b)
            a.touch()
            self.assertEqual(parts(b),[a,b])
    def test_no_generated_prefix(self):
        m=Aligned(Fake())
        self.assertEqual(m.align(list(range(6))),(6,0))
        m.eval([6,7,8])
        self.assertEqual(m.align(list(range(10))),(10,4))
        self.assertEqual(m.align(list(range(8))),(8,4))
        self.assertEqual(m.align([0,1,2,7,8,9]),(6,0))
    def test_invalidate(self):
        m=Aligned(Fake())
        m.align(list(range(9)))
        m.rewind(0)
        self.assertEqual(m.align(list(range(9))),(9,0))
    def test_selection(self):
        good=dict(match=True,wall_s=8,first_s=3,decode_s=5)
        base=dict(match=True,wall_s=10,first_s=4,decode_s=6)
        for bad in [dict(good,match=False),dict(good,first_s=5),dict(good,decode_s=7),dict(good,wall_s=9.8)]:
            self.assertEqual(choose({6:[base],8:[bad]},6),6)
        self.assertEqual(choose({6:[base],8:[good]},6),8)
if __name__=='__main__':unittest.main()
