import unittest,tempfile,struct,random,json
from pathlib import Path
from archive import Archive,Codec,encode,BYTES

class Tests(unittest.TestCase):
    def test_all_modes(self):
        c=Codec()
        rng=random.Random(73)
        for kind,width in BYTES.items():
            for raw in (bytes(width*8192),rng.randbytes(width*8192)):
                mode,payload=c.pack(kind,raw)
                self.assertLessEqual(len(payload),len(raw))
                self.assertEqual(c.unpack(mode,payload,len(raw)),raw)
                with self.assertRaises(ValueError):c.unpack(mode,payload[:-1],len(raw))
    def test_index(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            src,out,tmp=[folder/f for f in ('x.safetensors','image.ans','out.bin')]
            body=bytes(range(256))*1200
            header=json.dumps({'x':{'dtype':'BF16','shape':[len(body)//2],'data_offsets':[0,len(body)]}}).encode()
            data=struct.pack('<Q',len(header))+header+body
            src.write_bytes(data)
            r=encode(src,out,block_size=16384)
            self.assertEqual(r['stored_bytes'],out.stat().st_size)
            image=Archive(out)
            self.assertEqual(b''.join(image.block(i) for i in range(len(image.entries))),data)
            image.restore(tmp)
            self.assertEqual(tmp.read_bytes(),data)
            with self.assertRaises(FileExistsError):image.restore(tmp)
            self.assertEqual(tmp.read_bytes(),data)
            bad=bytearray(out.read_bytes())
            bad[-1]^=1
            out.write_bytes(bad)
            with self.assertRaises(ValueError):Archive(out).restore(folder/'invalid')
            self.assertFalse((folder/'invalid').exists())
if __name__=='__main__':unittest.main()
