"""Lossless indexed storage for a single GGUF, SafeTensors or arbitrary local file."""
import argparse,ctypes as c,hashlib,json,os,struct,sys,time
from pathlib import Path
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from collections import deque,defaultdict
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.deps'))
LIB=ROOT/'.deps/g25'/('frame.dll' if os.name=='nt' else 'libframe.dylib' if sys.platform=='darwin' else 'libframe.so')
HEADER=struct.Struct('<8sQQ32s')
ENTRY=struct.Struct('<BII16s')
MAGIC=b'B25ANS01'
MAX=8<<20
RAW=255
BYTES={0:1,1:66,2:66,3:144,4:34,5:2,6:18,7:84,8:176,9:210}
FORMATS={'IQ2_XXS':1,'Q4_K':3,'Q8_0':4,'BF16':5,'Q4_0':6,'Q2_K':7,'Q5_K':8,'Q6_K':9}
def checked(ok,msg):
    if not ok:raise ValueError(msg)

class Codec:
    def __init__(self):
        lib=c.CDLL(str(LIB))
        self.encode=lib.b_encode
        self.decode=lib.b_decode
        self.encode.argtypes=self.decode.argtypes=[c.c_ubyte,c.c_char_p,c.c_size_t,c.c_void_p,c.c_size_t]
        self.encode.restype=c.c_ssize_t
        self.decode.restype=c.c_int
    def pack(self,kind,plain):
        out=c.create_string_buffer(len(plain))
        size=self.encode(kind,plain,len(plain),out,len(out))
        if size<0:raise ValueError('Invalid input block')
        if not size:return RAW,plain
        return kind,out.raw[:size]
    def unpack(self,kind,packed,n):
        checked(1<=n<=MAX and 1<=len(packed)<=n,'Bad frame size')
        if kind==RAW:
            checked(len(packed)==n,'Truncated raw frame')
            return packed
        checked(kind in BYTES and n%BYTES[kind]==0,'Bad frame layout')
        out=c.create_string_buffer(n)
        if self.decode(kind,packed,len(packed),out,n):raise ValueError('Malformed entropy payload')
        return out.raw

def layout(path):
    entries=[]
    size=path.stat().st_size
    if path.suffix.lower()=='.gguf':
        from gguf import GGUFReader
        r=GGUFReader(str(path),'r')
        entries=[(int(t.data_offset),int(t.n_bytes),t.tensor_type.name) for t in r.tensors]
    elif path.suffix.lower()=='.safetensors':
        with path.open('rb') as f:
            length=struct.unpack('<Q',f.read(8))[0]
            checked(0<length<=min(size-8,100_000_000),'Invalid SafeTensors header')
            tensors=json.loads(f.read(length))
            for k,t in tensors.items():
                if k=='__metadata__':continue
                lo,hi=t['data_offsets']
                entries.append((8+length+lo,hi-lo,t['dtype']))
    spans=[]
    def add(off,n,kind):
        if not n:return
        if spans and spans[-1][2]==kind:
            a,b,_=spans[-1]
            spans[-1]=(a,b+n,kind)
        else:spans.append((off,n,kind))
    pos=0
    for off,n,kind in sorted(entries):
        checked(pos<=off and 0<=n<=size-off,'Invalid tensor interval')
        add(pos,off-pos,'OTHER')
        checked(n%BYTES[FORMATS.get(kind,0)]==0,'Invalid tensor size')
        add(off,n,kind)
        pos=off+n
    add(pos,size-pos,'OTHER')
    return spans

def blocks(path,limit,independent=False):
    result=[]
    for off,n,fmt in layout(path):
        kind=FORMATS.get(fmt,0)
        if independent and kind==1:kind=2
        step=limit-limit%BYTES[kind]
        if step<1:raise ValueError('Block size too small')
        result.extend((off+i,min(step,n-i),fmt,kind) for i in range(0,n,step))
    return result

def parallel(tasks,work,jobs):
    # Limit outstanding raw and compressed data irrespective of model size.
    queue=deque()
    with ThreadPoolExecutor(jobs) as pool:
        for item in tasks:
            queue.append(pool.submit(work,*item))
            if len(queue)>=jobs*2:yield queue.popleft().result()
        while queue:yield queue.popleft().result()

@contextmanager
def output(path):
    if path is None:
        yield None
        return
    with path.open('xb') as f:
        try:yield f
        except BaseException:
            f.close()
            path.unlink(missing_ok=True)
            raise

def encode(path,dest=None,jobs=2,block_size=4<<20,independent=False,baseline=False):
    start=time.perf_counter()
    checked(0<block_size<=MAX and 1<=jobs<=16,'Invalid limits')
    codec=Codec()
    if baseline:import zstandard
    size=path.stat().st_size
    grid=blocks(path,block_size,independent)
    def work(plain,kind):
        begin=time.perf_counter()
        tag,payload=codec.pack(kind,plain)
        mid=time.perf_counter()
        recovered=codec.unpack(tag,payload,len(plain))
        end=time.perf_counter()
        if recovered!=plain:raise RuntimeError('Frame comparison failed')
        digest=hashlib.sha256(plain).digest()[:16]
        zsize=len(zstandard.ZstdCompressor(level=3).compress(plain)) if baseline else 0
        return ENTRY.pack(tag,len(plain),len(payload),digest),payload,mid-begin,end-mid,zsize
    h=hashlib.sha256()
    summary=defaultdict(lambda:dict(frames=0,plain=0,stored=0,raw_frames=0))
    meta=HEADER.size+ENTRY.size*len(grid)
    stored=meta
    zbytes=meta
    enc=dec=0.
    with path.open('rb') as src,output(dest) as dst:
        def tasks():
            for off,n,fmt,kind in grid:
                checked(src.tell()==off,'Noncontiguous layout')
                data=src.read(n)
                checked(len(data)==n,'Input changed')
                h.update(data)
                yield data,kind
        if dst:dst.seek(meta)
        entries=[]
        for (off,n,fmt,kind),result in zip(grid,parallel(tasks(),work,jobs)):
            record,payload,elapsed,recovery,zsize=result
            if dst:dst.write(payload)
            entries.append(record)
            stored+=len(payload)
            zbytes+=zsize
            enc+=elapsed
            dec+=recovery
            s=summary[fmt]
            s['frames']+=1
            s['plain']+=n
            s['stored']+=ENTRY.size+len(payload)
            s['raw_frames']+=int(record[0]==RAW)
        checked(src.tell()==size and len(entries)==len(grid) and not src.read(1),'Input size changed')
        if dst:
            dst.seek(0)
            dst.write(HEADER.pack(MAGIC,size,len(entries),h.digest()))
            dst.writelines(entries)
    if dest:checked(dest.stat().st_size==stored,'Archive length mismatch')
    return dict(file=path.name,bytes=size,stored_bytes=stored,index_and_header=meta,frames=len(grid),
        reduction=1-stored/size if size else None,zstd3_framed_bytes=zbytes if baseline else None,
        sha256=h.hexdigest(),byte_exact=True,written=dest is not None,independent=independent,
        jobs=jobs,block_size=block_size,wall_s=time.perf_counter()-start,
        sum_encode_s=enc,sum_decode_s=dec,formats=summary)

class Archive:
    def __init__(self,path):
        self.codec=Codec()
        self.path=path
        self.entries=[]
        with path.open('rb') as f:
            total=path.stat().st_size
            magic,self.size,count,self.digest=HEADER.unpack(f.read(HEADER.size))
            pos=HEADER.size+count*ENTRY.size
            checked(magic==MAGIC and pos<=total and count<=2_000_000,'Invalid archive')
            original=0
            for _ in range(count):
                tag,n,m,digest=ENTRY.unpack(f.read(ENTRY.size))
                checked(0<m<=n<=MAX and pos+m<=total,'Invalid block lengths')
                self.entries.append((pos,m,tag,n,digest))
                pos+=m
                original+=n
            checked(pos==total and original==self.size,'Archive bounds mismatch')
    def block(self,index):
        pos,m,tag,n,digest=self.entries[index]
        with self.path.open('rb') as f:
            f.seek(pos)
            return self._restore(f.read(m),tag,n,digest)
    def _restore(self,payload,tag,n,digest):
        chunk=self.codec.unpack(tag,payload,n)
        checked(hashlib.sha256(chunk).digest()[:16]==digest,'Corrupt block')
        return chunk
    def restore(self,dest=None,jobs=2):
        checked(1<=jobs<=16,'Invalid worker count')
        begin=time.perf_counter()
        h=hashlib.sha256()
        with self.path.open('rb') as f,output(dest) as dst:
            f.seek(HEADER.size+len(self.entries)*ENTRY.size)
            def tasks():
                for pos,m,tag,n,digest in self.entries:
                    yield f.read(m),tag,n,digest
            for chunk in parallel(tasks(),self._restore,jobs):
                h.update(chunk)
                if dst:dst.write(chunk)
            checked(h.digest()==self.digest,'Whole-file SHA mismatch')
        return dict(sha256=h.hexdigest(),bytes=self.size,byte_exact=True,wall_s=time.perf_counter()-begin)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['measure','pack','verify','restore'])
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path,nargs='?')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--mib',type=int,choices=range(1,9),default=4)
    p.add_argument('--independent',action='store_true')
    p.add_argument('--zstd',action='store_true')
    a=p.parse_args()
    if bool(a.output)!=(a.mode in ('pack','restore')):p.error('Only pack and restore require an output path')
    if a.mode in ('measure','pack'):
        r=encode(a.input,a.output,a.jobs,a.mib<<20,a.independent,a.zstd)
    else:r=Archive(a.input).restore(a.output,a.jobs)
    print(json.dumps(r))
if __name__=='__main__':main()
