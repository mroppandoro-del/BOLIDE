"""Compare raw GGML CPU projection, Rust microkernels and bitwise accumulators."""
from kernel_tools import *
from gguf.quants import IQ2_XXS
from runtime import P,I
from concurrent.futures import ThreadPoolExecutor
import time,statistics,json,argparse
Z=c.c_size_t
class Init(c.Structure):
    _fields_=[('size',Z),('memory',P),('no_alloc',c.c_bool)]

class Case:
    def __init__(self,lib,weights,inputs,nthreads):
        self.base=g=c.CDLL(str(DLL/'ggml-base.dll'))
        new=bind(g,'ggml_new_tensor_2d',P,P,I,c.c_int64,c.c_int64)
        self.ctx=ctx=bind(g,'ggml_init',P,Init)(Init(weights.nbytes+inputs.nbytes+48*1024**2,None,False))
        self.cpu=bind(lib,'ggml_backend_cpu_init',P)()
        bind(lib,'ggml_backend_cpu_set_n_threads',None,P,I)(self.cpu,nthreads)
        self.compute=bind(g,'ggml_backend_graph_compute',I,P,P)
        data=bind(g,'ggml_get_data',P,P)
        rows=weights.shape[0]
        cols,n=inputs.shape
        w=new(ctx,16,n,rows)
        x=new(ctx,0,n,cols)
        for tensor,arr in ((w,weights),(x,inputs)):
            c.memmove(data(tensor),arr.ctypes.data,arr.nbytes)
        dst=bind(g,'ggml_mul_mat',P,P,P,P)(ctx,w,x)
        self.graph=bind(g,'ggml_new_graph',P,P)(ctx)
        bind(g,'ggml_build_forward_expand',None,P,P)(self.graph,dst)
        self.output=np.ctypeslib.as_array(c.cast(data(dst),c.POINTER(c.c_float)),shape=(cols,rows))
    def project(self):
        if self.compute(self.cpu,self.graph):raise RuntimeError('Failed projection')
    def close(self):
        bind(self.base,'ggml_backend_free',None,P)(self.cpu)
        bind(self.base,'ggml_free',None,P)(self.ctx)

def q8(fn,x):
    cols,n=x.shape
    q=np.zeros((cols,n//256,292),np.uint8)
    quant=c.CFUNCTYPE(None,P,P,c.c_int64)(fn(15).contents.from_float)
    for i,row in enumerate(x):quant(row.ctypes.data,q[i].ctypes.data,n)
    return q

def test(lib,cpu,fn,w,threads,cols,rounds,seed,choices):
    rows,n=w.shape[0],w.shape[1]//66*256
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(cols,n)).astype(np.float32)
    q=q8(fn,x)
    act=[q,q.transpose(1,0,2).copy().transpose(1,0,2)]
    bias=q.copy()
    bias[:,:,4:260]^=128
    act.extend([bias,bias.transpose(1,0,2).copy().transpose(1,0,2)])
    case=Case(cpu,w,x,threads)
    out=np.empty_like(case.output)
    case.project()
    ref=case.output.copy()
    op=lib.batch_rows
    def worker(mode,k):
        lo,hi=rows*k//threads,rows*(k+1)//threads
        buf=act[mode%2+(2 if mode//2==1 else 0)]
        op(mode//2,n,hi-lo,w.ctypes.data+lo*w.strides[0],buf.ctypes.data,out.ctypes.data+4*lo,
            rows,cols,buf.strides[1],buf.strides[0])
    times={m:[] for m in choices}
    with ThreadPoolExecutor(threads) as pool:
        for i in range(rounds+1):
            for m in rng.permutation(choices).tolist():
                start=time.perf_counter()
                if m==-1:case.project()
                else:
                    for fut in [pool.submit(worker,m,k) for k in range(threads)]:fut.result()
                elapsed=(time.perf_counter()-start)*1e3
                a=case.output if m==-1 else out
                if not np.array_equal(a.view('u4'),ref.view('u4')):
                    diff=a.view('u4')!=ref.view('u4')
                    raise RuntimeError((cols,n,m,diff.sum(),np.max(np.abs(a-ref)),a[diff][:3],ref[diff][:3]))
                if i:times[m].append(elapsed)
    ms={m:round(statistics.median(v),4) for m,v in times.items()}
    print(json.dumps(dict(rows=rows,n=n,cols=cols,threads=threads,ms=ms,speed={k:round(ms[-1]/v,3) for k,v in ms.items()},
        seed=seed,rounds=rounds,bit_exact=True)),flush=True)
    case.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--cols',type=int,nargs='+',default=[2,4,7,8,12,16,32])
    p.add_argument('--max-rows',type=int,default=4096)
    p.add_argument('--seed',type=int,default=77)
    p.add_argument('--modes',type=int,nargs='+',default=[-1,0,1,2,3,4,5])
    a=p.parse_args()
    cpu,fn=load()
    lib=c.CDLL(str(TMP/'tile.dll'))
    IQ2_XXS.init_grid()
    grid=IQ2_XXS.grid.astype('i1')
    bind(lib,'setup',None,P)(grid.ctypes.data)
    bind(lib,'batch_rows',None,I,Z,Z,P,P,P,Z,Z,Z,Z)
    for w in matrices():
        for cols in a.cols:
            choices=[m for m in a.modes if cols>=8 or m<2]
            test(lib,cpu,fn,w[:a.max_rows],a.threads,cols,a.rounds,a.seed,choices)
if __name__=='__main__':main()
