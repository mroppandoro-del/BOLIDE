"""Paired hot-loop comparison using actual quantized matrices from a local GGUF."""
from kernel_tools import *
from gguf.quants import IQ2_XXS
from concurrent.futures import ThreadPoolExecutor
import time,statistics,json,argparse
P,I,Z=c.c_void_p,c.c_int,c.c_size_t

def evaluate(matrix,n,lib,base,quant,modes,nthreads,rounds,seed,weights=None):
    rng=np.random.default_rng(seed)
    rows=matrix.shape[0]
    x=rng.normal(size=n).astype('f')
    q=np.empty(n//256*292,np.uint8)
    quant(x.ctypes.data,q.ctypes.data,n)
    ref=np.empty(rows,np.float32)
    y=np.empty_like(ref)
    run=lib.bench_rows
    def worker(mode,out,k):
        lo,hi=rows*k//nthreads,rows*(k+1)//nthreads
        run(mode,base,n,hi-lo,matrix.ctypes.data+lo*matrix.strides[0],q.ctypes.data,out.ctypes.data+lo*4)
    with ThreadPoolExecutor(nthreads) as pool:
        def call(mode,out):
            t=time.perf_counter_ns()
            for f in [pool.submit(worker,mode,out,k) for k in range(nthreads)]:f.result()
            return (time.perf_counter_ns()-t)*1e-6
        call(0,ref)
        assert np.isfinite(ref).all() and np.any(ref)
        times={m:[] for m in modes}
        for i in range(rounds+1):
            for mode in rng.permutation(modes).tolist():
                ms=call(mode,y)
                if not np.array_equal(y.view('u4'),ref.view('u4')):
                    diff=np.nonzero(y.view('u4')!=ref.view('u4'))[0]
                    raise ValueError((n,mode,len(diff),y[diff[:4]],ref[diff[:4]]))
                if i:times[mode].append(ms)
        med={m:round(statistics.median(a),4) for m,a in times.items()}
        print(json.dumps(dict(rows=rows,n=n,threads=nthreads,ms=med,speed={m:round(med[0]/t,3) for m,t in med.items()},
            GBps={m:round(matrix.nbytes/1e6/t,2) for m,t in med.items()},rounds=rounds,seed=seed,bit_exact=True)),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,nargs='+',default=[1,8,12])
    p.add_argument('--rounds',type=int,default=4)
    p.add_argument('--modes',type=int,nargs='+',default=list(range(15)))
    p.add_argument('--seed',type=int,default=413)
    p.add_argument('--model',type=Path,default=MODEL)
    a=p.parse_args()
    ll,fn=load()
    base=fn(16).contents.vec_dot
    quant=c.CFUNCTYPE(None,P,P,c.c_int64)(fn(15).contents.from_float)
    lib=c.CDLL(str(TMP/'iq.dll'))
    IQ2_XXS.init_grid()
    grid=IQ2_XXS.grid.astype('i1')
    bind(lib,'setup',None,P)(grid.ctypes.data)
    bind(lib,'bench_rows',None,I,P,Z,Z,P,P,P)
    selected=list(matrices(a.model))
    assert selected
    for data in selected:
        n=data.shape[1]//66*256
        for threads in a.threads:
            evaluate(data,n,lib,base,quant,a.modes,threads,a.rounds,a.seed)
if __name__=='__main__':main()
