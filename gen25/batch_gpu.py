"""Time zero-copy activation batches with a CPU GGML matrix as reference."""
from tile_gpu import *
from batch_micro import Case,q8
import argparse

def test(mod,cpu,fn,w,cols,rounds,seed,mma=False):
    rows,n=w.shape[0],w.shape[1]//66*256
    assert rows%16==0 and n%4096==0 and w.ctypes.data%16==0
    x=np.random.default_rng(seed).normal(size=(cols,n)).astype('f')
    q=q8(fn,x)
    case=Case(cpu,w,x,12)
    case.project()
    ref=case.output.copy()
    ts=[]
    for _ in range(rounds):
        t=time.perf_counter_ns()
        case.project()
        ts.append((time.perf_counter_ns()-t)*1e-6)
    case.close()
    y=np.empty_like(ref)
    p=P(w.ctypes.data)
    check(rt.cudaHostRegister,p,S(w.nbytes),10)
    wmap=ptr(rt.cudaHostGetDevicePointer,p,0)
    dx=upload(q)
    dy=ptr(rt.cudaMalloc,S(y.nbytes))
    dtable=upload(tables()[1])
    times={}
    configurations=[(f'many{l}_{b}_{int(cols>=8)}',rows*l//128,b,128)
                    for l in ((16,) if mma else (8,16,32)) for b in ([4] if cols<8 else ([8] if mma else [8,16]))]
    if mma and cols>=8:
        configurations.extend((f'mma{v}_{q}',rows//16,v*8,64) for v in [1,2,4] for q in (8,16))
    try:
        for name,blocks,b,threads in configurations:
            f=ptr(cu.cuModuleGetFunction,mod,name.encode())
            args=[wmap,dx,dy,dtable,I(n),I(rows),I(cols)]
            params=(P*len(args))(*(c.addressof(v) for v in args))
            def launch():
                check(cu.cuLaunchKernel,f,blocks,(cols+b-1)//b,1,threads,1,1,0,None,params,None)
            check(rt.cudaMemset,dy,0,S(y.nbytes))
            launch()
            check(rt.cudaMemcpy,P(y.ctypes.data),dy,S(y.nbytes),2)
            if not np.array_equal(y.view('u4'),ref.view('u4')):
                diff=y.view('u4')!=ref.view('u4')
                raise RuntimeError((name,cols,n,diff.sum(),np.max(np.abs(y-ref)),y[diff][:4],ref[diff][:4]))
            samp=[]
            for _ in range(rounds):
                t=time.perf_counter_ns()
                launch()
                check(rt.cudaDeviceSynchronize)
                samp.append((time.perf_counter_ns()-t)*1e-6)
            times[name]=round(statistics.median(samp),3)
        print(json.dumps(dict(threads=12,n=n,rows=rows,cols=cols,cpu_ms=statistics.median(ts),ms=times,matched=True)),flush=True)
    finally:
        for d in [dx,dy,dtable]:check(rt.cudaFree,d)
        check(rt.cudaHostUnregister,p)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--cols',type=int,nargs='+',default=[2,4,8,12,16,24,32])
    ap.add_argument('--rounds',type=int,default=3)
    ap.add_argument('--max-rows',type=int,default=8192)
    ap.add_argument('--mma',action='store_true')
    a=ap.parse_args()
    cpu,fn=load()
    mod=compile_module('mma.cu' if a.mma else None)
    for w in matrices():
        for cols in a.cols:
            test(mod,cpu,fn,w[:a.max_rows],cols,a.rounds,317,a.mma)
