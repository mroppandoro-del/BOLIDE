from kernel_tools import *
from gguf.quants import IQ2_XXS
from runtime import P,I
import json,time,statistics,subprocess
S=c.c_size_t
NV=DLL/'cuda_v13'
RT=DLL/'cuda_v12'
os.environ['PATH']=str(NV)+os.pathsep+os.environ['PATH']
with os.add_dll_directory(str(NV)),os.add_dll_directory(str(RT)):
    nv=c.CDLL(str(NV/'nvrtc64_130_0.dll'))
    rt=c.CDLL(str(RT/'cudart64_12.dll'))
    cu=c.CDLL('nvcuda.dll')
def check(fn,*args):
    result=fn(*args)
    if result:raise RuntimeError((fn.__name__,result))
def ptr(fn,*args):
    v=P()
    check(fn,c.byref(v),*args)
    return v
def upload(data):
    d=ptr(rt.cudaMalloc,S(data.nbytes))
    check(rt.cudaMemcpy,d,P(data.ctypes.data),S(data.nbytes),1)
    return d
def compile_module(extra=None):
    check(rt.cudaSetDevice,0)
    dev=I()
    check(cu.cuInit,0)
    check(cu.cuDeviceGet,c.byref(dev),0)
    ma,mi=I(),I()
    check(cu.cuDeviceComputeCapability,c.byref(ma),c.byref(mi),dev)
    arch=f'sm_{ma.value}{mi.value}'
    src=Path(__file__).with_name('project.cu').read_bytes()
    if extra:src+=b'\n'+Path(__file__).with_name(extra).read_bytes()
    key=hashlib.sha256(src+arch.encode()+str((NV/'nvrtc64_130_0.dll').stat().st_mtime_ns).encode()).hexdigest()
    path=TMP/(key+'.cubin')
    if not path.exists():
        prog=ptr(nv.nvrtcCreateProgram,src,b'project.cu',0,None,None)
        try:
            flags=(c.c_char_p*2)(('--gpu-architecture='+arch).encode(),b'--fmad=false')
            if nv.nvrtcCompileProgram(prog,2,flags):
                size=S()
                check(nv.nvrtcGetProgramLogSize,prog,c.byref(size))
                buf=c.create_string_buffer(size.value)
                check(nv.nvrtcGetProgramLog,prog,buf)
                raise RuntimeError(buf.value.decode())
            size=S()
            check(nv.nvrtcGetCUBINSize,prog,c.byref(size))
            buf=c.create_string_buffer(size.value)
            check(nv.nvrtcGetCUBIN,prog,buf)
            path.write_bytes(buf.raw)
        finally:check(nv.nvrtcDestroyProgram,c.byref(prog))
    return ptr(cu.cuModuleLoadData,path.read_bytes())
def tables():
    IQ2_XXS.init_grid()
    grid=IQ2_XXS.grid.astype(np.int8).reshape(256,8)
    sign=np.unpackbits(np.frombuffer(IQ2_XXS.ksigns,dtype=np.uint8),bitorder='little').reshape(128,8).astype(np.int8)
    return [(grid[None,:,:]*(1-2*sign[:,None,:])).astype(np.int8),np.vstack([grid,-sign])]
def project(mod,a,lib,fn):
    rows,n=a.shape[0],a.shape[1]//66*256
    x=np.random.default_rng(113).normal(size=n).astype('f')
    q=np.empty(292*(n//256),np.uint8)
    quant=c.CFUNCTYPE(None,P,P,c.c_int64)(fn(15).contents.from_float)
    quant(x.ctypes.data,q.ctypes.data,n)
    ref=np.empty(rows,np.float32)
    y=np.empty_like(ref)
    bind(lib,'bench_rows',None,I,P,S,S,P,P,P)(0,fn(16).contents.vec_dot,n,rows,a.ctypes.data,q.ctypes.data,ref.ctypes.data)
    w,dx,dy=upload(a),upload(q),upload(ref)
    lut=[upload(t) for t in tables()]
    host=ptr(rt.cudaHostAlloc,S(a.nbytes),2)
    c.memmove(host,a.ctypes.data,a.nbytes)
    mapped=ptr(rt.cudaHostGetDevicePointer,host,0)
    hostptr=P(a.ctypes.data)
    rc=rt.cudaHostRegister(hostptr,S(a.nbytes),10)
    reg=None
    if rc==0:reg=ptr(rt.cudaHostGetDevicePointer,hostptr,0)
    else:rt.cudaGetLastError()
    print(json.dumps(dict(rows=rows,n=n,register_rc=rc)),flush=True)
    for k in [1,2,3]:
        for lanes in [8,16,32]:
            f=ptr(cu.cuModuleGetFunction,mod,f'iq{k}_{lanes}'.encode())
            for mode,dw in [('vram',w),('copy',w),('mapped',mapped),('register',reg)]:
                if not dw:continue
                args=[dw,dx,dy,lut[min(1,k)],I(n),I(rows)]
                params=(P*len(args))(*(c.addressof(v) for v in args))
                def launch():
                    if mode=='copy':check(rt.cudaMemcpyAsync,w,host,S(a.nbytes),1,None)
                    check(cu.cuLaunchKernel,f,rows*lanes//128,1,1,128,1,1,0,None,params,None)
                check(rt.cudaMemset,dy,0,S(y.nbytes))
                launch()
                check(rt.cudaMemcpy,P(y.ctypes.data),dy,S(y.nbytes),2)
                bad=np.nonzero(y.view('u4')!=ref.view('u4'))[0]
                if len(bad):raise RuntimeError((k,lanes,len(bad),ref[bad[:4]],y[bad[:4]]))
                times=[]
                for _ in range(5):
                    start=time.perf_counter()
                    launch()
                    check(rt.cudaDeviceSynchronize)
                    times.append(time.perf_counter()-start)
                t=statistics.median(times)
                print(json.dumps(dict(rows=rows,n=n,mode=mode,lut=k,lanes=lanes,ms=t*1e3,GBps=a.nbytes/1e9/t,bit_exact=True)),flush=True)
    if reg:check(rt.cudaHostUnregister,hostptr)
    check(rt.cudaFreeHost,host)
    for d in [w,dx,dy]+lut:check(rt.cudaFree,d)
if __name__=='__main__':
    cpu,fn=load()
    lib=c.CDLL(str(TMP/'iq.dll'))
    mod=compile_module()
    for a in matrices():
        assert a.shape[1]%1056==0 and a.shape[0]%16==0 and a.ctypes.data%16==0
        project(mod,a,lib,fn)
