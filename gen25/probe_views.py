"""Time a read-only GGUF alias, including comparison and pin/unpin costs."""
from tile_gpu import *
from layout import inspect
import psutil,argparse
def trial(a,b,regions,how):
    active=[]
    cmp=c.CDLL('msvcrt').memcmp
    cmp.argtypes=[P,P,S]
    timers=dict(pin=0.,validate=0.,release=0.)
    process=psutil.Process()
    cpu=process.cpu_times()
    try:
        for offset,size in regions:
            x,y=a.ctypes.data+offset,b.ctypes.data+offset
            def compare():
                t=time.perf_counter()
                if cmp(P(x),P(y),size):raise ValueError('Mismatch')
                timers['validate']+=time.perf_counter()-t
            if how=='before':compare()
            t=time.perf_counter()
            check(rt.cudaHostRegister,P(y),S(size),10)
            active.append(P(y))
            ptr(rt.cudaHostGetDevicePointer,P(y),0)
            timers['pin']+=time.perf_counter()-t
            if how=='after':compare()
    finally:
        t=time.perf_counter()
        for p in active:check(rt.cudaHostUnregister,p)
        timers['release']=time.perf_counter()-t
    end=process.cpu_times()
    print(json.dumps(dict(method=how,regions=len(regions),bytes=sum(n for _,n in regions),
              t_kernel=end.system-cpu.system,t_user=end.user-cpu.user,**timers)),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--count',type=int,default=24)
    p.add_argument('--methods',nargs='+',default=['before','after','none','before'])
    opts=p.parse_args()
    check(rt.cudaSetDevice,0)
    check(rt.cudaFree,None)
    tensors=[]
    hdr=inspect(MODEL,tensors=tensors)['header']
    regions=[]
    for name,kind,shape,offset,size in tensors:
        if kind!='IQ2_XXS' or size<16*1024**2:continue
        lo=(hdr+offset)&~4095
        n=((size*28//100+4095)&~4095)
        regions.append((lo,n))
    for i,method in enumerate(opts.methods):
        a,b=[np.memmap(MODEL,dtype=np.uint8,mode='r') for _ in range(2)]
        trial(a,b,regions[i*opts.count:(i+1)*opts.count],method)
        del a,b
if __name__=='__main__':main()
