"""Bound a read-only, mapped prefix of each eligible matrix for GPU/CPU coexecution."""
from contextlib import ExitStack
from tile_gpu import *

class Split:
    def __init__(self,ex,cap,minimum=40,mib=4608,batch=False,path=MODEL,runner=None,schedule=None):
        self.ex=ex
        self.cap=cap
        self.minimum=minimum
        self.mib=mib
        self.batch=batch
        self.path=path
        self.runner=runner
        self.schedule=schedule or {}
        self.suspensions=0
        self.resources=ExitStack()
    def __enter__(self):
        stack=self.resources
        try:
            sys.path.insert(0,str(ROOT/'gen24'))
            from discovery import parts
            views=[]
            for part in (parts(self.path) if self.runner is None else []):
                view=np.memmap(part,mode='r',dtype=np.uint8)
                views.append(view)
                stack.callback(view._mmap.close)
            self.views=views
            mod=compile_module()
            stack.callback(check,cu.cuModuleUnload,mod)
            fns=[ptr(cu.cuModuleGetFunction,mod,n) for n in (b'iq3_32',b'iq3_8')]
            stream=ptr(rt.cudaStreamCreateWithFlags,1)
            stack.callback(check,rt.cudaStreamDestroy,stream)
            bufs=[]
            for fn,free in ((rt.cudaMalloc,rt.cudaFree),(rt.cudaMallocHost,rt.cudaFreeHost)):
                for size in (292*128,65536*4):
                    p=ptr(fn,S(size*(64 if self.batch else 1)))
                    stack.callback(check,free,p)
                    bufs.append(p)
            d=upload(tables()[1])
            stack.callback(check,rt.cudaFree,d)
            funcs=[rt.cudaHostRegister,rt.cudaHostUnregister,rt.cudaHostGetDevicePointer,
                rt.cudaStreamSynchronize,rt.cudaMemcpyAsync,cu.cuLaunchKernel,rt.cudaGetLastError]
            pointers=[c.cast(f,P) for f in funcs]+[stream]+bufs+[d]+fns
            table=(P*len(pointers))(*pointers)
            bridge=self.ex.bridge
            self.set_split=bind(bridge,'b_split',I,I,I)
            self.read=bind(bridge,'b_gpu_stats',None,P,I)
            check(bind(bridge,'b_attach',I,P,I,I,S),table,self.cap,self.minimum,self.mib<<20)
            stack.callback(check,bind(bridge,'b_detach',I))
            add_view=bind(bridge,'b_view',I,P,S)
            for view in views:check(add_view,view.ctypes.data,S(view.nbytes))
            if self.runner is not None:
                if not getattr(self.runner,'guarded_inputs',False) or self.runner.schedule is not None:
                    raise ValueError('Direct mode needs an exclusive guarded runner')
                if 'GGML_OP_OFFLOAD_MIN_BATCH' in os.environ:
                    raise ValueError('Direct mode requires default GGML_OP_OFFLOAD_MIN_BATCH')
                check(bind(bridge,'b_direct',I,I),1)
                self.suspend=bind(bridge,'b_suspend',I,I)
                self.runner.schedule=self
                stack.callback(setattr,self.runner,'schedule',None)
            self.many=bind(bridge,'b_many_stats',None,P,I)
            self.mapping=bind(bridge,'b_mapping_stats',None,P,I)
            if self.batch:
                if any(k in os.environ for k in ('GGML_CPU_TILED_MM','GGML_CPU_TILED_MM_FORCE')):
                    raise RuntimeError('Batch route requires the default ggml arithmetic')
                self.kernels=[ptr(cu.cuModuleGetFunction,mod,n) for n in (b'many32_4_0',b'many16_8_1')]
                self.prefill=bind(bridge,'b_prefill',I,P,P,I)
                self.enable(True)
            return self
        except BaseException:
            stack.close()
            raise
    def __exit__(self,*args):self.resources.close()
    def before_eval(self,n):
        # The pinned CUDA backend can transfer host-resident tensors in full
        # at width 32 and above. Release all partial registrations first.
        if n>=32:self.suspensions+=1
        check(self.suspend,int(n>=32))
        if self.schedule:
            short,wide=self.schedule.get(n,self.schedule.get(1,(28,23)))
            check(self.set_split,short,wide)
    def enable(self,active):
        if self.batch:check(self.prefill,*self.kernels,int(active))
        elif active:raise ValueError('Missing batch allocations')
    def stats(self):
        v=(c.c_uint64*10)()
        self.read(v,1)
        b=(c.c_uint64*6)()
        self.many(b,1)
        m=(c.c_uint64*5)()
        self.mapping(m,1)
        return dict(launches=v[0],wait_s=v[1]/self.ex.freq.value,weight_bytes=v[2],
            fallbacks=v[3],matrices=v[4],pinned_bytes=v[5],error=v[6],pin_failed=v[7],pin_rc=v[8],
            alias_failed=v[9],direct=self.runner is not None,wide_calls=self.suspensions,
            queries=m[0],query_s=m[1]/self.ex.freq.value,validate_s=m[2]/self.ex.freq.value,
            pin_s=m[3]/self.ex.freq.value,mapping_s=m[4]/self.ex.freq.value,
            prefill_launches=b[0],prefill_enqueue_s=b[1]/self.ex.freq.value,
            prefill_sync_s=b[2]/self.ex.freq.value,prefill_weights=b[3],activations_h2d=b[4],output_d2h=b[5])

if __name__=='__main__':
    import argparse,psutil
    from extension import Extension
    from runtime import Runner,backend
    from decode import generate
    ap=argparse.ArgumentParser()
    ap.add_argument('--threads',type=int,default=12)
    ap.add_argument('--layers',type=int,default=11)
    ap.add_argument('--mode',type=int,choices=range(15),default=6)
    ap.add_argument('--min-mb',type=int,default=40)
    ap.add_argument('--mib',type=int,default=4608)
    ap.add_argument('--splits',nargs='+',default=['0','22','30','36'])
    ap.add_argument('--tokens',type=int,default=6)
    ap.add_argument('--rounds',type=int,default=1)
    ap.add_argument('--prompt',default='When sunlight passes through a raindrop, the colors separate because')
    a=ap.parse_args()
    splits=[list(map(int,s.split(','))) for s in a.splits]
    cap=max(max(s) for s in splits)
    ex=Extension()
    with backend(ex) as api,Runner(api,MODEL,a.layers,512,a.threads) as m,Split(ex,cap,a.min_mb,a.mib) as s:
        prompt=m.encode(a.prompt,True)
        m.propose(prompt,2)
        if psutil.virtual_memory().available<1500*1024**2:raise MemoryError('Low host headroom')
        first=m.encode(' of',True)[-1]
        def run(fractions,count):
            fk,fw=fractions[0],fractions[-1]
            check(s.set_split,max(fk,0),max(fw,0))
            ex.select(a.mode if fk>=0 else -1,1)
            m.rewind(len(prompt))
            toks=[]
            t=first
            times=[]
            h=hashlib.sha256()
            ex.stats()
            s.stats()
            for i in range(count):
                start=time.perf_counter()
                y=m.eval([t])[0]
                h.update(y)
                t=int(y.argmax())
                times.append(time.perf_counter()-start)
                toks.append(t)
            return dict(threads=a.threads,layers=a.layers,mode=a.mode,split=fractions,tokens=toks,sha=h.hexdigest(),
                        times=times,tps=count/sum(times),cpu=ex.stats(),gpu=s.stats(),available=psutil.virtual_memory().available)
        warm=run([cap],1)
        print(json.dumps(dict(warm=warm)),flush=True)
        if warm['gpu']['error'] or not warm['gpu']['launches']:raise RuntimeError('No CUDA rows computed')
        ref=None
        for trial in range(a.rounds):
            for pair in splits[::1-2*(trial%2)]:
                row=run(pair,a.tokens)
                if ref is None:ref=row
                same=row['sha']==ref['sha'] and row['tokens']==ref['tokens']
                print(json.dumps(dict(trial=trial,bit_exact=same,**row)),flush=True)
                if not same or row['gpu']['error']:raise RuntimeError('Comparison failed')
