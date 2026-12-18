"""Private CPU registration for the pinned local llama.cpp build. One per process."""
from kernel_tools import *
from gguf.quants import IQ2_XXS
from runtime import P,I
import platform
HASH={'ggml.dll':'aaf7877ebf8db23976c9e51fd0b803d6af92f6a61b1fd0184e5dfda317b8824a',
      'ggml-cpu-haswell.dll':'12a9f6f64bb76219fb41f83468e9808137bb1ac35a45b9adb8a3fcfd06335c15',
      'ggml-base.dll':'54aed13eda48a24b509e8a012a494f7fc4336dbc4507ae32648fe9a7a13898bd'}

class Extension:
    def __init__(self):
        if platform.machine().lower() not in ('amd64','x86_64') or sys.platform!='win32':
            raise OSError('Requires Windows x64')
        for name,sha in HASH.items():
            if hashlib.sha256((DLL/name).read_bytes()).hexdigest()!=sha:raise ValueError(f'Unexpected {name} version')
        self.bridge=c.CDLL(str(TMP/'backend.dll'))
        self.ker=c.CDLL(str(TMP/'iq.dll'))
        self.select=bind(self.bridge,'b_mode',None,I,I)
        self.chunk=bind(self.bridge,'b_chunk',None,I)
        self.counters=bind(self.bridge,'b_stats',None,P,I)
        self.small=bind(self.bridge,'b_short',None,P)
        self.freq=c.c_longlong()
        c.windll.kernel32.QueryPerformanceFrequency(c.byref(self.freq))
    def __call__(self,G):
        haswell=c.CDLL(str(DLL/'ggml-cpu-haswell.dll'))
        if bind(haswell,'ggml_backend_score',I)()<=0:raise RuntimeError('Requires Haswell ISA support')
        IQ2_XXS.init_grid()
        grid=IQ2_XXS.grid.astype('i1')
        bind(self.ker,'setup',None,P)(grid.ctypes.data)
        self.cpu,fn=load()
        base=bind(self.cpu,'ggml_backend_cpu_reg',P)()
        make=bind(self.bridge,'b_register',P,P,P,P,P)
        reg=make(base,fn(15).contents.from_float,fn(16).contents.vec_dot,c.cast(self.ker.bench_rows,P))
        if not reg:raise RuntimeError('CPU backend registration rejected')
        add_vec=bind(self.bridge,'b_vec',None,I,P)
        for idx in range(10,15):
            trait=fn(idx).contents
            if trait.vec_dot_type==15 and trait.nrows==1:add_vec(idx,trait.vec_dot)
        if not any(k in os.environ for k in ('GGML_CPU_TILED_MM','GGML_CPU_TILED_MM_FORCE')):
            self.small(c.cast(self.ker.batch_rows,P))
        bind(G,'ggml_backend_register',None,P)(reg)
        if not bind(G,'ggml_backend_load',P,c.c_char_p)(os.fsencode(DLL/'cuda_v12/ggml-cuda.dll')):
            raise RuntimeError('CUDA unavailable')
    def stats(self):
        values=(c.c_uint64*8)()
        self.counters(values,1)
        return dict(calls=values[0],worker0_s=values[1]/self.freq.value,bytes=values[2],
                    workers=values[3],graphs=values[4],cpu_s=values[5]/self.freq.value,
                    short_calls=values[6],short_bytes=values[7])
