"""Small Windows binding for Ollama's bundled llama.cpp aa16847d7 only."""
import ctypes as c, os, sys, hashlib
from pathlib import Path
import numpy as np

P,I,B=c.c_void_p,c.c_int,c.c_bool
class Model(c.Structure):
    _fields_=[('devices',P),('overrides',P),('layers',I),('other',I*4),('ptrs',P*4),('flags',B*6)]
class Context(c.Structure):
    _fields_=[('ctx',I),('batch',I),('ubatch',I),('seq',I),('limits',I*3),('threads',I),('bt',I),
        ('enums',I*5),('rope',I*7),('callbacks',P*2),('types',I*2),('moe',c.c_size_t),('share',c.c_float),
        ('abort',P*2),('flags',B*6),('tail',P*3)]
class Batch(c.Structure):
    _fields_=[('n',I),('token',P),('embd',P),('pos',P),('ns',P),('seq',P),('output',P)]
def bind(lib,name,out,*args):
    f=getattr(lib,name)
    f.argtypes=args
    f.restype=out
    return f

from contextlib import contextmanager
DLL=Path.home()/'AppData/Local/Programs/Ollama/lib/ollama'
ABI='4e3334dc74a5c48115e4eb5e0de2007b79f426c5eba2e2c2df4243d94f4d3bbe'
@contextmanager
def backend(register=None):
    lib=DLL/'libllama.dll'
    if not lib.exists() or hashlib.sha256(lib.read_bytes()).hexdigest()!=ABI:
        raise RuntimeError('Requires the verified Windows Ollama libllama build')
    os.environ['PATH']=os.pathsep.join([str(DLL/'cuda_v12'),str(DLL/'cuda_v13'),os.environ.get('PATH','')])
    os.environ['GGML_BACKEND_PATH']=str(DLL/'cuda_v12/ggml-cuda.dll')
    with os.add_dll_directory(str(DLL)),os.add_dll_directory(str(DLL/'cuda_v12')):
        G=c.CDLL(str(DLL/'ggml.dll'))
        L=c.CDLL(str(lib))
        def api(name,out,*args):return bind(L,'llama_'+name,out,*args)
        @c.CFUNCTYPE(None,I,c.c_char_p,P)
        def logger(level,raw,user):
            if raw and (level==4 or any(x in raw for x in (b'offloaded ',b'buffer size',b'CUDA error'))):
                sys.stderr.write(raw.decode(errors='replace'))
        api('log_set',None,P,P)(c.cast(logger,P),None)
        if register is None:
            bind(G,'ggml_backend_load_all_from_path',None,c.c_char_p)(os.fsencode(DLL))
        else:
            register(G)
        api('backend_init',None)()
        try:yield api
        finally:
            api('backend_free',None)()
            api('log_set',None,P,P)(None,None)

class Runner:
    def __init__(self,api,path,layers,context,threads,batch=64,request=None):
        self.api=api
        self.context=context
        self.batch=batch
        self.n=0
        self.history=[]
        self.ctx=self.model=None
        mp=api('model_default_params',Model)()
        if layers and not api('supports_gpu_offload',B)():raise RuntimeError('CUDA offload unavailable')
        mp.layers=layers
        self.model=api('model_load_from_file',P,c.c_char_p,Model)(os.fsencode(path),mp)
        if not self.model:raise RuntimeError('Could not load GGUF model')
        try:
            self.vocab=api('model_get_vocab',P,P)(self.model)
            self.size=api('vocab_n_tokens',I,P)(self.vocab)
            self.eog=api('vocab_is_eog',B,P,I)
            self.encode_fn=api('tokenize',I,P,c.c_char_p,I,P,I,B,B)
            self.decode_fn=api('detokenize',I,P,P,I,P,I,B,B)
            if request is not None:
                prompt,raw,count=request
                need=len(self.encode(prompt,raw))+count
                if need>context:raise ValueError(f'Need {need} context tokens, limit {context}')
                self.context=context=min(context,((need+255)//256)*256)
            cp=api('context_default_params',Context)()
            cp.ctx=context
            cp.seq=1
            cp.batch=cp.ubatch=batch
            cp.threads=cp.bt=threads
            if layers==0:cp.flags[1]=cp.flags[3]=False
            self.ctx=api('init_from_model',P,P,Context)(self.model,cp)
            if not self.ctx:raise RuntimeError('Could not initialize model context')
            self.mem=api('get_memory',P,P)(self.ctx)
            self.run=api('decode',I,P,Batch)
            self.logits=api('get_logits_ith',c.POINTER(c.c_float),P,I)
            self.remove=api('memory_seq_rm',B,P,I,I,I)
            self.clear=api('memory_clear',None,P,B)
            self.threads=api('set_n_threads',None,P,I,I)
        except BaseException:
            self.close()
            raise
    def close(self):
        if self.ctx:self.api('free',None,P)(self.ctx)
        if self.model:self.api('model_free',None,P)(self.model)
        self.model=self.ctx=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def encode(self,prompt,raw=False):
        data=prompt.encode()
        if not raw:
            template=self.api('model_chat_template',c.c_char_p,P,P)(self.model,None)
            apply=self.api('chat_apply_template',I,c.c_char_p,P,c.c_size_t,B,P,I)
            if not template:raise ValueError('Missing chat template')
            msg=(c.c_char_p*2)(b'user',data)
            buf=c.create_string_buffer(len(data)*2+65536)
            n=apply(template,msg,1,True,buf,len(buf))
            if not 0<n<=len(buf):raise ValueError('Invalid chat prompt')
            data=buf.raw[:n]
        buf=(I*self.context)()
        n=self.encode_fn(self.vocab,data,len(data),buf,self.context,True,not raw)
        if n<=0:raise ValueError('Empty or oversized prompt')
        return list(buf[:n])
    def text(self,ids):
        if not ids:return ''
        out=c.create_string_buffer(max(65536,len(ids)*256))
        n=self.decode_fn(self.vocab,(I*len(ids))(*ids),len(ids),out,len(out),True,False)
        if n<0:raise ValueError('Output buffer too small')
        return out.raw[:n].decode(errors='replace')
    def rewind(self,n):
        if not 0<=n<=len(self.history):raise ValueError('bad cache index')
        if n<len(self.history):
            if not self.remove(self.mem,0,n,-1):raise RuntimeError('Cannot rewind KV')
            del self.history[n:]
    def eval(self,ids,all_rows=False):
        pos=len(self.history)
        n=len(ids)
        if not 0<n<=self.batch or pos+n>self.context:raise ValueError('batch or context overflow')
        tokens=(I*n)(*ids)
        positions=(I*n)(*range(pos,pos+n))
        flags=(c.c_byte*n)(*([int(all_rows)]*(n-1)+[1]))
        batch=Batch(n,c.addressof(tokens),None,c.addressof(positions),None,None,c.addressof(flags))
        rc=self.run(self.ctx,batch)
        if rc:raise RuntimeError(f'llama_decode returned {rc}')
        self.history.extend(ids)
        return [np.ctypeslib.as_array(self.logits(self.ctx,i),shape=(self.size,)) for i in (range(n) if all_rows else [n-1])]
    def align(self,prefix):
        common=0
        for a,b in zip(self.history,prefix[:-1]):
            if a!=b:break
            common+=1
        self.rewind(common)
        for i in range(common,len(prefix),self.batch):
            y=self.eval(prefix[i:i+self.batch])[0]
        return y,common
    def propose(self,prefix,k):
        if k<=0:return []
        y,_=self.align(prefix)
        out=[int(y.argmax())]
        while len(out)<k:out.append(int(self.eval([out[-1]])[0].argmax()))
        return out

