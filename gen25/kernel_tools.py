"""Benchmark utilities for the installed, pinned Windows x64 llama.cpp backend."""
import sys,os,ctypes as c
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'gen23'),str(ROOT/'.deps')]
from runtime import DLL,ABI,bind
from fetch70 import MODEL
import numpy as np
from gguf import GGUFReader
import hashlib
TMP=ROOT/'.deps/g25'
class Traits(c.Structure):
    _fields_=[('from_float',c.c_void_p),('vec_dot',c.c_void_p),('vec_dot_type',c.c_int),('nrows',c.c_int64)]
def load():
    if hashlib.sha256((DLL/'libllama.dll').read_bytes()).hexdigest()!=ABI:raise ValueError('Unexpected ABI')
    with os.add_dll_directory(str(DLL)):
        lib=c.CDLL(str(DLL/'ggml-cpu-haswell.dll'))
        fn=bind(lib,'ggml_get_type_traits_cpu',c.POINTER(Traits),c.c_int)
        init=bind(lib,'ggml_cpu_init',None)
        init()
        assert fn(16).contents.vec_dot_type==15 and fn(16).contents.nrows==1
    return lib,fn
def describe():
    import psutil
    lib,fn=load()
    print('DLL',lib._name)
    from collections import Counter
    r=GGUFReader(str(MODEL))
    print(Counter((t.tensor_type.name,tuple(map(int,t.shape))) for t in r.tensors))
    for t in r.tensors:
        if t.name.startswith('blk.13.'):print(t.name,t.tensor_type.name,t.shape,t.data_offset,t.n_bytes,t.data.shape)
    print('RAM',psutil.virtual_memory().available)
if __name__=='__main__':describe()

def matrices(path=MODEL,layer=13):
    from layout import inspect
    entries=[]
    info=inspect(path,tensors=entries)
    for name,kind,shape,offset,size in entries:
        if kind=='IQ2_XXS' and name in (f'blk.{layer}.ffn_up.weight',f'blk.{layer}.ffn_down.weight'):
            n,rows=shape
            assert size==n//256*66*rows
            yield np.memmap(path,dtype=np.uint8,mode='r',offset=info['header']+offset,shape=(rows,n//256*66))
