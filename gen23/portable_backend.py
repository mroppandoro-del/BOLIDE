"""Portable GGUF verifier for llama-cpp-python. Only current batch logits are exposed."""
import sys
from pathlib import Path
import numpy as np
from runtime import Runner

class Portable(Runner):
    def __init__(self,path,layers,context,threads):
        root=Path(__file__).resolve().parents[1]
        sys.path.extend([str(root/'.deps'/name) for name in ('ggufcpu','portable')])
        import llama_cpp as lib
        if layers and not lib.llama_supports_gpu_offload():
            raise RuntimeError('GPU offload unsupported by installed llama-cpp-python')
        self.lib=lib
        self.context=context
        self.batch=64
        self.history=[]
        self.m=m=lib.Llama(model_path=str(path),n_ctx=context,n_batch=64,n_threads=threads,
            n_threads_batch=threads,n_gpu_layers=layers,logits_all=False,verbose=False)
        self.vocab=m._model.vocab
        self.eog=lib.llama_vocab_is_eog
    def encode(self,prompt,raw):
        m=self.m
        if raw:return m.tokenize(prompt.encode(),add_bos=True,special=False)
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter
        template=m.metadata.get('tokenizer.chat_template')
        if not template:raise ValueError('No chat template. Use --raw')
        def piece(i):return m.detokenize([i],special=True).decode() if i>=0 else ''
        fmt=Jinja2ChatFormatter(template,piece(m.token_eos()),piece(m.token_bos()))
        data=fmt(messages=[dict(role='user',content=prompt)]).prompt.encode()
        return m.tokenize(data,add_bos=False,special=True)
    def text(self,ids):return self.m.detokenize(ids).decode(errors='replace')
    def close(self):self.m.close()
    def rewind(self,n):
        if n<len(self.history):
            if not self.m._ctx.kv_cache_seq_rm(0,n,-1):raise RuntimeError('KV trim failed')
            del self.history[n:]
            self.m.n_tokens=n
    def eval(self,ids,all_rows=False):
        m=self.m
        pos=len(self.history)
        if not 0<len(ids)<=self.batch or pos+len(ids)>self.context:raise ValueError('batch overflow')
        m._batch.set_batch(ids,pos,all_rows)
        m._ctx.decode(m._batch)
        self.history.extend(ids)
        m.n_tokens=len(self.history)
        return np.ctypeslib.as_array(m._ctx.get_logits(),shape=(len(ids) if all_rows else 1,m.n_vocab()))
