"""BOLIDE 21 portable text backends. Dependencies are imported only on demand."""
from pathlib import Path
import time,sys
ROOT=Path(__file__).resolve().parent.parent

def accelerate(torch,requested):
    available={'cuda':torch.cuda.is_available(),
               'mps':hasattr(torch.backends,'mps') and torch.backends.mps.is_available(),
               'xpu':hasattr(torch,'xpu') and torch.xpu.is_available(),'cpu':True}
    if requested=='auto':return next(k for k,v in available.items() if v)
    if not available.get(requested):raise ValueError(f'{requested} unavailable in this PyTorch installation')
    return requested

class Transformers:
    def __init__(self,path,a):
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM,AutoConfig,AutoModelForSeq2SeqLM
        self.torch=torch
        self.device=accelerate(torch,a.device)
        if self.device=='cpu':torch.set_num_threads(a.threads)
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        config=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.seq2seq=bool(config.is_encoder_decoder)
        factory=AutoModelForSeq2SeqLM if self.seq2seq else AutoModelForCausalLM
        model=factory.from_pretrained(path,local_files_only=True,trust_remote_code=False,
                use_safetensors=True,dtype='auto').eval()
        try:self.model=model.to(self.device)
        except torch.OutOfMemoryError:
            if a.device!='auto' or self.device=='cpu':raise
            print('Model placement ran out of accelerator memory. Using CPU.',file=sys.stderr)
            self.device='cpu'
            torch.set_num_threads(a.threads)
            self.model=model.to('cpu')
        self.ctx=min(a.context,getattr(self.model.config,'max_position_embeddings',None) or a.context)
        eos=self.model.generation_config.eos_token_id
        self.end=set(eos if isinstance(eos,(list,tuple)) else [eos,self.tokenizer.eos_token_id])
        import inspect
        self.keep='logits_to_keep' in inspect.signature(self.model.forward).parameters
        self.info=dict(engine='transformers',device=self.device,architecture=self.model.config.model_type,seq2seq=self.seq2seq,
                       dtype=str(self.model.dtype),context=self.ctx)
        self.reset()
    def encode(self,prompt,raw):
        if raw or self.seq2seq:return self.tokenizer.encode(prompt)
        if not self.tokenizer.chat_template:raise ValueError('No chat template. Use --raw for text completion.')
        messages=prompt if isinstance(prompt,list) else [dict(role='user',content=prompt)]
        t=self.tokenizer.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
        return self.tokenizer.encode(t,add_special_tokens=False)
    def decode(self,ids):return self.tokenizer.decode(ids,skip_special_tokens=True)
    def stop(self,t):return t in self.end
    def reset(self):
        self.cache=None
        self.seen=[]
    def translate(self,ids,count):
        class Timer:
            first=None
            calls=0
            def put(self,values):
                self.calls+=1
                if self.calls==2:self.first=time.perf_counter()
            def end(self):pass
        timer=Timer()
        with self.torch.inference_mode():
            start=time.perf_counter()
            x=self.torch.tensor([ids],device=self.device)
            out=self.model.generate(input_ids=x,attention_mask=self.torch.ones_like(x),
                    do_sample=False,num_beams=1,max_new_tokens=count,streamer=timer,
                    return_dict_in_generate=False)
            tokens=out[0,1:].tolist()
            end=time.perf_counter()
        tick=timer.first or end
        return dict(**self.info,text=self.decode(tokens),tokens=tokens,prompt_tokens=len(ids),
                    reused=0,proposed=0,accepted=0,decode_calls=max(0,len(tokens)-1),
                    ttft_ms=1000*(tick-start),decode_s=end-tick,
                    tps=(len(tokens)-1)/(end-tick) if len(tokens)>1 and end>tick else None)
    def prefill(self,tokens,start):return self.forward(tokens,start,last=True)[-1]
    def forward(self,tokens,start,last=False):
        torch=self.torch
        with torch.inference_mode():
            self.seen[start:]=tokens
            if start and self.cache is not None and self.cache.get_seq_length()!=start:
                try:
                    delta=start-int(self.cache.get_seq_length())
                    if delta<0:self.cache.crop(delta)
                    if self.cache.get_seq_length()!=start:self.cache=None
                except (NotImplementedError,ValueError,RuntimeError):
                    self.cache=None
            batch=tokens if self.cache is not None else self.seen
            x=torch.tensor([batch],device=self.device)
            kwargs=dict(input_ids=x,use_cache=True)
            if self.keep:kwargs['logits_to_keep']=1 if last else len(tokens)
            if self.cache is not None:kwargs['past_key_values']=self.cache
            out=self.model(**kwargs)
            cache=getattr(out,'past_key_values',None)
            self.cache=cache if hasattr(cache,'get_seq_length') and hasattr(cache,'crop') else None
            return out.logits[0,-len(tokens):].argmax(-1).tolist()
    def close(self):self.reset()

class GGUF:
    def __init__(self,path,a):
        # Prefer an explicitly installed system build (including GPU builds).
        sys.path.extend([str(ROOT/'.deps'/'ggufcpu'),str(ROOT/'.deps'/'portable')])
        import llama_cpp as lib
        self.lib=lib
        gpu=bool(lib.llama_supports_gpu_offload())
        layers=a.layers
        if a.device=='cpu':
            if layers not in (0,None):raise ValueError('--device cpu requires zero GPU layers')
            layers=0
        elif a.device!='auto':raise ValueError('GGUF selects the accelerator at build time. Use --layers and --device auto.')
        if layers is None:layers=-1 if gpu else 0
        if layers and not gpu:raise ValueError('This llama-cpp-python build has no GPU offload support')
        def load(n):
            return lib.Llama(model_path=str(path),n_ctx=a.context,n_threads=a.threads,n_threads_batch=a.threads,
                             n_batch=min(256,a.context),n_gpu_layers=n,logits_all=False,verbose=False)
        try:self.model=m=load(layers)
        except (ValueError,RuntimeError,MemoryError):
            if not layers or a.layers is not None:raise
            print('Automatic GPU offload failed. Retrying on CPU.',file=sys.stderr)
            layers=0
            self.model=m=load(0)
        self.ctx=m.n_ctx()
        self.snapshot=None
        self.snapshot_budget=getattr(a,'prefix_mib',32)*1024**2
        self.info=dict(engine='llama-cpp-python',version=lib.__version__,device='cpu' if not layers else 'offload requested',
                       requested_layers=layers,architecture=m.metadata.get('general.architecture'),context=self.ctx)
    def encode(self,prompt,raw):
        m=self.model
        if raw:return m.tokenize(prompt.encode(),add_bos=True,special=False)
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter
        template=m.metadata.get('tokenizer.chat_template')
        if not template:raise ValueError('Missing GGUF chat template. Use --raw.')
        def piece(i):return m.detokenize([i],special=True).decode() if i>=0 else ''
        formatter=Jinja2ChatFormatter(template,piece(m.token_eos()),piece(m.token_bos()))
        formatted=formatter(messages=[dict(role='user',content=prompt)])
        return m.tokenize(formatted.prompt.encode(),add_bos=False,special=True)
    def decode(self,ids):return self.model.detokenize(ids).decode(errors='replace')
    def stop(self,t):
        return self.lib.llama_vocab_is_eog(self.model._model.vocab,t)
    def reset(self):self.model.reset()
    def switch(self,live,ids,common):
        """Keep one bounded, model-local KV snapshot. Never cache responses."""
        import ctypes as c
        ctx=self.model._ctx
        if not self.snapshot_budget:return common,False
        saved=self.snapshot
        old=0
        if saved:
            for a,b in zip(saved[0],ids[:-1]):
                if a!=b:break
                old+=1
        restore=old>=common+16
        if not restore and (len(live)<32 or common>=len(live)//2):return common,False
        # The last target pass may leave rejected predictions in the tail.
        if not ctx.kv_cache_seq_rm(0,len(live),-1):raise RuntimeError('KV trim unsupported')
        size=self.lib.llama_state_seq_get_size(ctx.ctx,0)
        new=None
        if live and 0<size<=self.snapshot_budget:
            data=(c.c_uint8*size)()
            if self.lib.llama_state_seq_get_data(ctx.ctx,data,size,0)==size:
                new=(tuple(live),data)
        if restore:
            if not ctx.kv_cache_seq_rm(0,0,-1):raise RuntimeError('KV reset unsupported')
            data=saved[1]
            if self.lib.llama_state_seq_set_data(ctx.ctx,data,len(data),0)!=len(data):
                raise RuntimeError('KV restore incomplete')
            self.model.n_tokens=old
            self.snapshot=new
            return old,True
        if new:self.snapshot=new
        return common,False
    def prefill(self,tokens,start):return self.forward(tokens,start,last=True)[-1]
    def forward(self,tokens,start,last=False):
        import numpy as np
        m=self.model
        if not m._ctx.kv_cache_seq_rm(0,start,-1):
            raise RuntimeError('This GGUF backend cannot rewind its cache')
        winners=[]
        for i in range(0,len(tokens),m.n_batch):
            group=tokens[i:i+m.n_batch]
            m._batch.set_batch(group,start+i,not last)
            m._ctx.decode(m._batch)
            m.n_tokens=start+i+len(group)
            if last and i+len(group)<len(tokens):continue
            rows=1 if last else len(group)
            # Consume the backend-owned pointer before the next decode.
            view=np.ctypeslib.as_array(m._ctx.get_logits(),shape=(rows,m.n_vocab()))
            winners.extend(view.argmax(axis=1).tolist())
        return winners
    def close(self):self.model.close()

class SuffixIndex:
    """Bound candidate work even when one phrase occurs thousands of times."""
    def __init__(self):
        self.ends={}
        self.next=3
        self.misses=0
    def propose(self,h,limit):
        if limit<=0 or len(h)<4:return []
        n=len(h)
        while self.next<n:
            i=self.next
            seen=self.ends.setdefault(tuple(h[i-3:i]),[])
            seen.append(i)
            if len(seen)>8:seen.pop(0)
            self.next+=1
        best=0
        for end in reversed(self.ends.get(tuple(h[-3:]),())):
            k=3
            while k<min(24,end) and h[end-1-k]==h[n-1-k]:k+=1
            if k>best:best,src=k,end
        if best<3+min(self.misses,3):return []
        width=min(limit,15 if best>=6 else 7)
        # A verified periodic suffix can continue beyond the end of h.
        period=n-src
        if best>=period:
            return [h[src+j%period] for j in range(width)]
        return h[src:src+width]
    def feedback(self,guessed,hits):
        if guessed:self.misses=min(3,self.misses+1) if hits==0 else 0

def proposal(history,limit):
    """Use only previously observed continuations of the longest matching suffix."""
    n=len(history)
    if limit<=0:return []
    for k in range(min(12,n//2),2,-1):
        suffix=history[-k:]
        for i in range(n-k-1,-1,-1):
            if history[i]==suffix[0] and history[i:i+k]==suffix:
                return history[i+k:min(n,i+k+limit)]
    return []

class Session:
    def __init__(self,backend):
        self.b=backend
        self.prefix=[]
    def generate(self,prompt,count,raw=False,lookup=0,reuse=True):
        b=self.b
        ids=b.encode(prompt,raw)
        if getattr(b,'seq2seq',False):
            if count<1 or not ids or max(len(ids),count)>b.ctx:raise ValueError('encoder or decoder context exceeded')
            if lookup>0:raise ValueError('Explicit lookup requires a causal model')
            return b.translate(ids,count)
        if count<1 or not ids or len(ids)+count>b.ctx:raise ValueError(f'Need {len(ids)+count} context tokens, available {b.ctx}')
        start=time.perf_counter()
        restored=False
        common=0
        if reuse:
            for i,j in zip(self.prefix,ids[:-1]):
                if i!=j:break
                common+=1
            if isinstance(b,GGUF):
                common,restored=b.switch(self.prefix,ids,common)
        elif isinstance(b,GGUF):b.snapshot=None
        self.prefix=[]
        # Recompute missing state instead of advancing a stale cache.
        if isinstance(b,Transformers) and b.cache is None:common=0
        if not common:b.reset()
        h=ids.copy()
        first=b.prefill(h[common:],common) if hasattr(b,'prefill') else b.forward(h[common:],common)[-1]
        h.append(first)
        tick=time.perf_counter()
        calls=accepted=proposed=0
        index=SuffixIndex() if lookup==-1 else None
        while len(h)-len(ids)<count and (raw or not b.stop(h[-1])):
            left=count-(len(h)-len(ids))
            guess=index.propose(h,left-1) if index else proposal(h,min(lookup,left-1))
            before=accepted
            proposed+=len(guess)
            y=b.forward([h[-1]]+guess,len(h)-1)
            if len(y)!=len(guess)+1:raise RuntimeError('model does not return per-position logits')
            calls+=1
            for j,t in enumerate(y):
                h.append(t)
                if j==len(guess) or t!=guess[j] or (not raw and b.stop(t)):break
                accepted+=1
            if index:index.feedback(len(guess),accepted-before)
        elapsed=time.perf_counter()-tick
        self.prefix=h[:-1]
        tokens=h[len(ids):]
        output=tokens[:-1] if not raw and b.stop(tokens[-1]) else tokens
        return dict(**b.info,text=b.decode(output),tokens=tokens,prompt_tokens=len(ids),reused=common,restored=restored,
            proposed=proposed,accepted=accepted,decode_calls=calls,ttft_ms=1000*(tick-start),
            decode_s=elapsed,tps=(len(tokens)-1)/elapsed if calls else None)

