"""One local entry point for GGUF shards and Transformers SafeTensors."""
from discovery import ROOT,discover,MiB,parts
from aligned import Aligned
import argparse,hashlib,json,os,sys,platform,statistics,subprocess
from pathlib import Path
from contextlib import ExitStack
import psutil
from decode import generate

def profile_path(path,route,a):
    files=[(str(f),f.stat().st_size,f.stat().st_mtime_ns) for f in parts(path)]
    key=[files,platform.platform(),platform.processor(),os.cpu_count(),a.context,
         route['engine'],route['layers'],a.threads]
    if route['engine']=='native':
        from runtime import ABI
        key.extend([ABI,subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True)])
    else:
        sys.path.extend([str(ROOT/'.deps/ggufcpu'),str(ROOT/'.deps/portable')])
        import llama_cpp
        key.extend([llama_cpp.__version__,llama_cpp.llama_print_system_info().decode(errors='replace')])
    return ROOT/'gen24/profiles'/(hashlib.sha256(json.dumps(key).encode()).hexdigest()+'.json')

def set_threads(m,n):
    if hasattr(m,'m'):m.lib.llama_set_n_threads(m.m._ctx.ctx,n,n)
    else:m.threads(m.ctx,n,n)

def choose(samples,base):
    valid={}
    for n,rows in samples.items():
        if not all(x['match'] for x in rows):continue
        valid[n]=[statistics.median(x[k] for x in rows) for k in ('wall_s','first_s','decode_s')]
    if base not in valid:return base
    eligible=[n for n,metrics in valid.items() if all(x<=y for x,y in zip(metrics,valid[base]))
              and metrics[0]<valid[base][0]*.97]
    return min(eligible,key=lambda n:valid[n][0],default=base)

def tune(m,base,file):
    cores=psutil.cpu_count(logical=False) or os.cpu_count() or 1
    options=list(dict.fromkeys([base,cores,min(os.cpu_count() or cores,cores+cores//2)]))
    samples={n:[] for n in options}
    generate(m,'Warm up',2,raw=True,reuse=False)
    for prompt,order in [('The moon orbits',options),('A function returns a value when',options[::-1])]:
        scores={}
        for n in order:
            set_threads(m,n)
            r=generate(m,prompt,5,raw=True,reuse=False)
            scores[n]=r
            print(f'{n} threads | {r["tps"]:.3f} t/s',file=sys.stderr,flush=True)
        for n,r in scores.items():
            samples[n].append(dict(match=r['sha']==scores[base]['sha'] and r['tokens']==scores[base]['tokens'],
                **{k:r[k] for k in ('first_s','wall_s','decode_s','tps','tokens','sha')}))
    best=choose(samples,base)
    set_threads(m,best)
    m.rewind(0)
    file.parent.mkdir(exist_ok=True)
    tmp=file.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(dict(threads=best,base=base,samples=samples),indent=2))
    tmp.replace(file)
    return best

def prompts(a):
    if a.prompt is not None:yield a.prompt
    if a.interactive:
        while True:
            try:p=input('' if a.json else 'Prompt (blank exits)> ')
            except EOFError:return
            if not p:return
            yield json.loads(p) if a.json_input else p
    elif a.prompt is None:yield 'Explain why the sky looks blue in one sentence.'

def main(accelerator=None):
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('prompt',nargs='?')
    p.add_argument('--device',choices=['cpu','auto','cuda','xpu','mps'],default='auto')
    p.add_argument('--tokens',type=int,default=32)
    p.add_argument('--context',type=int,default=512)
    p.add_argument('--budget',type=int,default=3000)
    p.add_argument('--layers',type=int)
    p.add_argument('--threads',type=int,default=min(6,os.cpu_count() or 1))
    for k in ['plan','json','json-input','interactive','raw','tune','fresh','benchmark','full-context']:p.add_argument('--'+k,action='store_true')
    if accelerator:accelerator.options(p)
    p.add_argument('--chat',action='store_true',help='Keep conversation history. /new clears it and /exit quits.')
    a=p.parse_args()
    chat=None
    if a.chat:
        from conversation import Conversation,ChatRunner
        if a.raw or a.benchmark:p.error('--chat requires a chat template and interactive generation')
        a.interactive=True
        chat=Conversation()
    if not 1<=a.tokens<a.context or a.context<64 or min(a.threads,a.budget)<1 or (a.layers is not None and a.layers< -1):p.error('Invalid limits')
    path,r=discover(a)
    if accelerator:accelerator.prepare(path,r,a)
    if r['engine']=='hf':
        if a.tune or a.benchmark or a.layers is not None:p.error('GGUF options are unavailable on the Transformers route')
        if a.plan:print(json.dumps(r));return
        from portable import Transformers,Session
        b=Transformers(path,a)
        try:
            s=Session(b)
            if chat and b.seq2seq:raise ValueError('Chat requires a causal model')
            for prompt in (chat.inputs(prompts(a),b,b.ctx,a.tokens) if chat else prompts(a)):
                row=s.generate(prompt,a.tokens,a.raw,reuse=False)
                if chat:chat.reply(row['text'])
                print(json.dumps(row) if a.json else row['text'],flush=True)
        finally:b.close()
        return
    file=profile_path(path,r,a)
    n=a.threads
    if file.exists() and not a.tune:
        saved=json.loads(file.read_text())
        n=choose({int(k):v for k,v in saved['samples'].items()},a.threads)
    if accelerator:n=accelerator.resolve(path,r,a,n,file)
    r.update(threads=n,profile=file.name,model=path.name)
    if a.plan:print(json.dumps(r));return
    if r['placement'] and r['placement']['estimated_ram_left']<768*MiB:raise MemoryError('Insufficient host memory headroom')
    with ExitStack() as stack:
        if r['engine']=='native':
            from runtime import backend,Runner
            api=stack.enter_context(backend(accelerator.register if accelerator else None))
            request=None
            if not (a.full_context or a.interactive or a.benchmark or a.tune):
                request=(next(prompts(a)),a.raw,a.tokens)
            m=stack.enter_context(Runner(api,path,r['layers'],a.context,n,request=request))
            r['allocated_context']=m.context
            r['allocated_kv_estimate']=r['estimated_kv']*((m.context+255)//256)//((a.context+255)//256)
            r['limit']=a.context
        else:
            from portable_backend import Portable
            m=stack.enter_context(Portable(path,r['layers'],a.context,n))
        if accelerator:accelerator.configure(stack,m,r,a)
        if a.tune:r['threads']=tune(m,n,accelerator.tune_file if accelerator else file)
        print(json.dumps(r),file=sys.stderr,flush=True)
        if a.benchmark:
            from measure import compare
            return compare(m,a.tokens)
        runner=ChatRunner(m) if chat else m
        session=Aligned(runner)
        for prompt in (chat.inputs(prompts(a),runner,m.context,a.tokens) if chat else prompts(a)):
            shown=[]
            previous=''
            def emit(t):
                nonlocal previous
                shown.append(t)
                text=m.text(shown).rstrip('\ufffd')
                if text.startswith(previous):
                    print(text[len(previous):],end='',flush=True)
                    previous=text
            extra=accelerator.generation() if accelerator else {}
            row=generate(session,prompt,a.tokens,raw=a.raw,reuse=not a.fresh,emit=None if a.json else emit,**extra)
            if chat:chat.reply(row['text'])
            if accelerator:accelerator.record(row)
            if a.json:print(json.dumps(dict(**r,**row)),flush=True)
            else:
                print()
                print(f"First {row['first_s']:.2f}s | {row['tps'] or 0:.2f} t/s | reused {row['reused']} tokens",file=sys.stderr)

if __name__=='__main__':
    try:main()
    except (ImportError,ValueError,RuntimeError,MemoryError,OSError) as exc:
        sys.exit(f'BOLIDE could not complete the request. {exc}')
