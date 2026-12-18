"""End-to-end comparisons. No shared prompt state, drafts, forced tokens or response replay."""
from kernel_tools import *
from extension import Extension
from runtime import Runner,backend
from decode import generate
from parity import CASES as STANDARD
import argparse,json,time,psutil
from contextlib import ExitStack
CASES=[
    ('explain','During the daytime, the air above a dark road can create a mirage because',True),
    ('code','def longest_common_prefix(words):\n    """Return the shared prefix or an empty string."""\n',True),
    ('chat','Explain how a compass works in a few short sentences.',False),
    ('story','In the abandoned railway station, a violinist found a handwritten ticket that',True),
]
MORE=[
    ('short','The answer is',True),
    ('tiny','Blue',True),
    ('seven','One two three four five six',True),
    ('eight','One two three four five six seven',True),
    ('long','Read the example carefully. '+('The small red train stops at the last station. '*7)+'Summarize it.',True),
]+[('ref_'+label,question,True) for label,question in STANDARD.items()]
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',default=MODEL,type=Path)
    parser.add_argument('--layers',type=int,default=11)
    parser.add_argument('--context',type=int,default=512)
    parser.add_argument('--threads',type=int,default=12)
    parser.add_argument('--tokens',type=int,default=16)
    parser.add_argument('--repeats',type=int,default=1)
    parser.add_argument('--modes',nargs='+',default=['base','rust','split'])
    parser.add_argument('--cases',nargs='+',default=[s[0] for s in CASES])
    parser.add_argument('--short',type=int,default=28)
    parser.add_argument('--wide',type=int,default=23)
    parser.add_argument('--kernel',type=int,default=12,choices=range(15))
    parser.add_argument('--min-mb',type=int,default=16)
    parser.add_argument('--mib',type=int,default=4500)
    parser.add_argument('--chunk',type=int,default=48)
    parser.add_argument('--direct',action='store_true')
    a=parser.parse_args()
    a.model=a.model.resolve()
    if not set(a.cases)<={name for name,_,_ in CASES+MORE}:parser.error('Unknown prompt case')
    if not set(a.modes)<=set(('base','rust','split','plain','batch')):parser.error('Unknown mode')
    if 'plain' in a.modes and len(a.modes)>1:raise ValueError('Run plain on its own')
    if a.direct and 'batch' not in a.modes:parser.error('Direct mode requires batch')
    from launch import identity
    key=identity(a.model,{'layers':a.layers},a)
    start=time.perf_counter()
    process=psutil.Process()
    with ExitStack() as stack:
        if a.direct:
            from strategy import Experimental,GuardedRunner
            ex=Experimental()
        else:ex=None if a.modes==['plain'] else Extension()
        api=stack.enter_context(backend(ex))
        model=stack.enter_context((GuardedRunner if a.direct else Runner)(api,a.model,a.layers,a.context,a.threads))
        if ex:ex.chunk(a.chunk)
        split=None
        if {'split','batch'} & set(a.modes):
            from split import Split
            split=stack.enter_context(Split(ex,max(a.short,a.wide),a.min_mb,a.mib,'batch' in a.modes,a.model,
                                            model if a.direct else None))
            if split.set_split(a.short,a.wide):raise ValueError('invalid split')
            ex.select(a.kernel,1)
        init=time.perf_counter()-start
        generate(model,'This is a warmup',3,raw=True,reuse=False)
        if ex:ex.stats()
        opts=vars(a).copy()
        opts['model']=a.model.name
        print(json.dumps(dict(options=opts,key=key,init_s=init,warm_s=time.perf_counter()-start-init,
            warm_split=split.stats() if split else None)),flush=True)
        refs={}
        for repeat in range(a.repeats):
            for ci,(name,prompt,raw) in enumerate(CASES+MORE):
                if name not in a.cases:continue
                idx=(ci+repeat)%len(a.modes)
                for mode in a.modes[idx:]+a.modes[:idx]:
                    if ex:ex.select(-1 if mode=='base' else a.kernel,1)
                    if split:split.enable(mode=='batch')
                    if split and split.set_split(*((a.short,a.wide) if mode in ('split','batch') else (0,0))):
                        raise RuntimeError('Invalid split')
                    r=generate(model,prompt,a.tokens,raw=raw,reuse=False)
                    ref=refs.setdefault(name,(r['sha'],r['tokens']))
                    ok=(r['sha'],r['tokens'])==ref
                    gs=split.stats() if split else None
                    mem=process.memory_info()
                    print(json.dumps(dict(case=name,raw=raw,repeat=repeat,path=mode,matched=ok,
                        cpu=ex.stats() if ex else None,gpu=gs,working_set=mem.rss,peak=mem.peak_wset,
                        available=psutil.virtual_memory().available,**r)),flush=True)
                    if not ok:raise RuntimeError('Token or logit divergence')
                    if mode in ('split','batch') and (gs['error'] or (a.tokens>1 and not gs['launches'])):raise RuntimeError('Missing GPU results')
                    if mode=='batch' and 2<=r['prompt_tokens']%64<32 and not gs['prefill_launches']:
                        raise RuntimeError('Missing prefill results')
if __name__=='__main__':main()
