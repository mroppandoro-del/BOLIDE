"""End-to-end exact speculation with target-side CPU memoization and scalar commits."""
import argparse,json,psutil
from contextlib import ExitStack
from kernel_tools import *
from runtime import Runner,backend
from layout import inspect
from parity import CASES
from bank import Bank
from decode import generate
from extension import Extension
from run import DRAFT
from forecast import Forecast

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=MODEL)
    p.add_argument('--draft',type=Path,default=DRAFT)
    p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    p.add_argument('--tokens',type=int,default=32)
    p.add_argument('--modes',nargs='+',default=['scalar','draft'])
    p.add_argument('--depth',type=int,choices=range(1,7),default=3)
    p.add_argument('--layers',type=int,default=11)
    p.add_argument('--threads',type=int,default=12)
    p.add_argument('--draft-threads',type=int,default=6)
    p.add_argument('--draft-layers',type=int,default=0)
    p.add_argument('--direct',action='store_true')
    p.add_argument('--schedule',type=Path)
    p.add_argument('--pin-mib',type=int,default=4096)
    p.add_argument('--rust',action='store_true')
    p.add_argument('--mib',type=int,default=160)
    p.add_argument('--repeats',type=int,default=1)
    a=p.parse_args()
    if 'scalar' not in a.modes:p.error('Include scalar for the matched control')
    need_draft=len(set(a.modes)-{'lookup','scalar'})>0
    if need_draft:
        big,small=inspect(a.model),inspect(a.draft)
        if big['vocab_hash']!=small['vocab_hash']:p.error('Draft tokenization differs')
        if a.direct and 'IQ2_XXS' in small['quant_bytes']:p.error('Direct mode needs a separate non-IQ2 draft')
    if a.schedule and not a.direct:p.error('Experiment needs --direct')
    if a.direct and a.rust:p.error('Conflicting strategies')
    opts={**vars(a),'draft':a.draft.name,'model':a.model.name,'schedule':a.schedule and a.schedule.name}
    mapping={}
    if a.direct:
        from strategy import Experimental,GuardedRunner,read_schedule
        if a.schedule:mapping=read_schedule(a.schedule,a.model,a.layers,a.threads)
        opts['fractions']=mapping
    with ExitStack() as stack:
        ex=Experimental() if a.direct else Extension()
        api=stack.enter_context(backend(ex))
        m=stack.enter_context((GuardedRunner if a.direct else Runner)(api,a.model,a.layers,512,a.threads))
        ex.select(12,1)
        split=None
        if not a.rust:
            from split import Split
            cap=max([28]+[f for pair in mapping.values() for f in pair])
            split=stack.enter_context(Split(ex,cap,16,a.pin_mib,True,a.model,m if a.direct else None,mapping))
            if split.set_split(28,23):raise RuntimeError('Invalid split')
        bank=Bank(ex,a.mib)
        generate(m,'Warm start',3,raw=True,reuse=False)
        draft=None
        if need_draft:
            if psutil.virtual_memory().available<small['bytes']+(a.mib+1024)*2**20:
                raise MemoryError('Insufficient host memory for draft')
            if a.draft_layers:
                from placement import plan
                if not 0<a.draft_layers<=plan(small,512)['planned_layers']:raise MemoryError('Draft GPU budget exceeded')
            draft=stack.enter_context(Runner(api,a.draft,a.draft_layers,512,a.draft_threads))
            draft.propose(draft.encode('Warm start',True),3)
            draft.rewind(0)
        print(json.dumps(dict(options=opts,warm=split.stats() if split else None,
            available=psutil.virtual_memory().available)),flush=True)
        ex.stats()
        refs={}
        proc=psutil.Process()
        for trial in range(a.repeats):
            for idx,name in enumerate(a.cases):
                for mode in a.modes[::1-2*((idx+trial)%2)]:
                    d=draft if mode not in ('lookup','scalar') else None
                    policy=Forecast() if mode=='guarded' else None
                    r=generate(m,CASES[name],a.tokens,mode,d,a.depth,raw=True,reuse=False,verifier=bank,policy=policy)
                    gs=split.stats() if split else None
                    bs=bank.stats()
                    ref=refs.setdefault(name,(r['sha'],r['tokens']))
                    exact=ref==(r['sha'],r['tokens'])
                    print(json.dumps(dict(case=name,trial=trial,exact=exact,bank=bs,gpu=gs,cpu=ex.stats(),
                        peak=proc.memory_info().peak_wset,available=psutil.virtual_memory().available,
                        forecasts=policy.trace if policy else [],
                        guesses=sum(w for _,w,h in r['trace']),accepted=sum(h for _,w,h in r['trace']),**r)),flush=True)
                    if not exact:raise RuntimeError('Scalar output changed')
                    if gs and gs['error']:raise RuntimeError('CUDA error')
if __name__=='__main__':main()
