"""Compare paired prompt runs with fresh KV, rotating execution order."""
from pathlib import Path
import argparse,json,platform,time,sys
from contextlib import ExitStack
from statistics import median
from decode import generate
from fetch70 import MODEL
CASES={'open':'When sunlight passes through a raindrop, the colors separate because',
       'reason':'A factory produces 12 parts per minute. After 35 minutes the total number is',
       'code':'def merge_sorted_lists(a, b):\n    """Merge two sorted lists in linear time."""\n',
       'edit':'Copy this sentence exactly: The public garden opens at nine every morning except on Monday when the gates remain closed.\nCopy: The public garden'}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path,nargs='?',default=MODEL)
    p.add_argument('--backend',choices=['native','portable'],default='portable')
    p.add_argument('--layers',type=int,default=0)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--budget',type=int,default=3000)
    p.add_argument('--tokens',type=int,default=32)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--context',type=int,default=512)
    p.add_argument('--cases',nargs='+',choices=list(CASES),default=list(CASES))
    a=p.parse_args()
    if min(a.tokens,a.rounds,a.threads)<1 or a.tokens<2:p.error('Invalid benchmark size')
    with ExitStack() as stack:
        meta=dict(model=a.model.name,platform=platform.platform(),backend=a.backend,
            threads=a.threads,context=a.context,count=a.tokens,rounds=a.rounds)
        if a.backend=='portable':
            from portable_backend import Portable
            m=stack.enter_context(Portable(a.model,a.layers,a.context,a.threads))
            meta.update(version=m.lib.__version__,requested_layers=a.layers)
        else:
            from layout import inspect
            from placement import plan,MiB
            from runtime import backend,Runner
            pl=plan(inspect(a.model),a.context,a.budget)
            if pl['estimated_ram_left']<768*MiB:raise MemoryError('Insufficient headroom')
            meta.update(pl)
            api=stack.enter_context(backend())
            m=stack.enter_context(Runner(api,a.model,pl['planned_layers'],a.context,a.threads))
        print(json.dumps(meta),flush=True)
        generate(m,'A short warmup',4,raw=True)
        for name in a.cases:
            ref=None
            rows=[]
            for i in range(a.rounds):
                for mode in (['lookup','scalar'] if i%2 else ['scalar','lookup']):
                    r=generate(m,CASES[name],a.tokens,mode,raw=True,reuse=False)
                    if ref is None:ref=r
                    r.update(case=name,repeat=i,token_match=r['tokens']==ref['tokens'],logit_match=r['sha']==ref['sha'])
                    rows.append(r)
                    print(json.dumps(r),flush=True)
            for mode in ('scalar','lookup'):
                sub=[r for r in rows if r['mode']==mode]
                print(json.dumps(dict(summary=name,mode=mode,token_match=all(r['token_match'] for r in sub),
                    logit_match=all(r['logit_match'] for r in sub),
                    **{k:median(r[k] for r in sub) for k in ('tps','first_s','wall_s','max_gap_s')})),flush=True)
if __name__=='__main__':main()
