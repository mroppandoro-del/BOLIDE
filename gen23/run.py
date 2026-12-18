"""Plan, launch and profile local hybrid CUDA/CPU inference."""
import argparse,json,sys,os,time,psutil
from pathlib import Path
from contextlib import ExitStack
from fetch70 import ROOT,MODEL,DEST,SIZE,SHA,digest
from layout import inspect
from placement import plan,memory,MiB
from runtime import Runner,backend
from decode import generate
from tuning import select,fingerprint
DRAFT=Path.home()/'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf'
def launch():
    p=argparse.ArgumentParser()
    p.add_argument('prompt',nargs='?',default=None)
    p.add_argument('--model',type=Path,default=MODEL)
    p.add_argument('--draft',type=Path,default=DRAFT)
    p.add_argument('--mode',choices=['scalar','lookup','draft','auto','adaptive','joint'],default='lookup')
    p.add_argument('--tokens',type=int,default=48)
    p.add_argument('--context',type=int,default=512)
    p.add_argument('--threads',type=int,default=None)
    p.add_argument('--budget',type=int,default=3000)
    p.add_argument('--depth',type=int,choices=range(1,17),default=3)
    for flag in ['plan','json','interactive','raw','bench','check','calibrate']:p.add_argument('--'+flag,action='store_true')
    a=p.parse_args()
    if not 64<=a.context<=4096 or not 1<=a.tokens<a.context or (a.threads is not None and not 1<=a.threads<=16):p.error('Invalid limits')
    path=a.model.resolve()
    if not path.exists() and a.plan and path==MODEL:info=inspect(DEST/'0.block',SIZE)
    elif not path.exists():p.error('Model not ready. Run python gen23/fetch70.py')
    else:info=inspect(path)
    if a.check and path==MODEL and digest(path)!=SHA:raise ValueError('Model checksum failed')
    if path==MODEL and info['parameters']!=70553706560:raise ValueError('Unexpected model')
    pl=plan(info,a.context,a.budget)
    if a.threads is None:
        profile=ROOT/'gen23/results/calibrate70.jsonl'
        a.threads=select(profile,path,pl,a.context) if path==MODEL and not a.calibrate else 6
    draft_ok=False
    if a.draft.is_file() and (a.mode in ('draft','auto','adaptive','joint') or a.bench or a.plan):
        small=inspect(a.draft)
        draft_ok=(small['vocab_hash']==info['vocab_hash'] and
            pl['estimated_ram_left']>small['bytes']+len(small['layers'])*small['kv_per_layer_token']*a.context+1200*MiB)
    if a.mode in ('draft','joint') and not draft_ok:raise MemoryError('No compatible draft with adequate free RAM')
    params=dict(cpu_id=fingerprint(),model=path.name,parameters=info['parameters'],context=a.context,threads=a.threads,
             draft_available=draft_ok,**pl)
    if a.interactive and not a.json:
        print(f"Loading {path.name} | {a.threads} CPU threads | {pl['planned_layers']} GPU units | {a.mode}",flush=True)
    else:
        print(json.dumps(params),file=sys.stdout if a.plan or a.bench or a.calibrate else sys.stderr,flush=True)
    if a.plan:return
    if pl['estimated_ram_left']<768*MiB:raise MemoryError('Not enough RAM headroom. Close other memory-heavy applications.')
    with ExitStack() as stack:
        start=time.perf_counter()
        api=stack.enter_context(backend())
        target=stack.enter_context(Runner(api,path,pl['planned_layers'],a.context,a.threads))
        draft=None
        if draft_ok and (a.mode in ('draft','auto','adaptive','joint') or a.bench):
            if psutil.virtual_memory().available>small['bytes']+1300*MiB:
                draft=stack.enter_context(Runner(api,a.draft,0,a.context,4))
        if a.mode in ('draft','joint') and draft is None:
            raise MemoryError('Draft no longer fits after target loading')
        init=time.perf_counter()-start
        proc=psutil.Process()
        if a.calibrate:
            from calibrate import calibrate
            return calibrate(target,a.threads)
        if a.bench:
            target.propose(target.encode('Hello',True),3)
            if draft:
                seed=draft.propose(draft.encode('Hello',True),2)
                before=time.perf_counter()
                draft.eval([seed[-1]])
                draft.proposal_cost=time.perf_counter()-before
            for name,prompt in [('open','When sunlight passes through a raindrop, the colors separate because'),
                                ('edit','Copy this sentence exactly: The public garden opens at nine every morning except on Monday when the gates remain closed.\nCopy: The public garden')]:
                ref=None
                for mode in ['scalar','lookup']+(['auto','adaptive'] if draft else []):
                    row=generate(target,prompt,a.tokens,mode,draft,a.depth,raw=True,reuse=False)
                    if ref is None:ref=row
                    print(json.dumps(dict(case=name,init_s=init,token_match=ref['tokens']==row['tokens'],
                        logit_match=ref['sha']==row['sha'],peak=proc.memory_info().peak_wset,
                        free_vram=memory()[0],**row)),flush=True)
            return
        prompt=a.prompt
        if prompt is None:
            if a.interactive:
                try:prompt=input('70B ready. Enter a prompt (blank exits)> ')
                except EOFError:return
            else:prompt='Why does the Moon have phases? Answer briefly.'
        while prompt:
            shown=[]
            previous=''
            def emit(t):
                nonlocal previous
                shown.append(t)
                text=target.text(shown).rstrip('\ufffd')
                if text.startswith(previous):
                    print(text[len(previous):],end='',flush=True)
                    previous=text
            try:
                row=generate(target,prompt,a.tokens,a.mode,draft,a.depth,a.raw,a.mode!='scalar',None if a.json else emit)
            except ValueError as exc:
                if not a.interactive:raise
                print(exc,file=sys.stderr)
                try:prompt=input('Next prompt (blank exits)> ')
                except EOFError:break
                continue
            if a.json:print(json.dumps(dict(init_s=init,**row)),flush=True)
            else:
                print(flush=True)
                print('First token %.2fs | decode %.2f t/s | longest gap %.2fs | reused %d tokens'%
                    (row['first_s'],row['tps'] or 0,row['max_gap_s'],row['reused']),file=sys.stderr)
            if not a.interactive:break
            try:prompt=input('Next prompt (blank exits)> ')
            except EOFError:break
if __name__=='__main__':launch()
