"""Verification correctness and upper-bound cost with known tokens, including misses."""
from contextlib import ExitStack
from kernel_tools import *
from runtime import Runner,backend
from bank import Bank
from parity import CASES
from extension import Extension
import argparse,json,time

def run(m,name,widths,bank,ex,split,negative):
    prompt=m.encode(CASES[name],True)
    m.rewind(0)
    y,_=m.align(prompt)
    seq=[int(y.argmax())]
    pos=len(m.history)
    reference=[]
    costs=[]
    for i in range(max(widths)+1):
        t=time.perf_counter()
        ref=m.eval([seq[-1]])[0].copy()
        seq.append(int(ref.argmax()))
        reference.append(ref)
        costs.append(time.perf_counter()-t)
    ex.stats()
    if split:split.stats()
    for w in widths:
        for bad in ([False,True] if negative else [False]):
            proposal=seq[:w]
            if bad:proposal[1]=prompt[-1] if prompt[-1]!=proposal[1] else prompt[0]
            m.rewind(pos)
            before=time.perf_counter()
            steps=[]
            changed=[]
            with bank.propose(m,proposal):
                prepass=time.perf_counter()-before
                for i in range(w):
                    t=time.perf_counter()
                    bank.column(i)
                    out=m.eval([seq[i]])[0]
                    steps.append(time.perf_counter()-t)
                    changed.append(int(np.count_nonzero(out.view('u4')!=reference[i].view('u4'))))
            # Verify a subsequent scalar call as a check on committed KV.
            out=m.eval([seq[w]])[0]
            changed.append(int(np.count_nonzero(out.view('u4')!=reference[w].view('u4'))))
            total=prepass+sum(steps)
            stats=bank.stats()
            print(json.dumps(dict(case=name,width=w,wrong_input=bad,changed=changed,
                prepass_s=prepass,verify_s=steps,baseline_s=costs[:w],total_s=total,
                known_tokens_per_s=w/total,ratio=sum(costs[:w])/total,bank=stats,
                cpu=ex.stats(),gpu=split.stats() if split else None)),flush=True)
            if any(changed) or not stats['hits'] or (bad and not stats['mismatches']):
                raise RuntimeError('Scalar comparison failed')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=MODEL)
    p.add_argument('--widths',nargs='+',type=int,default=[2,4,7])
    p.add_argument('--cases',nargs='+',choices=CASES,default=['open','code'])
    p.add_argument('--layers',type=int,default=11)
    p.add_argument('--mib',type=int,default=256)
    p.add_argument('--threads',type=int,default=12)
    p.add_argument('--rust',action='store_true')
    p.add_argument('--negative',action='store_true')
    a=p.parse_args()
    with ExitStack() as stack:
        ex=Extension()
        api=stack.enter_context(backend(ex))
        m=stack.enter_context(Runner(api,a.model,a.layers,512,a.threads))
        ex.select(12,1)
        split=None
        if not a.rust:
            from split import Split
            split=stack.enter_context(Split(ex,28,16,4096,True,a.model))
            if split.set_split(28,23):raise RuntimeError('Invalid split')
        bank=Bank(ex,a.mib)
        print(json.dumps(dict(options={**vars(a),'model':a.model.name})),flush=True)
        for name in a.cases:run(m,name,a.widths,bank,ex,split,a.negative)
if __name__=='__main__':main()
