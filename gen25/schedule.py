"""Measure row allocation per width on a fixed prefix. Excludes token prediction."""
from contextlib import ExitStack
import argparse,time,json,psutil
from kernel_tools import *
from runtime import Runner,backend
from bank import Bank
from extension import Extension
from split import Split

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=MODEL)
    p.add_argument('--layers',type=int,default=11)
    p.add_argument('--threads',type=int,default=12)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--widths',type=int,nargs='+',default=[1,2,3,4,7])
    p.add_argument('--splits',nargs='+',default=['22,18','28,23','33,28','38,33','44,39'])
    p.add_argument('--mib',type=int,default=6500)
    a=p.parse_args()
    fractions=[tuple(map(int,pair.split(','))) for pair in a.splits]
    cap=max(f for pair in fractions for f in pair)
    if not 1<=cap<=60 or not all(1<=w<=7 for w in a.widths):p.error('Invalid dimensions')
    with ExitStack() as stack:
        ex=Extension()
        api=stack.enter_context(backend(ex))
        m=stack.enter_context(Runner(api,a.model,a.layers,512,a.threads))
        split=stack.enter_context(Split(ex,cap,16,a.mib,True,a.model))
        bank=Bank(ex,256)
        prefix=m.encode('A scientist uses a telescope to look at distant stars and finds that',True)
        seq=m.encode(' they are made up of extremely hot gases that glow.',True)[-7:]
        ex.select(12,1)
        if split.set_split(28,23):raise RuntimeError('Cannot use baseline split')
        m.propose(prefix,3)
        warm=split.stats()
        print(json.dumps(dict(options={**vars(a),'model':a.model.name},warm=warm)),flush=True)
        if warm['error'] or warm['pin_failed'] or warm['alias_failed']:raise RuntimeError('Failed registration')
        ex.stats()
        for width in a.widths:
            ref=None
            for trial in range(a.repeats):
                pairs=fractions[::1-2*(trial%2)]
                if not trial:pairs=[(-1,-1)]+pairs
                for pair in pairs:
                    if psutil.virtual_memory().available<1536*1024**2:raise MemoryError('Insufficient headroom')
                    ex.select(12 if pair[0]>=0 else -1,1)
                    if split.set_split(*pair) and pair[0]>=0:raise RuntimeError('Invalid fraction')
                    m.rewind(len(prefix))
                    saved=pair[0]>=0 and width>1
                    if saved and bank.begin(bank.pool.ctypes.data,bank.pool.nbytes,width):raise RuntimeError('No capture')
                    try:
                        t=time.perf_counter()
                        y=m.eval(seq[:width],True)
                        duration=time.perf_counter()-t
                        h=hashlib.sha256()
                        for logits in y:h.update(logits)
                        sha=h.hexdigest()
                    finally:bank.forget()
                    if ref is None:ref=sha
                    gs=split.stats()
                    print(json.dumps(dict(width=width,trial=trial,split=pair,time=duration,
                        sha=sha,bit_exact=ref==sha,gpu=gs,cpu=ex.stats(),bank=bank.stats(),
                        available=psutil.virtual_memory().available)),flush=True)
                    if ref!=sha or gs['error']:raise RuntimeError('Matrix comparison failed')
if __name__=='__main__':main()
