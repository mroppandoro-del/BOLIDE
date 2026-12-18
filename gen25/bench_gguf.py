from extension import Extension
from kernel_tools import MODEL
from runtime import backend,Runner
from decode import generate
from pathlib import Path
import argparse,time,json,hashlib
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=MODEL)
    p.add_argument('--threads',type=int,nargs='+',default=[8,12])
    p.add_argument('--modes',type=int,nargs='+',default=[-1,0,6])
    p.add_argument('--layers',type=int,default=11)
    p.add_argument('--chunk',type=int,default=48)
    p.add_argument('--rounds',type=int,default=2)
    p.add_argument('--tokens',type=int,default=6)
    p.add_argument('--prompt',default='When sunlight passes through a raindrop, the colors separate because')
    p.add_argument('--full',action='store_true')
    p.add_argument('--context',type=int,default=512)
    p.add_argument('--plain',action='store_true')
    a=p.parse_args()
    ex=None if a.plain else Extension()
    if ex is None:a.modes=[-1]
    else:ex.chunk(a.chunk)
    if any(mode not in range(-1,15) for mode in a.modes):raise ValueError('bad mode')
    with backend(ex) as api,Runner(api,a.model,a.layers,a.context,a.threads[0]) as m:
        prefix=m.encode(a.prompt,True)
        m.propose(prefix,2)
        refs={}
        for trial in range(a.rounds):
            for threads in a.threads[::1-2*(trial%2)]:
                m.threads(m.ctx,threads,threads)
                for mode in a.modes[::1-2*(trial%2)]:
                    if ex:
                        ex.stats()
                        ex.select(mode,1)
                    # Keep the prefilled prompt in place, recompute all post-prefill outputs.
                    if a.full:
                        row=generate(m,a.prompt,a.tokens,'scalar',raw=True,reuse=False)
                    else:
                        m.rewind(len(prefix))
                        h=hashlib.sha256()
                        toks=[]
                        first=m.encode(' of',True)[-1]
                        t0=time.perf_counter()
                        gaps=[]
                        for j in range(a.tokens):
                            t=time.perf_counter()
                            y=m.eval([toks[-1] if j else first])[0]
                            h.update(y)
                            toks.append(int(y.argmax()))
                            gaps.append(time.perf_counter()-t)
                        dt=time.perf_counter()-t0
                        row=dict(tokens=toks,tps=a.tokens/dt,decode_s=dt,sha=h.hexdigest(),gaps=gaps)
                    reference=refs.setdefault('base',row)
                    print(json.dumps(dict(trial=trial,mode=mode,chunk=a.chunk,threads=threads,layers=a.layers,
                        counters=ex.stats() if ex else None,
                        match=row['sha']==reference['sha'],**row)),flush=True)
if __name__=='__main__':main()
