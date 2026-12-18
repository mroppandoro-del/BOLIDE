"""Measure verification arithmetic on a known continuation. This is not generation speed."""
from contextlib import ExitStack
from kernel_tools import *
from runtime import Runner,backend
from parity import CASES
import argparse,json,time

def run(m,name,widths,step):
    prompt=m.encode(CASES[name],True)
    m.rewind(0)
    y,_=m.align(prompt)
    tokens=[int(y.argmax())]
    for i in range(step):
        tokens.append(int(m.eval([tokens[-1]])[0].argmax()))
    pos=len(m.history)
    ref=[]
    begin=time.perf_counter()
    for _ in range(max(widths)):
        y=m.eval([tokens[-1]])[0].copy()
        ref.append(y)
        tokens.append(int(y.argmax()))
    scalar_s=time.perf_counter()-begin
    for w in widths:
        m.rewind(pos)
        seq=tokens[step:step+w]
        begin=time.perf_counter()
        out=m.eval(seq,True)
        duration=time.perf_counter()-begin
        different=[int(np.count_nonzero(a.view('u4')!=b.view('u4'))) for a,b in zip(ref,out)]
        differences=[float(np.max(np.abs(a-b))) for a,b in zip(ref,out)]
        decisions=[int(x.argmax()) for x in out]
        expected=tokens[step+1:step+1+w]
        print(json.dumps(dict(case=name,pos=pos,width=w,step=step,scalar_s=scalar_s,
              scalar_count=len(ref),batch_s=duration,changed=different,max_diff=differences,
              reference=expected,decisions=decisions,tokens_exact=decisions==expected,
              bit_exact=not any(different))),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=MODEL)
    p.add_argument('--widths',nargs='+',type=int,default=[1,2,3,4,5,6,7,8,1])
    p.add_argument('--cases',nargs='+',choices=CASES,default=['open','code'])
    p.add_argument('--step',type=int,default=0)
    p.add_argument('--layers',type=int,default=11)
    p.add_argument('--threads',type=int,default=12)
    p.add_argument('--mode',choices=['plain','rust','batch'],default='batch')
    a=p.parse_args()
    with ExitStack() as stack:
        ex=None
        if a.mode!='plain':
            from extension import Extension
            ex=Extension()
        api=stack.enter_context(backend(ex))
        m=stack.enter_context(Runner(api,a.model,a.layers,512,a.threads))
        if ex:ex.select(12,1)
        if a.mode=='batch':
            from split import Split
            s=stack.enter_context(Split(ex,28,16,4096,True,a.model))
            if s.set_split(28,23):raise RuntimeError('Invalid split')
        print(json.dumps(dict(options={**vars(a),'model':a.model.name})),flush=True)
        for name in a.cases:run(m,name,a.widths,a.step)
        if a.mode=='batch':print(json.dumps(dict(gpu=s.stats())),flush=True)
if __name__=='__main__':main()
