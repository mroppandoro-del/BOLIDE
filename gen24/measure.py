import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'gen23'))
from aligned import Aligned
from decode import generate

def compare(runner,count=5):
    m=Aligned(runner)
    stem=('The observatory opens each day at sunrise. Entry is free for students. Visitors must book a telescope before arrival. ' * 4)
    prompts=[stem+'\nQuestion: '+q+'\nAnswer:' for q in ('When does it open?','Who can enter free?','What must be booked?')]
    m.propose(m.encode('Hello',True),2)
    refs=[]
    for reuse in [False,True]:
        m.rewind(0)
        for i,p in enumerate(prompts):
            row=generate(m,p,count,raw=True,reuse=reuse)
            if not reuse:refs.append(row)
            ref=refs[i]
            print(json.dumps(dict(reuse=reuse,index=i,token_match=row['tokens']==ref['tokens'],
                logit_match=row['sha']==ref['sha'],speedup=ref['wall_s']/row['wall_s'],**row)),flush=True)
if __name__=='__main__':
    from runtime import Runner,backend
    from fetch70 import MODEL
    with backend() as api,Runner(api,MODEL,11,512,12) as r:compare(r)
