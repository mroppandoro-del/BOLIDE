"""Matched portable CPU workload. Each measured group starts with empty KV."""
from launch import ROOT
from portable_backend import Portable
from aligned import Aligned
from decode import generate
import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='+',type=Path)
    p.add_argument('--threads',type=int,default=6)
    a=p.parse_args()
    stem=('The museum opens on Monday at ten. On Friday entry is free. The audio guide is available in seven languages. '*7)
    prompts=[stem+'\nQuestion: '+q+'\nAnswer:' for q in ('When does the museum open?','When is entry free?','What is available in seven languages?')]
    for path in a.models:
        with Portable(path,0,512,a.threads) as runner:
            m=Aligned(runner)
            generate(m,'Hello',3,raw=True,reuse=False)
            refs={}
            for trial,reuse in enumerate([False,True,True,False]):
                m.rewind(0)
                for i,prompt in enumerate(prompts):
                    r=generate(m,prompt,8,raw=True,reuse=reuse)
                    result=(r['sha'],r['tokens'])
                    if refs.setdefault(i,result)!=result:raise RuntimeError('Output divergence')
                    print(json.dumps(dict(model=path.name,trial=trial,reuse=reuse,index=i,
                        engine='llama-cpp-python',version=runner.lib.__version__,threads=a.threads,
                        **{k:r[k] for k in ('tokens','sha','reused','prompt_tokens','wall_s','first_s','decode_s')})),flush=True)
if __name__=='__main__':main()
