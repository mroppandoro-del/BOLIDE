"""Validate all matched requests before reporting equal-weight model ratios."""
from pathlib import Path
import json,statistics,sys
from collections import defaultdict
root=Path(__file__).resolve().parents[1]
folder=root/'gen25/results'
def require(ok):
    if not ok:raise ValueError('Incomplete or mismatched evidence')
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]
def main():
    models=defaultdict(list)
    for r in rows(folder/'suite.jsonl'):models[r['model']].append(r)
    require(len(models)==4)
    scores={}
    for name,rr in models.items():
        require([(x['trial'],x['index']) for x in rr]==[(i,j) for i in range(4) for j in range(3)])
        for x in rr:
            ref=rr[x['index']]
            require(x['reuse']==(x['trial'] in (1,2)) and len(x['tokens'])==8)
            require(all(x[k]==ref[k] for k in ('tokens','sha','prompt_tokens','threads','engine','version')))
            require(x['reused']==(128 if x['reuse'] and x['index'] else 0))
        def ratio(metric,follow):
            a,b=[sum(r[metric] for r in rr if r['reuse']==flag and (not follow or r['index'])) for flag in (False,True)]
            return a/b
        scores[name]=dict(session=ratio('wall_s',False),followup=ratio('wall_s',True),
            followup_first=ratio('first_s',True),decode=ratio('decode_s',False))
    avg={k:statistics.geometric_mean(v[k] for v in scores.values()) for k in next(iter(scores.values()))}
    artifacts=defaultdict(lambda:[0,0,0])
    data=rows(folder/'codec_real.jsonl')
    require(len(data)==6)
    for r in data:
        require(r['written'] and r['byte_exact'] and r['verification']['sha256']==r['sha256'])
        bucket=artifacts[r['file'].split('-0000')[0]]
        for i,key in enumerate(('bytes','stored_bytes','zstd3_framed_bytes')):bucket[i]+=r[key]
    require(len(artifacts)==5)
    a,b,z=map(sum,zip(*artifacts.values()))
    storage=dict(bytes=a,archive=b,zstd=z,weighted_reduction=1-b/a,
        mean_reduction=statistics.mean(1-y/x for x,y,_ in artifacts.values()))
    sys.path.insert(0,str(root/'gen24'))
    from report import report
    kv={name:report(name) for name in ('q8','llama3','qwen7','llama70')}
    result=dict(cpu=scores,geometric_mean=avg,storage=storage,previous_native_kv_mib={
        k:[sum(r[f'kv_{m}_mib'].values()) for m in ('full','compact')] for k,r in kv.items()})
    (folder/'overall.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
