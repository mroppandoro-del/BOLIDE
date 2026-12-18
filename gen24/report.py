"""Check paired outputs and summarize measured KV allocations from llama.cpp logs."""
import json,re
from pathlib import Path
folder=Path(__file__).resolve().parent/'results'
def read(name):
    return [json.loads(line) for line in (folder/(name+'.jsonl')).read_text().splitlines()]
def memory(name):
    log=(folder/(name+'.log')).read_text()
    entries=re.findall(r'(CPU|CUDA0) KV buffer size\s*=\s*([0-9.]+) MiB',log)
    if not entries:raise ValueError('No KV measurement in '+name)
    return {k:float(v) for k,v in entries}
def report(name):
    paired=read(name)
    assert len(paired)==6 and all(r['token_match'] and r['logit_match'] for r in paired)
    assert all(r['reused']==64 for r in paired[4:])
    a,b=[read(name+'-'+s)[0] for s in ('full','compact')]
    assert a['tokens']==b['tokens'] and a['sha']==b['sha']
    assert a['threads']==b['threads'] and a['layers']==b['layers']
    full,small=[memory(name+'-'+s) for s in ('full','compact')]
    assert sum(small.values())<sum(full.values())
    return dict(name=name,kv_full_mib=full,kv_compact_mib=small,matched=True,
        followup_speedups=[r['speedup'] for r in paired[4:]],
        fresh_seconds=[r['wall_s'] for r in paired[1:3]],reuse_seconds=[r['wall_s'] for r in paired[4:]],
        decode_tps=[r['tps'] for r in paired[4:]])
if __name__=='__main__':
    print(json.dumps([report(name) for name in ('q8','llama3','qwen7','llama70')],indent=2))
