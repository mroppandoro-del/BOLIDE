"""Recheck exactness and summarize pooled fresh-request metrics, with controls named explicitly."""
from pathlib import Path
import argparse,json,statistics
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'gen25/results'
def load(path):return list(map(json.loads,path.read_text().splitlines()))
def check(ok,msg):
    if not ok:raise ValueError(msg)
def groups(rows):
    group={}
    for r in rows:group.setdefault(r['case'],[]).append(r)
    return group
def compare(reference,rows):
    expected=groups(reference)
    measured=groups(rows)
    check(set(expected)==set(measured),'Incomplete prompt coverage')
    for name,values in expected.items():
        base=values[0]
        check(len(base['tokens'])==32 and base['reused']==0,'Not a fresh 32-token request')
        for r in values+measured[name]:
            check(all(r[k]==base[k] for k in ('sha','tokens','prompt_tokens','reused')),
                  f'Output mismatch in {name}')
            check(len(r['step_s'])==len(r['trace']) and r.get('initial_count',1)==1,'Bad decode log')
            if r.get('gpu'):
                check(not any(r['gpu'][field] for field in ('error','alias_failed','pin_failed','fallbacks')),
                      'Hardware fallback')
def score(rows):
    n=sum(len(r['tokens']) for r in rows)
    wall=sum(r['wall_s'] for r in rows)
    decode=sum(r['decode_s'] for r in rows)
    summary=dict(requests=len(rows),generated_tokens=n,post_first_tokens=n-len(rows),
                 decode_tps=(n-len(rows))/decode,wall_tps=n/wall,wall_s=wall,decode_s=decode,
                 first_s_mean=statistics.mean(r['first_s'] for r in rows),
                 worst_gap_s=max(r['max_gap_s'] for r in rows),
                 guessed=sum(r.get('guesses',0) for r in rows),accepted=sum(r.get('accepted',0) for r in rows),
                 draft_s=sum(r.get('draft_s',0) for r in rows))
    if all('peak' in r for r in rows):summary['peak_working_set']=max(r['peak'] for r in rows)
    if all(r.get('gpu') for r in rows):
        summary['mapped_weight_requests_incl_prefill']=sum(
            r['gpu']['weight_bytes']+r['gpu']['prefill_weights'] for r in rows)
        summary['pinned_file_bytes']=max(r['gpu']['pinned_bytes'] for r in rows)
        summary['max_projection_bytes']=max(r['bank']['peak_bytes'] for r in rows)
        summary['projection_misses']=sum(r['bank']['mismatches'] for r in rows)
        summary['projection_hits']=sum(r['bank']['hits'] for r in rows)
    return summary

def read_legacy(model):
    meta,*rows=load(ROOT/'gen23/results'/('parity'+model+'.jsonl'))
    return meta,[r for r in rows if 'case' in r and r['mode']=='scalar']
def report(name='spec3',candidate='draft',control=None):
    header,*rows=load(RESULTS/(name+'.jsonl'))
    a=header['options']
    plain_meta,legacy=read_legacy('70')
    small_meta,small=read_legacy('3b')
    check(a['model']==plain_meta['model'] and a['layers']==plain_meta['planned_layers'] and
          a['threads']==plain_meta['threads'] and a['tokens']==32,'Unmatched target settings')
    chosen=[r for r in rows if r['mode']==candidate]
    scalar=[r for r in rows if r['mode']=='scalar']
    compare(legacy,chosen)
    compare(legacy,scalar)
    modes={'gen23_70b_scalar':legacy,'gen23_3b_scalar':small,'accelerated_scalar':scalar,candidate:chosen}
    if control:
        h,*plain=load(RESULTS/(control+'.jsonl'))
        opts=h['options']
        check(opts['modes']==['plain'] and opts['context']==512 and
              all(opts[k]==a[k] for k in ('threads','layers','model','tokens')),'Unmatched independent process')
        for r in plain:r['case']=r['case'].removeprefix('ref_')
        compare(plain,chosen)
        modes['plain_now']=plain
    scores={k:score(v) for k,v in modes.items()}
    fractions={k:scores[candidate]['decode_tps']/s['decode_tps'] for k,s in scores.items() if k!=candidate}
    requested='mapped_weight_requests_incl_prefill'
    ratio=1-scores[candidate][requested]*len(scalar)/(scores['accelerated_scalar'][requested]*len(chosen))
    tasks={k:{m:score(groups(v)[k]) for m,v in modes.items()} for k in groups(chosen)}
    return dict(file=name,mode=candidate,independent=control,exact_on_observed_target_outputs=True,
        pooled=scores,decode_ratio=fractions,mapped_request_reduction_vs_accelerated_scalar=ratio,
        cases=tasks,notes=[
            'The 3B model is a speed reference with different weights and outputs.',
            'Working set includes shared file views. The accelerated scalar and draft paths share one process.',
            'Requested mapped bytes count kernel weight payloads, including prefill, not measured PCIe link traffic.',
            'Wall seconds are totals for each row. Divide by request count for a per-prompt mean.'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',default='spec3')
    p.add_argument('--candidate',default='draft')
    p.add_argument('--control')
    a=p.parse_args()
    data=report(a.input,a.candidate,a.control)
    (RESULTS/(a.input+'-summary.json')).write_text(json.dumps(data,indent=2))
    for mode,r in data['pooled'].items():
        print(f"{mode:24} {r['decode_tps']:.3f} t/s  {r['wall_s']/r['requests']:.2f} s/response")
    print(data['decode_ratio'])
