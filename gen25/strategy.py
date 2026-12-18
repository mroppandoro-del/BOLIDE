"""Experimental per-width placement. The direct mapping is guarded before every eval."""
from extension import Extension
from kernel_tools import TMP,bind,c
from runtime import Runner,P,I
from collections import defaultdict
import statistics,json

class Experimental(Extension):
    def __init__(self):
        super().__init__()
        self.bridge=c.CDLL(str(TMP/'research.dll'))
        self.select=bind(self.bridge,'b_mode',None,I,I)
        self.chunk=bind(self.bridge,'b_chunk',None,I)
        self.counters=bind(self.bridge,'b_stats',None,P,I)
        self.small=bind(self.bridge,'b_short',None,P)

class GuardedRunner(Runner):
    guarded_inputs=True
    schedule=None
    def eval(self,ids,all_rows=False):
        if self.schedule is not None:self.schedule.before_eval(len(ids))
        return super().eval(ids,all_rows)

def select(rows):
    # Prefer lower traffic within 2% of the fastest observed median.
    cost=defaultdict(lambda:defaultdict(list))
    controls={}
    for r in rows:
        width=r['width']
        pair=tuple(r['split'])
        if not r['bit_exact'] or r['gpu']['error']:raise ValueError('Failed sweep')
        if pair==(-1,-1):controls[width]=r['sha']
        elif (len(pair)==2 and all(1<=f<=60 for f in pair) and
              r['sha']==controls.get(width) and not (r['gpu']['pin_failed'] or r['gpu']['alias_failed'])):
            cost[width][pair].append(r['time'])
    choices={}
    for width,observations in cost.items():
        candidates={k:statistics.median(t) for k,t in observations.items() if len(t)>=2}
        if not candidates:continue
        ceiling=min(candidates.values())*1.02
        choices[width]=min((k for k,t in candidates.items() if t<=ceiling),key=lambda k:(sum(k),k))
    if 1 not in choices:raise ValueError('Missing scalar calibration')
    return choices

def read_schedule(path,model,layers,threads):
    head,*rows=map(json.loads,path.read_text().splitlines())
    opts=head['options']
    if (opts['model'],opts['layers'],opts['threads'])!=(model.name,layers,threads):
        raise ValueError('Use a row sweep from the selected configuration')
    return select(rows)
