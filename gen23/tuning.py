"""Select a measured CPU thread count only for the calibrated model, host and placement."""
import json,platform,os,hashlib
from pathlib import Path
def fingerprint():
    return hashlib.sha256(repr((platform.machine(),platform.processor(),os.cpu_count(),
        os.environ.get('PROCESSOR_IDENTIFIER'))).encode()).hexdigest()
def select(path,model,pl,context,default=6):
    try:
        rows=list(map(json.loads,Path(path).read_text().splitlines()))
        first,last=rows[0],rows[-1]
        if first.get('cpu_id')!=fingerprint() or first['model']!=model.name:return default
        if first['context']!=context or any(first[k]!=pl[k] for k in ('planned_layers','gpu_total','host_weight_bytes')):return default
        n=int(last['recommended_threads'])
        matches=[r for r in rows[1:-1] if r.get('threads')==n]
        if len(matches)>=2 and all(r['token_match'] and r['logit_match'] for r in matches) and 1<=n<=16:return n
    except (OSError,IndexError,KeyError,TypeError,ValueError):pass
    return default
