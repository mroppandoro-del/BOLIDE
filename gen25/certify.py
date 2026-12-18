"""Run matched scalar benchmarks in independent processes and gate local acceleration."""
from launch import ROOT,identity,certified_id
from discovery import discover
import argparse,json,os,subprocess,sys,time,math,hashlib
from pathlib import Path

HERE=ROOT/'gen25'
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def load_measurement(path,key,mode):
    head,*rows=map(json.loads,path.read_text().splitlines())
    opts=head['options']
    if (head.get('key')!=key or opts.get('direct') or opts['modes']!=[mode] or opts['kernel']!=12 or opts['chunk']!=48 or
        opts['tokens']<5 or opts['repeats']<1 or len(set(opts['cases']))<2):
        raise ValueError(f'Invalid or stale settings in {path.name}')
    if mode=='batch' and (opts['short'],opts['wide'],opts['min_mb'],opts['mib'])!=(28,23,16,4096):
        raise ValueError('Cooperative settings differ from the launcher')
    samples={}
    for r in rows:
        k=(r['case'],r['repeat'])
        if k in samples or not r['matched'] or r['path']!=mode or r['reused'] or r['mode']!='scalar':
            raise ValueError('Mixed, repeated or non-fresh results')
        if (len(r['tokens'])<2 or len(r['tokens'])>opts['tokens'] or r['initial_count']!=1 or len(r['sha'])!=64 or
            not all(math.isfinite(r[f]) and r[f]>0 for f in ('wall_s','first_s','decode_s'))):
            raise ValueError('Incomplete or invalid timing')
        if mode=='plain' and (r['cpu'] or r['gpu']):raise ValueError('Unisolated plain backend')
        if mode!='plain' and not r['cpu']['calls']:raise ValueError('CPU extension was not exercised')
        if mode=='rust' and r['gpu']:raise ValueError('Unexpected cooperative split')
        if mode=='batch' and (not r['gpu']['launches'] or any(r['gpu'][v] for v in
                             ('error','fallbacks','alias_failed','pin_failed'))):
            raise ValueError('GPU route unavailable or incomplete')
        samples[k]=r
    if set(samples)!={(name,i) for name in opts['cases'] for i in range(opts['repeats'])}:
        raise ValueError('Missing prompt results')
    if mode=='batch' and not any(r['gpu']['prefill_launches'] for r in rows):
        raise ValueError('No GPU prefill')
    return opts,samples

def summary(rows):
    total=lambda f:sum(r[f] for r in rows.values())
    generated=sum(len(r['tokens']) for r in rows.values())
    return dict(outputs=generated,decode_tps=(generated-len(rows))/total('decode_s'),
        total_tps=generated/total('wall_s'),wall_s=total('wall_s'),first_s=total('first_s'),
        decode_s=total('decode_s'),peak_working_set=max(r['peak'] for r in rows.values()))

def judge(reference,candidate):
    if set(reference)!=set(candidate):raise ValueError('Mismatched prompts')
    for k,r in reference.items():
        if any(r[f]!=candidate[k][f] for f in ('tokens','sha','raw','prompt_tokens','eog')):
            raise ValueError(f'Token or float32 logit mismatch for {k}')
    old,new=summary(reference),summary(candidate)
    return new['first_s']<=old['first_s'] and all(new[k]<=old[k]*.97 for k in ('wall_s','decode_s'))

def evaluate(paths,key,threads):
    old_opts,old=load_measurement(paths['plain'],key,'plain')
    if threads!=old_opts['threads']:raise ValueError('Thread count differs')
    bench={'plain':summary(old)}
    cert=dict(key=key,threads=threads,tested=len(old),exact=True,rust=False,batch=False,bench=bench,
              results={name:digest(path) for name,path in paths.items()})
    for name,path in paths.items():
        if name=='plain':continue
        opts,rows=load_measurement(path,key,name)
        if {**old_opts,'modes':[name]}!=opts:raise ValueError('Run options differ')
        cert[name]=judge(old,rows)
        bench[name]=summary(rows)
    return cert

def main():
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('--threads',type=int,default=min(12,os.cpu_count() or 1))
    p.add_argument('--tokens',type=int,default=8)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--budget',type=int,default=3000)
    p.add_argument('--context',type=int,default=512)
    p.add_argument('--batch',action='store_true',help='Also measure the mapped CUDA route')
    p.add_argument('--cases',nargs='+',default=['short','explain','code','chat','story','seven'])
    p.add_argument('--directory',type=Path)
    p.add_argument('--evaluate',action='store_true',help='Evaluate existing raw measurements')
    p.set_defaults(device='auto',layers=None)
    a=p.parse_args()
    if a.tokens<5 or len(set(a.cases))<2 or not 1<=a.threads<=(os.cpu_count() or 1):p.error('Invalid settings')
    model,r=discover(a)
    if r['engine']!='native' or not r['formats'].get('IQ2_XXS'):p.error('Requires an eligible native IQ2 GGUF')
    if r['placement']['estimated_ram_left']<1024**3:p.error('Insufficient host memory headroom')
    key=identity(model,r,a)
    if a.evaluate and not a.directory:p.error('Specify --directory for --evaluate')
    dest=a.directory or HERE/'results'/time.strftime('calibration-%Y%m%d-%H%M%S')
    dest.mkdir(exist_ok=True,parents=True)
    modes=['plain','rust']+(['batch'] if a.batch else [])
    paths={mode:dest/(mode+'.jsonl') for mode in modes}
    for mode,path in paths.items():
        if a.evaluate:continue
        print(f'Measuring {mode} at {r["layers"]} GPU units',flush=True)
        cmd=[sys.executable,'-u',str(HERE/'fresh.py'),'--model',str(model),'--threads',str(a.threads),
             '--tokens',str(a.tokens),'--layers',str(r['layers']),'--context',str(a.context),
             '--repeats',str(a.repeats),'--mib','4096','--modes',mode,'--cases',*a.cases]
        with path.open('xb') as out,path.with_suffix('.log').open('xb') as log:
            subprocess.run(cmd,check=True,stdout=out,stderr=log)
    if key!=identity(model,r,a):raise RuntimeError('Configuration changed during test')
    result=evaluate(paths,key,a.threads)
    profile=certified_id(key)
    profile.parent.mkdir(exist_ok=True)
    tmp=profile.with_suffix(f'.{os.getpid()}.tmp')
    report=json.dumps(result,indent=2)
    tmp.write_text(report)
    tmp.replace(profile)
    (dest/'summary.json').write_text(report)
    print(report)
if __name__=='__main__':main()
