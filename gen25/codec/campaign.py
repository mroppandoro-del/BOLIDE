"""Pack real source files to a temporary archive and verify each independently."""
import argparse,json,shutil,sys,tempfile
from archive import ROOT,Archive,encode
sys.path.insert(0,str(ROOT/'gen23'))
from fetch70 import MODEL,SHA
from pathlib import Path

def run(path,jobs):
    scratch=ROOT/'.deps/g25'
    if shutil.disk_usage(scratch).free<path.stat().st_size+(3<<30):raise OSError('Insufficient temporary disk space')
    with tempfile.TemporaryDirectory(prefix='frame-test-',dir=scratch) as tmp:
        dst=Path(tmp)/'weights.b25'
        r=encode(path,dst,jobs,baseline=True)
        archive=Archive(dst)
        with path.open('rb') as f:
            k=len(archive.entries)//2
            f.seek(sum(x[3] for x in archive.entries[:k]))
            if f.read(archive.entries[k][3])!=archive.block(k):raise ValueError('Random access mismatch')
        check=archive.restore(jobs=jobs)
        if check['sha256']!=r['sha256'] or (path==MODEL and r['sha256']!=SHA):
            raise ValueError('Unexpected restored hash')
        print(json.dumps(dict(**r,verification=check)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--models',type=Path,nargs='+')
    a=p.parse_args()
    deps=ROOT/'.deps'
    paths=a.models or [deps/'smol-q8.gguf',*sorted((deps/'smol-hf').glob('*.safetensors')),
          Path.home()/'Downloads/Llama-3.2-3B-Instruct-Q4_K_S.gguf',
          *sorted(deps.glob('qwen2.5-7b-instruct-q4_k_m-*.gguf')),MODEL]
    for path in paths:run(path.resolve(),a.jobs)
