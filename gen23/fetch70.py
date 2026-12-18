"""Pinned, resumable Llama 3.3 70B IQ2_XXS GGUF fetcher. No remote code."""
from pathlib import Path
import argparse,hashlib,json,shutil,subprocess,time,os,threading
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parent.parent
DEST=ROOT/'.deps'/'70b'
NAME='Llama-3.3-70B-Instruct-IQ2_XXS.gguf'
MODEL=DEST/NAME
URL='https://huggingface.co/bartowski/Llama-3.3-70B-Instruct-GGUF/resolve/b6c5c9f176f3279204034e1d16d393105e95cb88/'+NAME
SIZE=19097390048
SHA='b9625ef8daa030849fc3a5c81fb1660c2a9c2aa677011577478d0e93045723ca'
STEP=32*1024**2
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(start):
    end=min(SIZE,start+STEP)
    part=DEST/f'{start}.chunk'
    if part.is_file() and part.stat().st_size==end-start:return part
    tmp=part.with_suffix('.part')
    for attempt in range(12):
        r=subprocess.run(['curl','-fsSL','--connect-timeout','25','--speed-limit','1024','--speed-time','90','--max-time','600','--range',f'{start}-{end-1}','-w','%{http_code}',URL,'-o',str(tmp)],capture_output=True,text=True)
        if not r.returncode and r.stdout=='206' and tmp.stat().st_size==end-start:
            tmp.replace(part)
            return part
        print('retry',start,attempt,r.returncode,r.stdout,r.stderr[-120:],flush=True)
        time.sleep(min(60,3*2**attempt))
    raise RuntimeError(f'Chunk failed at {start}. Rerun to resume.')
def main(workers):
    DEST.mkdir(exist_ok=True,parents=True)
    if MODEL.exists():
        if digest(MODEL)!=SHA:raise ValueError('Existing model hash differs')
        print('Verified',MODEL);return
    offsets=list(range(0,SIZE,STEP))
    pending=[];done=0
    for i in offsets:
        part=DEST/f'{i}.chunk'
        if part.is_file() and part.stat().st_size==min(STEP,SIZE-i):done+=part.stat().st_size
        else:pending.append(i)
    if shutil.disk_usage(DEST).free<2*SIZE-done+2**30:
        raise OSError('Need space for remaining chunks and joined model')
    before=done
    begin=time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        for f in as_completed([pool.submit(get,i) for i in pending]):
            done+=f.result().stat().st_size
            status=dict(bytes=done,total=SIZE,percent=round(100*done/SIZE,2),MBps=round((done-before)/(time.monotonic()-begin)/1e6,3))
            print(json.dumps(status),flush=True)
    tmp=DEST/'joining.tmp'
    sha=hashlib.sha256()
    with tmp.open('wb') as out:
        for i in offsets:
            data=(DEST/f'{i}.chunk').read_bytes()
            out.write(data);sha.update(data)
    if sha.hexdigest()!=SHA:raise ValueError('SHA-256 mismatch. Chunks retained.')
    tmp.replace(MODEL)
    for i in offsets:(DEST/f'{i}.chunk').unlink()
    print('Verified',SHA,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=8,choices=range(1,17))
    DEST.mkdir(exist_ok=True,parents=True)
    with DEST.joinpath('fetch70.lock').open('a+b') as lock:
        if os.name=='nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main(p.parse_args().workers)
