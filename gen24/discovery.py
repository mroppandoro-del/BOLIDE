"""Model and hardware discovery without initializing an inference context."""
from pathlib import Path
import sys,re,hashlib,subprocess,collections
import psutil
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'gen23'),str(ROOT/'gen22')]
MiB=1<<20
def parts(path):
    match=re.fullmatch(r'(.+)-(\d{5})-of-(\d{5})\.gguf',path.name,re.I)
    if not match:return [path]
    base,index,total=match.groups()
    if not 1<=int(index)<=int(total)<=4096:raise ValueError('Invalid shard numbering')
    files=[path.with_name(f'{base}-{i:05d}-of-{total}.gguf') for i in range(1,int(total)+1)]
    for file in files:
        if not file.is_file():raise FileNotFoundError(file)
    return files

def metadata(files):
    from layout import inspect
    shared={}
    for i,path in enumerate(files):
        local={}
        item=inspect(path,inherit=shared,capture=local)
        if local.get('split.count',1)!=len(files) or local.get('split.no',0)!=i:
            raise ValueError('Inconsistent split metadata')
        if not i:
            shared=local
            info=item
            continue
        if (item['architecture']!=info['architecture'] or len(item['layers'])!=len(info['layers'])
            or item['vocab_hash']!=info['vocab_hash'] or item['other'].keys() & info['other'].keys()):
            raise ValueError('Incompatible shards')
        for key in ('bytes','parameters','header'):info[key]+=item[key]
        info['layers']=[a+b for a,b in zip(info['layers'],item['layers'])]
        info['other'].update(item['other'])
        info['quant_bytes']=dict(collections.Counter(info['quant_bytes'])+collections.Counter(item['quant_bytes']))
    return info

def native_available():
    if sys.platform!='win32':return False
    from runtime import DLL,ABI
    try:return (DLL/'cuda_v12/ggml-cuda.dll').is_file() and hashlib.sha256((DLL/'libllama.dll').read_bytes()).hexdigest()==ABI
    except OSError:return False

def discover(a):
    path=a.model.expanduser().resolve()
    if path.is_dir():
        if not (path/'config.json').is_file() or not any(path.glob('*.safetensors')):
            raise ValueError('Expected local Transformers configuration and SafeTensors')
        return path,dict(engine='hf',device=a.device,bytes=sum(f.stat().st_size for f in path.glob('*.safetensors')))
    if not path.is_file() or path.suffix.lower()!='.gguf':raise ValueError('Expected a GGUF file or Transformers directory')
    files=parts(path)
    path=files[0]
    try:info=metadata(files)
    except (KeyError,ImportError) as exc:
        print('Generic GGUF fallback. Metadata field or dependency unavailable:',exc,file=sys.stderr)
        info=None
    if a.device not in ('cpu','cuda','auto'):raise ValueError('Use --device auto and --layers for a portable GGUF accelerator build')
    engine='portable'
    gpu=None
    layers=a.layers or 0
    available=psutil.virtual_memory().available
    if a.device=='cpu' and layers:raise ValueError('CPU mode requires zero GPU layers')
    if a.device!='cpu' and a.layers is None and info and info['architecture'] in ('llama','qwen2') and native_available():
        from placement import plan
        try:
            gpu=plan(info,((a.context+255)//256)*256,a.budget)
            layers=gpu['planned_layers']
            engine='native'
        except (subprocess.SubprocessError,OSError,MemoryError,IndexError,ValueError):pass
    if engine=='portable' and a.layers is None and a.device!='cpu':
        sys.path.extend([str(ROOT/'.deps/ggufcpu'),str(ROOT/'.deps/portable')])
        import llama_cpp
        if llama_cpp.llama_supports_gpu_offload():layers=-1
    if a.device=='cuda' and not layers:raise RuntimeError('No GPU offload available')
    size=sum(f.stat().st_size for f in files)
    kv=info['kv_per_layer_token']*len(info['layers'])*((a.context+255)//256)*256 if info else None
    return path,dict(engine=engine,shards=len(files),bytes=size,architecture=info and info['architecture'],
        parameters=info and info['parameters'],estimated_kv=kv,layers=layers,placement=gpu,
        available_ram=available,formats=info and info['quant_bytes'])
