"""Optional CPU and cooperative GPU scheduling for the universal GGUF launcher."""
from pathlib import Path
import hashlib,json,os,sys,platform,subprocess
import psutil

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'gen24'))
from bolide import main,choose
from discovery import MiB

def identity(path,r,a):
    # The CUDA and CPU implementations are version-bound, as is the native binding.
    from discovery import parts
    from runtime import ABI,DLL
    def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
    libs=[ROOT/'.deps/g25/iq.dll',ROOT/'.deps/g25/backend.dll',DLL/'ggml.dll',
          DLL/'ggml-base.dll',DLL/'ggml-cpu-haswell.dll',ROOT/'gen25/project.cu',
          ROOT/'gen23/runtime.py',ROOT/'gen25/extension.py']
    info=dict(files=[(str(file),file.stat().st_size,file.stat().st_mtime_ns) for file in parts(path)],
              layers=r['layers'],cpu=platform.processor(),os=platform.platform(),count=os.cpu_count(),
              abi=ABI,build=[digest(f) for f in libs],context=a.context,
              env={k:os.environ.get(k) for k in ('GGML_CPU_TILED_MM','GGML_CPU_TILED_MM_FORCE','CUDA_VISIBLE_DEVICES')},
              gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True))
    return hashlib.sha256(json.dumps(info).encode()).hexdigest()

def certified_id(key):
    return ROOT/'gen25/profiles'/(key+'.json')

def read_certificate(key):
    try:
        record=json.loads(certified_id(key).read_text())
        if (record['key']!=key or record['tested']<2 or record['exact'] is not True or
            not isinstance(record['threads'],int) or not 1<=record['threads']<=(os.cpu_count() or 1)):return {}
        return record
    except (ValueError,OSError,KeyError,TypeError):return {}

class Accelerator:
    register=None
    split=None
    bank=None
    draft=None
    policy=None
    def options(self,p):
        g=p.add_mutually_exclusive_group()
        g.add_argument('--iq',choices=['auto','off','rust','split','batch'],default='auto',
            help='auto uses a locally validated CPU kernel. split and batch explicitly enable mapped GPU reads.')
        g.add_argument('--fast',action='store_true',
            help='Allow locally validated cooperative CUDA. Uses the regular route on unsupported models.')
        p.add_argument('--pin-mib',type=int,default=4096,help='Maximum existing mapped weights to pin for split mode')
        p.add_argument('--verify',choices=['lookup','guarded','draft'],
             help='Verify guesses using temporary projections and the original scalar graph')
        p.add_argument('--draft',type=Path,help='Local GGUF with the same tokenizer for guarded or draft verification')
        p.add_argument('--depth',type=int,choices=range(1,7),default=3)
        p.add_argument('--bank-mib',type=int,default=160,help='Limit temporary projection storage to this size')
    def prepare(self,path,r,a):
        if not 1<=a.pin_mib<=8192:raise ValueError('Expected --pin-mib in 1..8192')
        if not 1<=a.bank_mib<=512:raise ValueError('Expected --bank-mib in 1..512')
        if a.draft and not a.verify:a.verify='guarded'
        if a.verify=='lookup' and a.draft:raise ValueError('Lookup does not need a draft model')
        if a.verify=='draft' and not a.draft:raise ValueError('Specify a local --draft GGUF')
        if a.verify and (a.tune or a.benchmark):raise ValueError('Run calibration separately from verification')
        self.args=a
        self.supported=r['engine']=='native' and bool((r.get('formats') or {}).get('IQ2_XXS'))
        if not self.supported and (a.verify or a.iq in ('split','rust','batch')):
            raise ValueError('This option requires a native GGUF containing IQ2_XXS weights')
        if a.verify:
            if a.iq=='off':raise ValueError('Verification requires the native acceleration path')
            if a.iq=='auto':a.iq='batch' if a.fast else 'rust'
            if any(k in os.environ for k in ('GGML_CPU_TILED_MM','GGML_CPU_TILED_MM_FORCE')):
                raise ValueError('Verification needs the default GGML_CPU_TILED_MM settings')
            a.full_context=True
            r['verification']=a.verify
            r['bank_limit_mib']=a.bank_mib
        if a.draft:
            from discovery import metadata,parts
            files=parts(a.draft.expanduser().resolve())
            a.draft=files[0]
            small=metadata(files)
            target=metadata(parts(path))
            if not target.get('vocab_hash') or target['vocab_hash']!=small['vocab_hash']:
                raise ValueError('Target and draft tokenizers differ')
            r['draft_model']=a.draft.name
            r['estimated_draft_bytes']=small['bytes']+small['kv_per_layer_token']*len(small['layers'])*((a.context+255)//256)*256
            if r['placement']['estimated_ram_left']<r['estimated_draft_bytes']+(a.bank_mib+1024)*MiB:
                raise MemoryError('Insufficient draft headroom')
    def resolve(self,path,r,a,n,file):
        self.tune_file=file
        r['iq_path']='standard'
        if not self.supported or a.iq=='off':return n
        try:
            key=identity(path,r,a)
            record=read_certificate(key)
            selected=a.iq
            manual='--threads' in [v.split('=')[0] for v in sys.argv]
            if selected=='auto':
                if manual and a.threads!=record.get('threads'):return a.threads
                if a.fast and record.get('batch') is True:selected='batch'
                elif record.get('rust') is True:selected='rust'
                else:return n
            if selected=='batch' and any(k in os.environ for k in ('GGML_CPU_TILED_MM','GGML_CPU_TILED_MM_FORCE')):
                raise ValueError('Batch mode needs the default GGML_CPU_TILED_MM settings')
            if a.plan:
                from extension import HASH
                from runtime import DLL
                if any(hashlib.sha256((DLL/k).read_bytes()).hexdigest()!=v for k,v in HASH.items()):raise ValueError('Backend version changed')
            else:
                from extension import Extension
                self.register=Extension()
        except (ValueError,ImportError,OSError,AttributeError,RuntimeError,subprocess.SubprocessError) as err:
            if a.iq!='auto':raise
            print(f'Native optimization unavailable. {err}',file=sys.stderr)
            return n
        self.path=path
        r['iq_path']=selected
        r['iq_profile']=key
        if selected in ('split','batch'):r['pin_limit_mib']=a.pin_mib
        if record and not a.tune and not manual:
            rec=record.get('threads')
            if isinstance(rec,int) and 1<=rec<=(os.cpu_count() or 1):n=rec
        if manual:n=a.threads
        self.tune_file=file.with_name(key+'-'+r['iq_path']+'-'+str(a.threads)+'.json')
        if self.tune_file.is_file() and not a.tune and not manual:
            observations=json.loads(self.tune_file.read_text())['samples']
            n=choose({int(k):v for k,v in observations.items()},a.threads)
        r['active_timing_profile']=self.tune_file.name
        return n
    def configure(self,stack,m,r,a):
        if self.register is None:return
        self.register.select(12,1)
        self.register.chunk(48)
        if r['iq_path'] in ('split','batch'):
            from split import Split
            # Cap host registration separately from VRAM. These are existing file pages.
            pin=min(a.pin_mib,max(0,(r['available_ram']//MiB-2048)//4))
            if pin<64:raise MemoryError('Insufficient mapped memory headroom')
            self.split=stack.enter_context(Split(self.register,28,16,pin,r['iq_path']=='batch',self.path))
            if self.split.set_split(28,23):raise RuntimeError('Could not configure CPU/GPU row split')
            r['pin_limit_mib']=pin
        if a.verify:
            from bank import Bank
            if psutil.virtual_memory().available<(a.bank_mib+1024)*MiB:
                raise MemoryError('Insufficient verification headroom')
            self.bank=Bank(self.register,a.bank_mib)
        if a.draft:
            from runtime import Runner
            self.draft=stack.enter_context(Runner(m.api,a.draft,0,a.context,min(6,r['threads'])))
    def generation(self):
        if self.bank is None:return {}
        if self.args.verify=='guarded':
            from forecast import Forecast
            self.policy=Forecast()
        return dict(mode=self.args.verify,depth=self.args.depth,verifier=self.bank,
                    draft=self.draft,policy=self.policy)
    def record(self,row):
        if self.register is not None:row['iq_cpu']=self.register.stats()
        if self.split is not None:row['iq_gpu']=self.split.stats()
        if self.bank is not None:row['projection_cache']=self.bank.stats()
        if self.policy is not None:row['forecasts']=self.policy.trace

if __name__=='__main__':
    try:main(Accelerator())
    except (ImportError,ValueError,RuntimeError,MemoryError,OSError) as exc:
        sys.exit(f'BOLIDE could not complete this request. {exc}')
