"""Create a source and results bundle, excluding local weights, executables and timing profiles."""
from pathlib import Path
import zipfile,hashlib,json
root=Path(__file__).resolve().parents[1]
archive=root/'BOLIDE-Generation25.zip'
def sources():
    if (root/'gen25/.gitignore').exists():
        yield root/'gen25/.gitignore'
    else:
        for name in ('LICENSE','desktop.py','Install.cmd','Start-BOLIDE.cmd','.gitattributes','.gitignore','README.md','PUBLISHING.md','NATIVE.md','BENCHMARKS.md'):yield root/name
    for name in ('Bolide.cmd','Bolide-Fast.cmd','Bolide-Chat.cmd','gen22/portable.py'):
        yield root/name
    for name in ('runtime.py','fetch70.py','placement.py','portable_backend.py','layout.py','controller.py',
                 'decode.py','run.py','parity.py','tuning.py','requirements.txt','test_decode.py'):
        yield root/'gen23'/name
    for name in ('layout.json','calibrate70.jsonl','parity3b.jsonl','parity70.jsonl','parity3b.log','parity70.log'):
        yield root/'gen23/results'/name
    for name in ('bolide.py','measure.py','discovery.py','aligned.py','test_bolide.py','report.py','conversation.py'):
        yield root/'gen24'/name
    for label in ('q8','llama3','qwen7','llama70'):
        for ending in ('.jsonl','-compact.jsonl','-compact.log','-full.jsonl','-full.log'):
            yield root/'gen24/results'/(label+ending)
    for path in sorted((root/'gen25').rglob('*')):
        if path.name.startswith('chat-') and path.suffix in ('.txt','.log'):continue
        if any(d in path.parts for d in ('profiles','__pycache__')):continue
        if path.is_file() and path.suffix in ('.py','.cmd','.ps1','.c','.h','.cu','.rs','.md','.txt',
                                               '.jsonl','.json','.log','.csv','.toml'):
            yield path

def package():
    checks={}
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as dest:
        for path in sources():
            name=path.relative_to(root).as_posix()
            if name in ('gen25/README.md','gen25/PUBLISHING.md','gen25/.gitignore','gen25/NATIVE.md','gen25/BENCHMARKS.md'):name=path.name
            data=path.read_bytes()
            if name.endswith('.jsonl'):
                # Older microbenchmark metadata includes an absolute local filename.
                data=data.replace(json.dumps(str(root))[1:-1].encode()+b'\\\\',b'')
            checks[name]=hashlib.sha256(data).hexdigest()
            info=zipfile.ZipInfo(name)
            info.compress_type=zipfile.ZIP_DEFLATED
            dest.writestr(info,data)
        dest.writestr(zipfile.ZipInfo('MANIFEST.sha256'),''.join(f'{h}  {n}\n' for n,h in checks.items()))
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('Archive CRC failure')
        for name,sha in checks.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=sha:raise ValueError('Manifest mismatch')
    print(archive.name,len(checks),archive.stat().st_size,hashlib.sha256(archive.read_bytes()).hexdigest())
if __name__=='__main__':package()
