"""Download the pinned llama.cpp release for this platform and the pinned models, and check size and SHA-256.

    python fetch.py --llama --model llama3.2-1b
    python fetch.py --list                         print what would be used; downloads nothing
"""
import argparse, hashlib, shutil, subprocess, sys, tarfile, tempfile, zipfile
from pathlib import Path
from common import BIN, LLAMA, MODELS, PINS, PLATFORM, SERVER


def good(path, pin):
    if not path.is_file() or path.stat().st_size != pin['bytes']: return False
    with open(path, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest() == pin['sha256']


def download(url, path, pin):
    if good(path, pin): print('have', path.name, flush=True); return
    path.parent.mkdir(parents=True, exist_ok=True); part = path.with_name(path.name + '.part'); part.unlink(missing_ok=True)
    subprocess.run(['curl', '-sSL', '--fail', '--proto', '=https', '--proto-redir', '=https', '--retry', '8', '--retry-delay', '5', '--retry-all-errors',
                    '-o', str(part), url], check=True)
    if not good(part, pin): sys.exit(f'{path.name}: size or SHA-256 differs from pins.json')
    part.replace(path); print('ok  ', path.name, pin['sha256'], flush=True)


def unpack(archive):
    """Put the folder that holds llama-server at BIN."""
    with tempfile.TemporaryDirectory(dir=archive.parent) as tmp:
        if archive.suffix == '.zip':
            with zipfile.ZipFile(archive) as z: z.extractall(tmp)
        else:
            with tarfile.open(archive) as t: t.extractall(tmp, filter='data')
        src = next(Path(tmp).rglob(SERVER.name)).parent
        BIN.mkdir(parents=True)
        for f in list(src.iterdir()): shutil.move(f, BIN / f.name)


def main():
    a = argparse.ArgumentParser(); a.add_argument('--llama', action='store_true'); a.add_argument('--model', action='append', default=[], choices=PINS['models'])
    a.add_argument('--list', action='store_true'); o = a.parse_args()
    asset = LLAMA['assets'].get(PLATFORM)
    if o.list:
        print(PLATFORM, asset and asset['file'] or f'no {LLAMA["tag"]} CPU build published for this platform')
        for m, files in PINS['models'].items(): print(m, *(f'{f["file"]} {f["bytes"] / 1e9:.2f} GB' for f in files))
        return
    if o.llama:
        if not asset: sys.exit(f'llama.cpp {LLAMA["tag"]} has no CPU build for {PLATFORM}')
        if BIN.exists(): sys.exit(f'{BIN} exists; its origin is unknown, so it is not reused')
        archive = BIN.parent / 'dl' / asset['file']
        download(LLAMA['url'] + asset['file'], archive, asset); unpack(archive)
    for m in o.model:
        for f in PINS['models'][m]: download(f'https://huggingface.co/{f["repo"]}/resolve/{f["revision"]}/{f["file"]}', MODELS / f['file'], f)


if __name__ == '__main__': main()
