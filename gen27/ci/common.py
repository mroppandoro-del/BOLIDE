"""Shared by the CI scripts: paths, pins, platform name, CPU name, job summary. Standard library only."""
import json, os, platform, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PINS = json.loads((HERE / 'pins.json').read_text('utf8'))
LLAMA = PINS['llama.cpp']
BIN = ROOT / f'.deps/llamacpp-{LLAMA["tag"]}/bin'          # where gen27/engine and gen27/tool look for it
MODELS = HERE / 'models'                                   # inside the workspace and relative, so one cache serves every OS
ARCH = {'amd64': 'x64', 'x86_64': 'x64', 'arm64': 'arm64', 'aarch64': 'arm64'}.get(platform.machine().lower(), platform.machine())
PLATFORM = f'{sys.platform}-{ARCH}'
SERVER = BIN / ('llama-server.exe' if os.name == 'nt' else 'llama-server')


def model_files(name): return [MODELS / f['file'] for f in PINS['models'][name]]


def cpu_name():
    try:
        if sys.platform == 'win32':
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
                return winreg.QueryValueEx(k, 'ProcessorNameString')[0].strip()
        if sys.platform == 'darwin': return subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
        info = dict(line.split(':', 1) for line in subprocess.check_output(['lscpu'], text=True, env={**os.environ, 'LC_ALL': 'C'}).splitlines() if ':' in line)
        return ' '.join(info[k].strip() for k in ('Vendor ID', 'Model name') if k in info)
    except (OSError, subprocess.SubprocessError): return platform.processor() or 'unknown'


def host():
    """RUNNER_NAME is left out on purpose; the image version explains most differences between two runs."""
    return dict(platform=PLATFORM, cpu=cpu_name(), logical_cpus=os.cpu_count(), os=platform.platform(), image=os.environ.get('ImageVersion', ''), commit=os.environ.get('GITHUB_SHA', ''))


def summary(text):
    print(text, flush=True)
    path = os.environ.get('GITHUB_STEP_SUMMARY')
    if path:
        with open(path, 'a', encoding='utf8') as f: f.write(text + '\n\n')
        lines = [x for x in text.splitlines() if x.strip() and not x.startswith('| ---')]      # and as annotations, which can be read without signing in
        for i in range(0, min(len(lines), 60), 20): print(f'::notice title={lines[0].strip("# ")} ({i // 20 + 1})::' + '%0A'.join(x.replace('%', '%25') for x in lines[i:i + 20]), flush=True)


def table(head, rows): return '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in (head, ['---'] * len(head), *rows))
