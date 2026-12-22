"""One question through `bolide.py run`, as a new user would ask it: tool, proxy, chat template and a real model."""
import argparse, subprocess, sys
from common import HERE, PLATFORM, SERVER, model_files, summary

a = argparse.ArgumentParser(); a.add_argument('--row', required=True); o = a.parse_args(); model = model_files(o.row)[0]
r = subprocess.run([sys.executable, '-X', 'utf8', str(HERE.parent / 'tool/bolide.py'), 'run', str(model), 'What is the capital of France? Answer in one sentence.', '--no-tune', '--server', str(SERVER)],
                   capture_output=True, text=True, encoding='utf8', timeout=900)
ok = r.returncode == 0 and 'Paris' in r.stdout
summary(f'### Tool answers a question: {o.row}, {PLATFORM}: {"ok" if ok else "FAILED"}\n\nAnswer: {r.stdout.strip()[:300]}' + ('' if ok else f'\n\nCode {r.returncode}. {r.stderr.strip()[-1200:]}'))
sys.exit(not ok)
