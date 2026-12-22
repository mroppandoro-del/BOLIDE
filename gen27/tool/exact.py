"""Start the exact CPU + GPU engine (../engine/serve.py) as a server the tool can use. Apache 2.0."""
import atexit, subprocess, sys, time, urllib.request
from pathlib import Path
import hardware, plan, tune

SERVE = Path(__file__).resolve().parents[1] / 'engine/serve.py'


class Exact:
    def __init__(self, binary, model, drafts, ctx, log, port=0, serve=SERVE, wait=600):
        draft = next((d for d in drafts if not d.head), None)               # trained heads need the target's hidden state, which this engine does not export
        self.port, args = port or tune.free_port(), ['--ctx', str(ctx)]
        self.config = plan.Config('exact engine', args, str(draft.path) if draft else '')
        self.log = open(log, 'w', encoding='utf8', errors='replace')
        self.p = subprocess.Popen([sys.executable, str(serve), str(model.path), '--server', str(binary), '--port', str(self.port), *args, *(['--draft', str(draft.path)] if draft else [])],
                                  stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **hardware.QUIET)
        atexit.register(self.stop); end = time.time() + wait
        while True:
            if self.p.poll() is not None: self.stop(); raise SystemExit(f'the exact engine cannot run this model here; see {log}')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{self.port}/health', timeout=2): return
            except OSError: pass
            if time.time() > end: self.stop(); raise SystemExit(f'the exact engine did not start in time; see {log}')
            time.sleep(0.25)

    def stop(self):
        atexit.unregister(self.stop)
        if self.p.poll() is None:
            # its tokenizer server is a child process, so end the whole tree on Windows
            if sys.platform == 'win32': subprocess.run(['taskkill', '/PID', str(self.p.pid), '/T', '/F'], capture_output=True, **hardware.QUIET)
            else: self.p.terminate()
            try: self.p.wait(15)
            except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()
        self.log.close()
