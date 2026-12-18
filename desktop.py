"""Local desktop chat. One isolated inference process per conversation."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

ROOT = Path(__file__).resolve().parent


class Chat:
    def __init__(self, root):
        self.root = root
        self.worker = None
        self.events = queue.Queue()
        self.path = ''
        root.title('BOLIDE   /   Local chat')
        root.geometry('820x650')
        root.minsize(560, 400)
        root.configure(bg='#112335', padx=18, pady=16)
        bar = tk.Frame(root, bg='#112335')
        bar.pack(fill='x')
        tk.Label(bar, text='BOLIDE', fg='#69e4c4', bg='#112335',
                 font=('Segoe UI', 16, 'bold')).pack(side='left')
        for title, action in [('New chat', self.reset), ('Open folder', lambda: self.pick(True)),
                              ('Open GGUF', self.pick)]:
            ttk.Button(bar, text=title, command=action).pack(side='right', padx=3)
        self.status = tk.StringVar(value='Open a local GGUF chat model to begin.')
        tk.Label(root, textvariable=self.status, bg='#112335', fg='#dce6ee',
                 anchor='w', pady=10).pack(fill='x')
        footer = tk.Frame(root, bg='#112335')
        footer.pack(side='bottom', fill='x', pady=(12, 0))
        self.button = tk.Button(footer, text='Send', command=self.send, width=10,
                                bg='#69e4c4', relief='flat', pady=10)
        self.button.pack(side='right', padx=(10, 0))
        self.box = tk.Text(footer, height=3, wrap='word', padx=10, pady=8, font=('Segoe UI', 11))
        self.box.pack(fill='x', expand=True)
        self.box.bind('<Return>', lambda e: None if e.state & 1 else self.enter())
        self.log = ScrolledText(root, wrap='word', bg='#f6f9fb', fg='#122839',
                                font=('Segoe UI', 11), padx=18, pady=14, state='disabled')
        self.log.pack(fill='both', expand=True)
        self.log.tag_config('label', foreground='#006859', font=('Segoe UI', 10, 'bold'))
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(60, self.poll)

    def enter(self):
        if self.button['text'] == 'Send':
            self.send()
        return 'break'

    def pick(self, folder=False):
        path = filedialog.askdirectory() if folder else filedialog.askopenfilename(
            filetypes=[('GGUF model', '*.gguf')])
        if path:
            draft = self.box.get('1.0', 'end-1c')
            self.path = path
            self.reset()
            self.box.insert('1.0', draft)

    def show(self, label, text):
        self.log.configure(state='normal')
        self.log.insert('end', label + '\n', 'label')
        self.log.insert('end', text + '\n\n')
        self.log.configure(state='disabled')
        self.log.see('end')

    def ready(self):
        self.button.configure(text='Send', command=self.send)
        self.status.set(Path(self.path).name + '    |    Enter to send, Shift+Enter for a new line'
                        if self.path else 'Open a local GGUF chat model to begin.')

    def stop(self):
        if self.worker:
            if self.worker.poll() is None:
                self.worker.terminate()
            self.worker = None
        self.ready()

    def cancel(self):
        self.stop()
        self.show('Session ended', 'Your next message starts a new conversation.')

    def close(self):
        self.stop()
        self.root.destroy()

    def reset(self):
        self.stop()
        self.log.configure(state='normal')
        self.log.delete('1.0', 'end')
        self.log.configure(state='disabled')
        self.box.delete('1.0', 'end')
        self.box.focus_set()

    def send(self):
        msg = self.box.get('1.0', 'end').strip()
        if not msg or self.worker and self.button['text'] == 'Stop':
            return
        if not self.path:
            self.status.set('Choose a model first.')
            return
        if msg in ('/new', '/exit'):
            return self.reset() if msg == '/new' else self.close()
        self.show('You', msg)
        self.box.delete('1.0', 'end')
        self.status.set('Generating...' if self.worker else 'Loading model and generating...')
        self.button.configure(text='Stop', command=self.cancel)
        try:
            if not self.worker:
                exe = Path(sys.executable)
                if exe.name.lower() == 'pythonw.exe':
                    exe = exe.with_name('python.exe')
                self.worker = subprocess.Popen(
                    [str(exe), '-u', 'gen25/launch.py', self.path, '--chat', '--json',
                     '--json-input', '--context', '2048', '--tokens', '256'],
                    cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    encoding='utf-8', errors='replace',
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            threading.Thread(target=self.answer, args=(self.worker, msg), daemon=True).start()
        except OSError as exc:
            self.stop()
            self.show('Could not start', str(exc))

    def answer(self, worker, msg):
        error = 'Model stopped. Check available memory and the installed backend.'
        try:
            worker.stdin.write(json.dumps(msg) + '\n')
            worker.stdin.flush()
            for line in worker.stdout:
                if line.startswith('Message too long') or line.startswith('Dropped older'):
                    self.events.put((worker, 'Context', line.strip()))
                    if line.startswith('Message too long'):
                        return
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    if line.strip():
                        error = line.strip()[-800:]
                    continue
                if isinstance(row, dict) and 'text' in row:
                    self.events.put((worker, 'Assistant', row['text'] or '(Empty reply)'))
                    return
        except (OSError, ValueError) as exc:
            error = str(exc)
        self.events.put((worker, 'Session failed', error))

    def poll(self):
        while not self.events.empty():
            worker, label, text = self.events.get()
            if worker is self.worker:
                self.show(label, text)
                if label == 'Session failed':
                    self.stop()
                elif label != 'Context' or text.startswith('Message too long'):
                    self.ready()
        self.root.after(60, self.poll)


if __name__ == '__main__':
    window = tk.Tk()
    Chat(window)
    window.mainloop()
