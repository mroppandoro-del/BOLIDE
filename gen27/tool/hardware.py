"""What this machine has. Standard library plus nvidia-smi if present. Apache 2.0."""
import ctypes, os, platform, re, subprocess, sys

QUIET = {'creationflags': 0x08000000} if sys.platform == 'win32' else {}   # no console window


def out(*cmd):
    try: return subprocess.run(cmd, capture_output=True, text=True, timeout=10, **QUIET).stdout
    except (OSError, subprocess.TimeoutExpired): return ''


def cores():
    """Physical cores."""
    logical = os.cpu_count() or 1
    if sys.platform == 'win32':
        size = ctypes.c_ulong(0); f = ctypes.windll.kernel32.GetLogicalProcessorInformation
        f(None, ctypes.byref(size)); buf = ctypes.create_string_buffer(size.value)
        entry = 32 if ctypes.sizeof(ctypes.c_void_p) == 8 else 24
        if f(buf, ctypes.byref(size)):   # the relationship field follows the mask; 0 means "one core"
            n = sum(buf.raw[i + ctypes.sizeof(ctypes.c_void_p)] == 0 for i in range(0, size.value, entry))
            return n or logical
    elif sys.platform == 'darwin': return int(out('sysctl', '-n', 'hw.physicalcpu') or logical)
    else:
        try: text = open('/proc/cpuinfo').read()
        except OSError: return logical
        pairs = set(re.findall(r'physical id\s*: (\d+).*?core id\s*: (\d+)', text, re.S))
        return len(pairs) or logical
    return logical


def ram_mib():
    if sys.platform == 'win32':
        class Status(ctypes.Structure):
            _fields_ = [('size', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(f'v{i}', ctypes.c_ulonglong) for i in range(7)]
        s = Status(); s.size = ctypes.sizeof(s); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.v0 >> 20
    return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') >> 20


def gpu():
    """First NVIDIA GPU, or None. Memory in MiB, as the driver sees it right now."""
    line = (out('nvidia-smi', '--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,display_active',
                '--format=csv,noheader,nounits').splitlines() or [''])[0].split(', ')
    if len(line) != 6: return None
    num = lambda s: int(s) if s.strip().isdigit() else 0
    return dict(name=line[0], total=num(line[1]), used=num(line[2]), free=num(line[3]), busy=num(line[4]), display=line[5] == 'Enabled')


def detect():
    return dict(cpu=platform.processor() or platform.machine(), cores=cores(), ram=ram_mib(), gpu=gpu())
