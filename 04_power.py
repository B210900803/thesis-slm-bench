"""Эрчим хүч хэмжих туслах модуль.
  GPU: NVIDIA NVML (nvidia-smi-тэй ижил эх үүсвэр), 0.1 с тутам чадлыг уншиж интегралчилна.
  CPU: Intel RAPL (/sys/class/powercap), боломжтой үед л. Colab/WSL/Mac дээр ихэвчлэн байхгүй.
NVIDIA GPU-гүй машин дээр import хийхэд алдаа гарахгүй (lazy init).
"""
import glob, threading, time

_NVML = None


def _nvml():
    global _NVML
    if _NVML is None:
        import pynvml
        pynvml.nvmlInit()
        _NVML = pynvml
    return _NVML


def gpu_count():
    try:
        return _nvml().nvmlDeviceGetCount()
    except Exception:
        return 0


def gpu_watts(gpus):
    nv = _nvml()
    return sum(nv.nvmlDeviceGetPowerUsage(nv.nvmlDeviceGetHandleByIndex(i)) / 1000.0 for i in gpus)


class PowerMeter:
    """with PowerMeter([0]) as pm: ...   ->  pm.j (Жоуль), pm.sec"""

    def __init__(self, gpus=(0,), interval=0.1):
        self.gpus, self.interval = list(gpus), interval

    def __enter__(self):
        self.j, self._run = 0.0, True
        self.t0 = self._last = time.perf_counter()

        def loop():
            while self._run:
                time.sleep(self.interval)
                now = time.perf_counter()
                self.j += gpu_watts(self.gpus) * (now - self._last)
                self._last = now

        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._run = False
        self._t.join()
        self.sec = time.perf_counter() - self.t0


def _avg_watts(gpus, sec):
    with PowerMeter(gpus) as p:
        time.sleep(sec)
    return p.j / p.sec


def idle_power(gpus=(0,), sec=30, settle_window=5.0, tol_w=1.0, max_wait=180.0, verbose=True):
    """Ачаалалгүй үеийн дундаж чадал (Вт).
    Ачааллын дараа GPU хэсэг хугацаанд өндөр чадалтай үлддэг (clock/P-state буурахгүй) тул
    эхлээд дараалсан 2 цонхны чадал tol_w-ээс бага зөрөх хүртэл хүлээж, ДАРАА нь sec секунд хэмжинэ."""
    t0, prev = time.perf_counter(), _avg_watts(gpus, settle_window)
    while time.perf_counter() - t0 < max_wait:
        cur = _avg_watts(gpus, settle_window)
        if abs(cur - prev) < tol_w:
            break
        prev = cur
    else:
        if verbose:
            print(f"АНХААР: GPU {max_wait:.0f} с-д тогтворжсонгүй (сүүлийн {prev:.1f} Вт)")
    w = _avg_watts(gpus, sec)
    if verbose:
        print(f"Idle тогтворжсон: {time.perf_counter() - t0 - sec:.0f} с хүлээв, idle = {w:.1f} Вт")
    return w


class RaplMeter:
    """CPU package-ийн эрчим хүч (Ж). available=False бол хэмжих боломжгүй."""

    def __init__(self):
        self.files = sorted(glob.glob("/sys/class/powercap/intel-rapl:[0-9]/energy_uj"))
        self.available = bool(self.files) and all(self._read(f) is not None for f in self.files)

    @staticmethod
    def _read(f):
        try:
            with open(f) as fh:
                return int(fh.read())
        except (OSError, ValueError):
            return None

    def __enter__(self):
        self.start = [self._read(f) for f in self.files] if self.available else []
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.sec = time.perf_counter() - self.t0
        if self.available:
            end = [self._read(f) for f in self.files]
            self.j = sum(max(e - s, 0) for s, e in zip(self.start, end)) / 1e6
        else:
            self.j = None
