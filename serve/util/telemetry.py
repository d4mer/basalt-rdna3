"""Hardware readings for GET /metrics, sampled once a second on a background thread.

GPU readings come from NVML through ctypes (NVIDIA) or from the kernel's sysfs (AMD); CPU, RAM and disk from
psutil, falling back to /proc (no disk rate). Unreadable values are None and never stop the server.
"""
from __future__ import annotations

import collections
import ctypes
import os
import platform
import sys
import threading
import time

HISTORY = 60


# ------------------------------------------------------------------------------------------------ NVML
_nvml_lock = threading.Lock()
_nvml_lib = None
_nvml_ready = False


def _load_nvml():
    """Load and initialize the NVML shared library once per process; None when unavailable."""
    global _nvml_lib, _nvml_ready
    with _nvml_lock:
        if _nvml_ready:
            return _nvml_lib
        names = ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        if sys.platform == "win32":
            # Windows ships NVML as nvml.dll (System32); the .so names never load there, which left
            # /metrics with an empty gpus list and the dashboard showing "No GPU readings".
            names = ["nvml.dll"]
            nvml_dll = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "nvml.dll")
            if os.path.exists(nvml_dll):
                names.insert(0, nvml_dll)
        lib = None
        for n in names:
            try:
                lib = ctypes.CDLL(n)
                break
            except OSError:
                continue
        if lib is None:
            _nvml_ready = True
            return None
        try:
            init = getattr(lib, "nvmlInit_v2", None) or lib.nvmlInit
            if init() != 0:
                return None                             # transient init failure: may retry later
        except (AttributeError, OSError):
            _nvml_ready = True
            return None
        _nvml_lib = lib
        _nvml_ready = True
        return lib


class _Nvml:
    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    class MemV2(ctypes.Structure):
        _fields_ = [("version", ctypes.c_uint), ("total", ctypes.c_ulonglong), ("reserved", ctypes.c_ulonglong),
                    ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    def __init__(self, index=0):
        self.lib = _load_nvml()
        self.dev = None
        if self.lib is None:
            return
        try:
            h = ctypes.c_void_p()
            get = getattr(self.lib, "nvmlDeviceGetHandleByIndex_v2", None) or self.lib.nvmlDeviceGetHandleByIndex
            if get(ctypes.c_uint(index), ctypes.byref(h)) != 0:
                self.lib = None
                return
            self.dev = h
        except (AttributeError, OSError):
            self.lib = None

    class Pci(ctypes.Structure):
        _fields_ = [("bus_id_legacy", ctypes.c_char * 16), ("domain", ctypes.c_uint), ("bus", ctypes.c_uint),
                    ("device", ctypes.c_uint), ("pci_device_id", ctypes.c_uint), ("pci_subsystem_id", ctypes.c_uint),
                    ("bus_id", ctypes.c_char * 32)]

    def ok(self):
        return self.lib is not None and self.dev is not None

    def bus_id(self):
        """The card's PCI address as "domain:bus:device.0" in hex, what the engine's facts name it by."""
        p = self.Pci()
        try:
            fn = getattr(self.lib, "nvmlDeviceGetPciInfo_v3", None) or self.lib.nvmlDeviceGetPciInfo
            if fn(self.dev, ctypes.byref(p)) == 0:
                return f"{p.domain:04x}:{p.bus:02x}:{p.device:02x}.0"
        except (AttributeError, OSError):
            pass
        return None

    def _ull(self, fn, *args):
        v = ctypes.c_ulonglong()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def throttle(self):
        """Why the clocks are held down now, in words ("" when nothing holds them; None when NVML cannot say)."""
        bits = self._ull("nvmlDeviceGetCurrentClocksEventReasons")
        if bits is None:
            bits = self._ull("nvmlDeviceGetCurrentClocksThrottleReasons")
        if bits is None:
            return None
        return ", ".join(name for bit, name in THROTTLE_REASONS if bits & bit)

    def _uint(self, fn, *args):
        v = ctypes.c_uint()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def name(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlDeviceGetName(self.dev, buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode(errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def driver_version(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlSystemGetDriverVersion(buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode(errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def cuda_version(self):
        """The newest CUDA the driver supports, as "13.3"."""
        v = ctypes.c_int()
        for fn in ("nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion"):
            try:
                if getattr(self.lib, fn)(ctypes.byref(v)) == 0:
                    return f"{v.value // 1000}.{v.value % 1000 // 10}"
            except (AttributeError, OSError):
                continue
        return None

    def read(self):
        out = {}
        u = self.Util()
        try:
            if self.lib.nvmlDeviceGetUtilizationRates(self.dev, ctypes.byref(u)) == 0:
                out["util"] = u.gpu
        except (AttributeError, OSError):
            pass
        mem_ok = False
        fn_v2 = getattr(self.lib, "nvmlDeviceGetMemoryInfo_v2", None)
        if fn_v2 is not None:
            m2 = self.MemV2(version=ctypes.sizeof(self.MemV2) | (2 << 24))
            try:
                if fn_v2(self.dev, ctypes.byref(m2)) == 0:
                    out["mem_used"], out["mem_total"] = m2.used, m2.total
                    mem_ok = True
            except (AttributeError, OSError):
                pass
        if not mem_ok:
            m = self.Mem()
            try:
                if self.lib.nvmlDeviceGetMemoryInfo(self.dev, ctypes.byref(m)) == 0:
                    out["mem_used"], out["mem_total"] = m.used, m.total
            except (AttributeError, OSError):
                pass
        out["temp"] = self._uint("nvmlDeviceGetTemperature", ctypes.c_uint(0))          # NVML_TEMPERATURE_GPU
        mw = self._uint("nvmlDeviceGetPowerUsage")
        out["power"] = mw / 1000.0 if mw is not None else None
        lim = self._uint("nvmlDeviceGetEnforcedPowerLimit")
        out["power_limit"] = lim / 1000.0 if lim is not None else None
        out["pcie_gen"] = self._uint("nvmlDeviceGetCurrPcieLinkGeneration")        # drops at idle
        out["pcie_gen_max"] = self._uint("nvmlDeviceGetMaxPcieLinkGeneration")
        out["pcie_width"] = self._uint("nvmlDeviceGetCurrPcieLinkWidth")
        rx = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(1))                 # NVML_PCIE_UTIL_RX_BYTES, KB/s
        tx = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(0))
        out["pcie_rx_mb"] = rx / 1024.0 if rx is not None else None
        out["pcie_tx_mb"] = tx / 1024.0 if tx is not None else None
        out["sm_clock"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(1))           # NVML_CLOCK_SM, MHz
        out["mem_clock"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(2))          # NVML_CLOCK_MEM
        out["throttle"] = self.throttle()
        return out


# NVML's clock event reasons that hold the clocks down (an idle card's low clocks and a set application clock are not)
THROTTLE_REASONS = ((0x4, "power cap"), (0x8, "hardware slowdown"), (0x10, "sync boost"), (0x20, "thermal"),
                    (0x40, "hardware thermal"), (0x80, "power brake"))


def gpu_reader(index=0):
    """The card's readings: from NVML when the host has an NVIDIA card, else from the kernel's sysfs (AMD)."""
    reader = _Nvml(index)
    if reader.ok():
        return reader
    return _Amd(index)


# ------------------------------------------------------------------------------------------------ AMD (ROCm)
# NVML is NVIDIA's own library: on an AMD host the sampler found no card at all, the dashboard said "No GPU
# readings" and /metrics had an empty gpus list. The kernel's sysfs carries the same readings (the load, the
# VRAM, the temperature, the power, the clocks and the PCIe link), so an AMD card is read from there. The cards
# are numbered as ROCm numbers them: ROCR_VISIBLE_DEVICES first (by its GPU-<id>), else by PCI address.

_AMD_VENDOR = "0x1002"
_PCI_GENS = ((2.5, 1), (5.0, 2), (8.0, 3), (16.0, 4), (32.0, 5), (64.0, 6))


def _read(path, default=None):
    """A file's text, stripped; None when it cannot be read."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fp:
            return fp.read().strip()
    except OSError:
        return default


def _int_or_none(text):
    try:
        return int(str(text).strip())
    except (TypeError, ValueError):
        return None


def _amd_full_address(address):
    """A PCI address with its domain spelled out ("0d:00.0" -> "0000:0d:00.0"), as sysfs spells it."""
    text = str(address or "").strip().lower()
    if not text:
        return ""
    parts = text.split(":")
    if len(parts) == 2:
        return f"0000:{parts[0]}:{parts[1]}"
    return text


def _amd_pci_cards():
    """The AMD cards as (pci address, device directory), by PCI address."""
    out = []
    root = "/sys/class/drm"
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return out
    for name in names:
        if not name.startswith("card"):
            continue
        dev = os.path.join(root, name, "device")
        if _read(os.path.join(dev, "vendor")) != _AMD_VENDOR:
            continue
        if not os.path.exists(os.path.join(dev, "gpu_busy_percent")):
            continue                       # a connector without a card behind it
        out.append((os.path.basename(os.path.realpath(dev)), dev))
    return out


def _amd_rocm_ids():
    """{pci address: the ROCm id (GPU-<hex>)} from the KFD topology."""
    out = {}
    nodes = "/sys/class/kfd/kfd/topology/nodes"
    try:
        entries = sorted(os.listdir(nodes))
    except OSError:
        return out
    for entry in entries:
        props = os.path.join(nodes, entry, "properties")
        loc, uid = _read(os.path.join(props, "location_id")), _read(os.path.join(props, "unique_id"))
        if loc is None or uid is None:
            continue
        try:
            place, unique = int(loc, 0), int(uid, 0)
        except ValueError:
            continue
        bus, dev = (place >> 8) & 0xFF, (place >> 3) & 0x1F
        out[f"0000:{bus:02x}:{dev:02x}.0"] = f"GPU-{unique:014x}"
    return out


def _amd_cards():
    """The AMD cards in ROCm's order: ROCR_VISIBLE_DEVICES first (by its GPU-<id>, else by its index), else by
    PCI address. Cached: the cards do not move while the server runs."""
    global _amd_cards_cache
    if _amd_cards_cache is not None:
        return _amd_cards_cache
    by_pci = sorted(_amd_pci_cards())
    ids = _amd_rocm_ids()
    visible = os.environ.get("ROCR_VISIBLE_DEVICES", "").strip()
    picked = []
    for token in visible.split(","):
        token = token.strip().lower()
        if not token:
            continue
        hit = None
        if token.startswith("gpu-"):
            for card in by_pci:
                if ids.get(card[0]) == token:
                    hit = card
                    break
        elif token.isdigit():
            i = int(token)
            if 0 <= i < len(by_pci):
                hit = by_pci[i]
        if hit is not None and hit not in picked:
            picked.append(hit)
    _amd_cards_cache = picked if picked else by_pci
    return _amd_cards_cache


_amd_cards_cache = None
_amd_names_cache = None


def _amd_card_names():
    """{pci address: the card's name}, from one lspci query; the marketing name in brackets when it has one."""
    global _amd_names_cache
    if _amd_names_cache is not None:
        return _amd_names_cache
    names = {}
    try:
        import re
        import subprocess
        out = subprocess.run(["lspci", "-mm", "-nn"], capture_output=True, text=True, timeout=10)
        for line in out.stdout.splitlines():
            fields = re.findall(r'"([^"]*)"', line)
            address = line.split()[0] if line.split() else ""
            if len(fields) < 3 or not address:
                continue
            name = fields[2].strip()
            if "[" in name and "]" in name:
                name = name[name.index("[") + 1:name.index("]")]
            names[_amd_full_address(address)] = name
    except Exception:  # noqa: BLE001 - a name is a nicety, never a reason to fail
        pass
    _amd_names_cache = names
    return names


def _amd_rocm_version():
    """The ROCm version, as the driver line shows it."""
    for path in ("/opt/rocm/core/.info/version", "/opt/rocm/.info/version"):
        text = _read(path)
        if text:
            return f"ROCm {text}"
    return None


def _amd_clock(path):
    """A clock in MHz, from a pp_dpm_* file (the states, the current one marked with "*")."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fp:
            lines = fp.read().splitlines()
    except OSError:
        return None
    current = [line for line in lines if "*" in line] or lines
    for line in current:
        for word in line.replace(":", " ").split():
            if word.lower().endswith("mhz"):
                return _int_or_none(word[:-3])
    return None


def _amd_pcie_gen(text):
    """The PCIe generation a link speed names ("8.0 GT/s PCIe" -> 3)."""
    if not text:
        return None
    head = text.split()[0]
    try:
        speed = float(head)
    except ValueError:
        return None
    for limit, gen in _PCI_GENS:
        if speed <= limit:
            return gen
    return None


class _Amd:
    """One AMD card's readings, from the kernel's sysfs: the load, the VRAM, the temperature, the power, the clocks
    and the PCIe link. The link the host transfers really cross (the root port's) is reported beside the card's own:
    a card at Gen4 x16 behind a Gen3 x8 root port moves a quarter of what its own link says."""

    def __init__(self, index=0):
        cards = _amd_cards()
        self.bdf = None
        self.dev = None
        if 0 <= index < len(cards):
            self.bdf, self.dev = cards[index]
        self._hwmon = self._find_hwmon()
        self._root = self._find_root_port()

    def _find_hwmon(self):
        if not self.dev:
            return None
        base = os.path.join(self.dev, "hwmon")
        try:
            names = sorted(os.listdir(base))
        except OSError:
            return None
        for name in names:
            path = os.path.join(base, name)
            if os.path.exists(os.path.join(path, "temp1_input")):
                return path
        return None

    def _find_root_port(self):
        """The root port the card's path starts at: the link the host transfers cross."""
        if not self.bdf:
            return None
        try:
            here = os.path.realpath(os.path.join("/sys/bus/pci/devices", self.bdf))
        except OSError:
            return None
        parent = os.path.dirname(here)
        root = None
        while parent.startswith("/sys/devices/pci"):
            if (_read(os.path.join(parent, "class")) or "").startswith("0x0604"):
                root = parent            # the outermost bridge wins: the root port the host reaches the card through
            parent = os.path.dirname(parent)
        return root

    def ok(self):
        return self.dev is not None

    def bus_id(self):
        return self.bdf

    def name(self):
        return _amd_card_names().get(self.bdf)

    def driver_version(self):
        return _amd_rocm_version()

    def cuda_version(self):
        return None                        # there is no CUDA on an AMD host

    def _link(self, directory):
        """A PCI device's negotiated link: (generation, width) and the maximum generation."""
        if not directory:
            return None, None, None
        gen = _amd_pcie_gen(_read(os.path.join(directory, "current_link_speed")))
        width = _int_or_none(_read(os.path.join(directory, "current_link_width")))
        gen_max = _amd_pcie_gen(_read(os.path.join(directory, "max_link_speed")))
        return gen, width, gen_max

    def read(self):
        out = {}
        dev = self.dev
        if not dev:
            return out
        util = _int_or_none(_read(os.path.join(dev, "gpu_busy_percent")))
        if util is not None:
            out["util"] = util
        used = _int_or_none(_read(os.path.join(dev, "mem_info_vram_used")))
        total = _int_or_none(_read(os.path.join(dev, "mem_info_vram_total")))
        if used is not None:
            out["mem_used"] = used
        if total is not None:
            out["mem_total"] = total
        if self._hwmon:
            temp = _int_or_none(_read(os.path.join(self._hwmon, "temp1_input")))
            if temp is not None:
                out["temp"] = temp / 1000.0
            power = _int_or_none(_read(os.path.join(self._hwmon, "power1_average")))
            if power is not None:
                out["power"] = power / 1e6
            limit = _int_or_none(_read(os.path.join(self._hwmon, "power1_cap")))
            if limit is not None:
                out["power_limit"] = limit / 1e6
        out["sm_clock"] = _amd_clock(os.path.join(dev, "pp_dpm_sclk"))
        out["mem_clock"] = _amd_clock(os.path.join(dev, "pp_dpm_mclk"))
        own = os.path.join("/sys/bus/pci/devices", self.bdf) if self.bdf else None
        gen, width, gen_max = self._link(own)
        out["pcie_gen"] = gen
        out["pcie_width"] = width
        out["pcie_gen_max"] = gen_max
        path_gen, path_width, _ = self._link(self._root)
        out["pcie_path_gen"] = path_gen
        out["pcie_path_width"] = path_width
        return out



def machine_cards(factory=gpu_reader) -> list[dict]:
    """Every card a `gpu` setting can name, in use or not, as {"index", "name", "gib"}: nvidia-smi's numbers, or the places in
    CUDA_VISIBLE_DEVICES when the server was started with it. [] when they are not known."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        lib, count = _load_nvml(), ctypes.c_uint()
        try:
            if lib is None or (getattr(lib, "nvmlDeviceGetCount_v2", None) or lib.nvmlDeviceGetCount)(ctypes.byref(count)) != 0:
                return []
        except (AttributeError, OSError):
            return []
        numbers = list(range(count.value))
    elif all(x.strip().isascii() and x.strip().isdigit() for x in visible.split(",")):
        numbers = [int(x) for x in visible.split(",")]
    else:                                               # none, or named by UUID
        return []
    out = []
    for place, number in enumerate(numbers):
        card = factory(number)
        if card.ok():
            total = card.read().get("mem_total")
            out.append({"index": place, "name": (card.name() or "GPU").removeprefix("NVIDIA ").removeprefix("GeForce "),
                        "gib": round(total / 2**30) if total else None})
    return out


# ------------------------------------------------------------------------------------------------ CPU / RAM
def _cpu_name():
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fp:
                for line in fp:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or None


class _CpuRamFallback:
    """CPU load and RAM without psutil."""

    def __init__(self):
        self.prev = self._times()

    def _times(self):
        try:
            with open("/proc/stat", encoding="ascii", errors="replace") as fp:
                f = [int(x) for x in fp.readline().split()[1:]]
            return f[3] + f[4], sum(f)
        except (OSError, ValueError, IndexError):
            return None

    def cpu(self):
        cur = self._times()
        prev, self.prev = self.prev, cur
        if not cur or not prev or cur[1] == prev[1]:
            return None
        return max(0.0, min(100.0, 100.0 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))

    @staticmethod
    def ram():
        try:
            with open("/proc/meminfo", encoding="ascii", errors="replace") as fp:
                info = dict(line.split(":", 1) for line in fp if ":" in line)
            total = int(info["MemTotal"].split()[0]) * 1024
            avail = int(info["MemAvailable"].split()[0]) * 1024
            return total - avail, total
        except (OSError, KeyError, ValueError, IndexError):
            return None, None


# ------------------------------------------------------------------------------------------------ the sampler
GPU_KEYS = ("util", "mem_used", "mem_total", "temp", "power", "power_limit", "pcie_gen", "pcie_gen_max", "pcie_width",
            "pcie_rx_mb", "pcie_tx_mb", "sm_clock", "mem_clock", "throttle", "pcie_path_gen", "pcie_path_width")
SERIES = ("tok_s", "prefill_tok_s_mean", "disk_read_mb")      # series kept as history
GPU_SERIES = ("util", "power", "temp", "mem_used", "pcie_rx_mb", "pcie_tx_mb")     # per-card series kept as history


def _r2(v):
    return round(v, 2) if isinstance(v, float) else v


class Telemetry:
    def __init__(self, extra=None, gpu_indices=None, gpu_factory=gpu_reader, tick=None):
        """`extra()` returns the server's own speeds, recorded each second. `gpu_indices`: the engine's cards
        (NVML numbering); `gpu_factory(index)` returns a reader with ok(), read(), name() and optionally
        driver_version(), cuda_version(). `tick()` runs after each sample (the server's high-water marks)."""
        self.extra, self.tick = extra, tick
        self.mem_peak: dict[int, int] = {}              # each card's most memory used since the sampler started
        self.lock = threading.Lock()
        self.now: dict = {"gpus": [], "cpu": None, "cpu_cores": None, "ram_used": None, "ram_total": None, "ram_cached": None,
                          "disk_read_mb": None}       # a sample's keys, before the first sample
        self.hist = {k: collections.deque(maxlen=HISTORY) for k in SERIES}
        self.slot_hist = collections.deque(maxlen=HISTORY)     # per sample: each slot's tok/s
        self.gpus = [(i, g) for i, g in ((i, gpu_factory(i)) for i in dict.fromkeys(gpu_indices or [0])) if g.ok()]
        self.gpu_hist = {i: {k: collections.deque(maxlen=HISTORY) for k in GPU_SERIES} for i, _ in self.gpus}
        try:
            import psutil  # noqa: F401
            self.ps = sys.modules["psutil"]
        except ImportError:
            self.ps = None
        self.fallback = _CpuRamFallback()
        first = self.gpus[0][1] if self.gpus else None
        self.static = {
            "gpus": [{"index": i, "name": g.name(), "bus": g.bus_id() if hasattr(g, "bus_id") else None}
                     for i, g in self.gpus],
            "cpu_name": _cpu_name(),
            "cores": (self.ps.cpu_count(logical=False) if self.ps else None) or None,
            "threads": os.cpu_count(),
            "driver": first.driver_version() if hasattr(first, "driver_version") else None,
            "cuda": first.cuda_version() if hasattr(first, "cuda_version") else None,
        }
        self._disk_prev = None
        self._stopped = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self) -> None:
        """End the sampling thread; the readings taken so far stay readable."""
        self._stopped.set()

    def stopped(self) -> bool:
        return self._stopped.is_set()

    def _disk(self):
        """Disk read MB/s since the last call; None without psutil or on the first call."""
        if not self.ps:
            return None
        try:
            c = self.ps.disk_io_counters()
        except (OSError, RuntimeError):
            return None
        if c is None:
            return None
        t = time.monotonic()
        prev, self._disk_prev = self._disk_prev, (t, c.read_bytes)
        if prev is None or t <= prev[0]:
            return None
        return max(0.0, (c.read_bytes - prev[1]) / (t - prev[0]) / 2**20)

    def sample(self):
        s = {"gpus": []}
        for i, g in self.gpus:
            try:
                r = g.read()
            except Exception:  # noqa: BLE001 - telemetry must never take the server down
                r = {}
            s["gpus"].append({"index": i, **{k: r.get(k) for k in GPU_KEYS}})
        s["cpu"] = s["ram_used"] = s["ram_total"] = None
        s["cpu_cores"] = s["ram_cached"] = None
        if self.ps:
            try:
                s["cpu"] = self.ps.cpu_percent(interval=None)
                s["cpu_cores"] = self.ps.cpu_percent(interval=None, percpu=True)    # by logical processor
                vm = self.ps.virtual_memory()
                s["ram_used"], s["ram_total"] = vm.total - vm.available, vm.total
                s["ram_cached"] = getattr(vm, "cached", None)                         # the page cache (Linux)
            except (OSError, RuntimeError):
                pass
        else:
            s["cpu"] = self.fallback.cpu()
            s["ram_used"], s["ram_total"] = self.fallback.ram()
        s["disk_read_mb"] = self._disk()
        if self.extra:
            try:
                s.update(self.extra())
            except Exception:  # noqa: BLE001
                pass
        return s

    def record(self, s: dict) -> None:
        """Make sample `s` the current reading and add it to the history."""
        with self.lock:
            for g in s["gpus"]:                         # each reading carries its card's high-water mark
                if isinstance(g.get("mem_used"), int):
                    self.mem_peak[g["index"]] = max(self.mem_peak.get(g["index"], 0), g["mem_used"])
                if g["index"] in self.mem_peak:
                    g["mem_used_peak"] = self.mem_peak[g["index"]]
            self.now = s
            for k in SERIES:
                self.hist[k].append(_r2(s.get(k)))
            if "slot_tok_s" in s:
                self.slot_hist.append([_r2(v) for v in s.get("slot_tok_s") or []])
            for g in s["gpus"]:
                h = self.gpu_hist.get(g["index"])
                if h:
                    for k in GPU_SERIES:
                        h[k].append(_r2(g.get(k)))

    def _loop(self):
        while not self._stopped.is_set():
            self.record(self.sample())
            if self.tick:
                try:
                    self.tick()
                except Exception:  # noqa: BLE001 - telemetry must never take the server down
                    pass
            self._stopped.wait(1.0)

    def current(self):
        """The latest readings and machine details, without the chart history."""
        with self.lock:
            return self.now.copy(), self.static.copy()

    def snapshot(self):
        with self.lock:
            now = {k: v for k, v in self.now.items() if k not in SERIES and k != "slot_tok_s"}
            now["disk_read_mb"] = self.now.get("disk_read_mb")
            hist = {k: list(v) for k, v in self.hist.items()}
            now["disk_hist"] = hist.pop("disk_read_mb")             # the read rate's last 60 s, beside its reading
            # one series per slot, oldest first; a sample from before a slot existed is None
            n = max((len(x) for x in self.slot_hist), default=0)
            hist["slot_tok_s"] = [[x[j] if j < len(x) else None for x in self.slot_hist] for j in range(n)]
            hist["gpus"] = [{"index": i, **{k: list(v) for k, v in h.items()}} for i, h in self.gpu_hist.items()]
            return {"now": now, "history": hist, "static": dict(self.static)}
