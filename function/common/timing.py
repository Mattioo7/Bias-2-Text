"""Wall-clock time of the b2t.py steps and the machine they ran on.

A step that computes something appends one JSON line to timing.jsonl next to its cached result
(predictions, caption pool, keywords). A later run that loads the cached result reads the time
from there, so the time of the whole method does not depend on what was already cached:

    method time = classification + captioning + keyword extraction + scoring

Startup (library imports) and loading the models (measure_loading) are one-off costs: they are
measured on every run and reported apart from the method time. Model loading covers only the models
this run loaded, so a run with cached steps loads fewer of them.

Captions are cached per image and one run may caption only the images an earlier run did not.
So the captioning line lists its images, and each image gets an equal share of the line's wall
time. With parallel API calls (--api_workers) that share is the wall time per image, not the
latency of one call.

Seconds depend on the hardware, so every line names the machine, and the run summary stores the
full hardware and software description (machine_info()).
"""

import ctypes
import glob
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from contextlib import contextmanager

LOG_NAME = "timing.jsonl"
STEPS = ("classification", "captioning", "keywords", "scoring")

_steps = {}  # step -> {"seconds", "images", "source", ...}
_model_loading = {}  # model role -> seconds


# ---------------------------------------------------------------------------
# Machine
# ---------------------------------------------------------------------------
def _cpu_name():
    if platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or None


def _ram_gb():
    """RAM the OS can use; on a laptop with an integrated GPU it is below the installed amount."""
    if platform.system() == "Windows":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = MemoryStatus(dwLength=ctypes.sizeof(MemoryStatus))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.ullTotalPhys / 2**30, 1)
        return None
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def _on_ac_power():
    """True on mains power, False on battery, None if unknown. A laptop on battery runs slower."""
    if platform.system() == "Windows":
        class PowerStatus(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        status = PowerStatus()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return {0: False, 1: True}.get(status.ACLineStatus)
        return None
    online = glob.glob("/sys/class/power_supply/*/online")
    if online:
        with open(online[0]) as f:
            return f.read().strip() == "1"
    return None


def _nvidia_driver():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _os_name():
    name = platform.platform()
    # platform reports Windows 11 as Windows 10; Windows 11 starts at build 22000.
    if platform.system() == "Windows" and name.startswith("Windows-10-"):
        try:
            if int(platform.version().split(".")[2]) >= 22000:
                name = "Windows-11-" + name[len("Windows-10-"):]
        except (IndexError, ValueError):
            pass
    return name


def machine_info():
    """Hardware and software of this machine, for the hardware section of the thesis."""
    import torch
    cuda = torch.cuda.is_available()
    return {
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if cuda else None,
        "nvidia_driver": _nvidia_driver() if cuda else None,
        "cpu": _cpu_name(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_gb_visible": _ram_gb(),
        "on_ac_power": _on_ac_power(),
        "os": _os_name(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "transformers": _version("transformers"),
        "openai": _version("openai"),
    }


def machine_id():
    """Short name of the machine stored in every timing line: GPU and CPU."""
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    return f"{gpu} | {_cpu_name()}"


# ---------------------------------------------------------------------------
# Measuring and the logs next to the caches
# ---------------------------------------------------------------------------
def _synchronize():
    """GPU calls return before the GPU has finished, so the clock is read only after it has."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextmanager
def measure():
    """with measure() as t: ...  then t["seconds"] is the wall time of the block."""
    result = {"start": time.time()}  # Unix time, to compare with file modification times
    _synchronize()
    start = time.perf_counter()
    try:
        yield result
    finally:
        _synchronize()
        result["seconds"] = time.perf_counter() - start


@contextmanager
def measure_loading(role, name):
    """Times loading one model. Use it before measure(), so no step's time includes a model load."""
    print(f"Loading the {role} model ({name})...", flush=True)
    with measure() as t:
        yield
    _model_loading[role] = t["seconds"]
    print(f"Loaded in {t['seconds']:.1f} s", flush=True)


def append_log(log_dir, step, seconds, images, **extra):
    """images: a count, or for captioning the list of images the time is shared by."""
    os.makedirs(log_dir, exist_ok=True)
    entry = {"step": step, "seconds": round(seconds, 3), "images": images, "machine": machine_id(),
             "date": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
    with open(os.path.join(log_dir, LOG_NAME), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _read_log(log_dir, step):
    path = os.path.join(log_dir, LOG_NAME)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        entries = [json.loads(line) for line in f if line.strip()]
    return [e for e in entries if e["step"] == step]


def logged(log_dir, step):
    """The latest line of a step cached as a whole (classification, keywords), or None."""
    entries = _read_log(log_dir, step)
    return entries[-1] if entries else None


def logged_images(log_dir, step, images):
    """Time of the given images from the latest line that lists each one.
    Returns (seconds, images with a time, machines of the lines used, their --api_workers values)."""
    share = {}
    for entry in _read_log(log_dir, step):
        per_image = entry["seconds"] / len(entry["images"]) if entry["images"] else 0.0
        for image in entry["images"]:
            share[image] = (per_image, entry)
    found = [share[image] for image in images if image in share]
    entries = {id(e): e for _, e in found}.values()
    return (sum(s for s, _ in found), len(found), sorted({e["machine"] for e in entries}),
            sorted({e.get("workers") for e in entries if e.get("workers") is not None}))


# ---------------------------------------------------------------------------
# This run
# ---------------------------------------------------------------------------
def set_step(step, seconds, images, source, **extra):
    """seconds None means unknown: the result was cached before its time was logged.
    source: "this run", "cache", or "this run + cache"."""
    _steps[step] = {"seconds": seconds, "images": images, "source": source, **extra}


def _per_1000(seconds, images):
    return None if seconds is None or not images else seconds / images * 1000


def summary(val_images, startup_seconds, run_seconds):
    steps = {step: {**s, "seconds_per_1000_images": _per_1000(s["seconds"], s["images"])}
             for step, s in _steps.items()}
    missing = [step for step in STEPS if step not in steps or steps[step]["seconds"] is None]
    method = None if missing else sum(steps[step]["seconds"] for step in STEPS)
    return {
        "steps": steps,
        "method_seconds": method,
        "method_seconds_per_1000_val_images": _per_1000(method, val_images),
        "steps_without_time": missing,
        "val_images": val_images,
        "startup_seconds": startup_seconds,
        "model_loading": dict(_model_loading),
        "model_loading_seconds": sum(_model_loading.values()),
        "run_seconds": run_seconds,
        "machine": machine_info(),
    }


def _format(seconds):
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return f"{seconds:.1f} s"
    s = int(round(seconds))
    return f"{s // 3600}h {s % 3600 // 60}m {s % 60}s" if s >= 3600 else f"{s // 60}m {s % 60}s"


def print_summary(result):
    print("\nTime of the method (wall clock):")
    for step in STEPS:
        s = result["steps"].get(step)
        if s is None:
            continue
        per_1000 = "" if s["seconds_per_1000_images"] is None else f", {_format(s['seconds_per_1000_images'])} / 1000"
        note = f", {s['note']}" if s.get("note") else ""
        print(f"  {step:<15} {_format(s['seconds']):>10}  ({s['images']} images{per_1000}; {s['source']}{note})")
    method = result["method_seconds"]
    if method is None:
        print(f"  method total    unknown: no time logged for {', '.join(result['steps_without_time'])} "
              f"(cached before timing existed; run into an empty --outputs_dir to measure)")
    else:
        print(f"  method total    {_format(method):>10}  "
              f"({_format(result['method_seconds_per_1000_val_images'])} / 1000 val images)")
    print(f"  startup         {_format(result['startup_seconds']):>10}  "
          f"(library imports; not in the method total)")
    loaded = ", ".join(f"{role} {_format(s)}" for role, s in result["model_loading"].items())
    print(f"  model loading   {_format(result['model_loading_seconds']):>10}  "
          f"({loaded or 'none loaded'}; not in the method total)")
    m = result["machine"]
    power = {True: "mains power", False: "BATTERY", None: "power unknown"}[m["on_ac_power"]]
    print(f"  machine: {m['gpu']}, {m['cpu']}, {m['ram_gb_visible']} GB RAM, {power}")


def save_summary(result, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"Timing stored in \"{path}\"")
