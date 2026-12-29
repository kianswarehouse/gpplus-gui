"""The run environment: when a run happened, with which software, on which computer.

Every training script the GUI writes calls ``start()`` before it trains and ``finish()`` after, and
saves the record in the run file (``manifest["environment"]``), so runs from different computers or
package versions can be told apart and their timings compared. Only the standard library is needed;
psutil, torch and CUDA are used when they are there. This file also runs on its own
(``python runenv.py`` prints the record as JSON), which is how benchmark jobs, run by another
Python, get theirs.

The computer name is left out when ``GPPLUS_RUNINFO_HOSTNAME=0`` (Settings > Runs).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

GB = 1024 ** 3
HOSTNAME_ENV = "GPPLUS_RUNINFO_HOSTNAME"


def now_iso() -> str:
    """The local time with its UTC offset, e.g. 2026-12-18T10:15:03-08:00."""
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _version(dist: str, module: Optional[str] = None) -> Optional[str]:
    try:
        from importlib.metadata import version

        return version(dist)
    except Exception:  # noqa: BLE001
        pass
    try:
        return getattr(__import__(module or dist), "__version__", None)
    except Exception:  # noqa: BLE001
        return None


def _git(folder: Optional[Path]) -> dict:
    """Branch, commit and whether there are uncommitted changes, for a package installed from a checkout."""
    if folder is None:
        return {}
    root = None
    for p in [folder, *folder.parents]:
        if (p / ".git").exists():
            root = p
            break
    if root is None:
        return {}

    def run(*args):
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=5, **flags)
        return out.stdout.strip() if out.returncode == 0 else None

    try:
        status = run("status", "--porcelain", "--untracked-files=no")
        return {"git_branch": run("rev-parse", "--abbrev-ref", "HEAD"), "git_commit": run("rev-parse", "--short", "HEAD"),
                "git_dirty": bool(status) if status is not None else None}
    except Exception:  # noqa: BLE001  (no git on this computer)
        return {}


def _package_dir(module: str) -> Optional[Path]:
    try:
        return Path(__import__(module).__file__).resolve().parent
    except Exception:  # noqa: BLE001
        return None


def software() -> dict:
    out = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "torch": _version("torch"),
        "gpytorch": _version("gpytorch"),
        "linear_operator": _version("linear_operator"),
        "numpy": _version("numpy"),
        "scipy": _version("scipy"),
        "pandas": _version("pandas"),
        "gpplus": _version("gpplus"),
        "gpplus_gui": _version("gpplus-gui", "gpplus_gui"),
    }
    gp = _package_dir("gpplus")
    out["gpplus_path"] = str(gp) if gp else None
    out.update({f"gpplus_{k}": v for k, v in _git(gp).items()})
    out.update({f"gpplus_gui_{k}": v for k, v in _git(Path(__file__).resolve().parent).items()})
    return out


# ---------------------------------------------------------------------------- CPU and memory
def cpu_name() -> Optional[str]:
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
            return out.stdout.strip() or None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or None


def _physical_cores_windows() -> Optional[int]:
    import ctypes
    from ctypes import wintypes

    class INFO(ctypes.Structure):  # SYSTEM_LOGICAL_PROCESSOR_INFORMATION (union part as raw bytes)
        _fields_ = [("mask", ctypes.c_size_t), ("relationship", ctypes.c_int), ("union", ctypes.c_byte * 16)]

    size = wintypes.DWORD(0)
    ctypes.windll.kernel32.GetLogicalProcessorInformation(None, ctypes.byref(size))
    buf = (INFO * (size.value // ctypes.sizeof(INFO)))()
    if not ctypes.windll.kernel32.GetLogicalProcessorInformation(buf, ctypes.byref(size)):
        return None
    return sum(1 for i in buf if i.relationship == 0) or None  # RelationProcessorCore


def physical_cores() -> Optional[int]:
    try:
        import psutil

        return psutil.cpu_count(logical=False)
    except Exception:  # noqa: BLE001
        pass
    try:
        if sys.platform == "win32":
            return _physical_cores_windows()
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True, timeout=5)
            return int(out.stdout.strip())
        cores = set()
        phys = core = None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("physical id"):
                phys = line.split(":")[1].strip()
            elif line.startswith("core id"):
                core = line.split(":")[1].strip()
                cores.add((phys, core))
        return len(cores) or None
    except Exception:  # noqa: BLE001
        return None


def memory_gb() -> tuple[Optional[float], Optional[float]]:
    """(total, available) RAM in GB."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return round(vm.total / GB, 2), round(vm.available / GB, 2)
    except Exception:  # noqa: BLE001
        pass
    try:
        if sys.platform == "win32":
            import ctypes

            class MEM(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("total_page", ctypes.c_ulonglong),
                            ("avail_page", ctypes.c_ulonglong), ("total_virtual", ctypes.c_ulonglong),
                            ("avail_virtual", ctypes.c_ulonglong), ("avail_ext", ctypes.c_ulonglong)]

            m = MEM()
            m.length = ctypes.sizeof(MEM)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.total / GB, 2), round(m.avail / GB, 2)
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
            return round(int(out.stdout.strip()) / GB, 2), None
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            info[k] = int(v.strip().split()[0]) * 1024
        return round(info["MemTotal"] / GB, 2), round(info.get("MemAvailable", 0) / GB, 2)
    except Exception:  # noqa: BLE001
        return None, None


def computer(include_hostname: Optional[bool] = None) -> dict:
    if include_hostname is None:
        include_hostname = os.environ.get(HOSTNAME_ENV, "1") != "0"
    total, avail = memory_gb()
    try:
        usable = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        usable = os.cpu_count()
    system, release = platform.system(), platform.release()
    if system == "Windows" and release == "10":
        try:  # Python reports Windows 11 as release 10; build 22000 and later are Windows 11
            release = "11" if int(platform.version().split(".")[2]) >= 22000 else release
        except (IndexError, ValueError):
            pass
    out = {
        "os": f"{system} {release}",
        "os_version": platform.version(),
        "machine": platform.machine(),
        "hostname": platform.node() if include_hostname else "(left out: Settings > Runs)",
        "cpu": cpu_name(),
        "cpu_physical_cores": physical_cores(),
        "cpu_logical_cores": os.cpu_count(),
        "cpu_usable_by_process": usable,
        "ram_total_gb": total,
        "ram_available_gb": avail,
    }
    return out


def gpus(device: str = "cpu") -> dict:
    """GPU names and memory; 'used' only when the run asked for CUDA and torch found it."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return {"used": False, "cuda_available": None}
    out = {"cuda_available": bool(torch.cuda.is_available()), "torch_cuda_build": torch.version.cuda}
    out["used"] = bool(str(device).startswith("cuda") and out["cuda_available"])
    if out["cuda_available"]:
        names = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            names.append({"name": p.name, "memory_gb": round(p.total_memory / GB, 2)})
        out["devices"] = names
        try:
            out["cudnn"] = torch.backends.cudnn.version()
        except Exception:  # noqa: BLE001
            pass
    return out


def threads(n_jobs: Optional[int] = None, backend: Optional[str] = None) -> dict:
    out = {"parallel_workers": n_jobs, "backend": backend}
    try:
        import torch

        out.update(torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads())
    except Exception:  # noqa: BLE001
        pass
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(var):
            out[var] = os.environ[var]
    return out


def data_fingerprint(path, df=None) -> dict:
    """Identify the data file: size, modified time and SHA-256 (and rows x columns as loaded)."""
    out: dict = {"path": str(path) if path else None}
    try:
        p = Path(path)
        st = p.stat()
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        out.update(bytes=st.st_size, modified=_dt.datetime.fromtimestamp(st.st_mtime).astimezone()
                   .isoformat(timespec="seconds"), sha256=h.hexdigest())
    except Exception:  # noqa: BLE001  (arrays from Python, or a moved file)
        pass
    if df is not None:
        out.update(rows=int(df.shape[0]), columns=int(df.shape[1]))
    return out


# ---------------------------------------------------------------------------- the record
def collect(device: str = "cpu", dtype: Optional[str] = None, n_jobs: Optional[int] = None,
            backend: Optional[str] = None, include_hostname: Optional[bool] = None) -> dict:
    """Everything except the times (see ``start`` / ``finish``)."""
    return {
        "software": software(),
        "computer": computer(include_hostname),
        "gpu": gpus(device),
        "threads": threads(n_jobs, backend),
        "run": {"device": str(device), "dtype": str(dtype).replace("torch.", "") if dtype is not None else None,
                "pid": os.getpid(), "cwd": os.getcwd()},
    }


def start(**kwargs) -> dict:
    """The record at the start of a run (call ``finish`` after training)."""
    rec = {"started": now_iso(), "_t0": time.perf_counter()}
    rec.update(collect(**kwargs))
    return rec


def finish(rec: Optional[dict]) -> Optional[dict]:
    """Add the end time and duration (wall clock of the whole run: loading, training, scoring)."""
    if rec is None:
        return None
    rec = dict(rec)
    t0 = rec.pop("_t0", None)
    rec["ended"] = now_iso()
    if t0 is not None:
        rec["duration_s"] = round(time.perf_counter() - t0, 3)
    return rec


def header(rec: dict) -> list[str]:
    """Comment lines for the console at the start of a run."""
    s, c, g, t, r = (rec.get(k, {}) for k in ("software", "computer", "gpu", "threads", "run"))
    gp = s.get("gpplus") or "?"
    if s.get("gpplus_git_commit"):
        gp += f" ({s.get('gpplus_git_branch')} @ {s['gpplus_git_commit']}{', modified' if s.get('gpplus_git_dirty') else ''})"
    gpu = ", ".join(d["name"] for d in g.get("devices", [])) or "none found"
    return [
        f"# Run started {rec.get('started', '?')} on {c.get('hostname', '?')} ({c.get('os', '?')})",
        f"# Python {s.get('python')} | torch {s.get('torch')} | gpytorch {s.get('gpytorch')} | GP+ {gp} | "
        f"GP+ GUI {s.get('gpplus_gui')}",
        f"# CPU {c.get('cpu')} | {c.get('cpu_physical_cores')} cores / {c.get('cpu_logical_cores')} threads | "
        f"RAM {c.get('ram_total_gb')} GB ({c.get('ram_available_gb')} GB free)",
        f"# Uses {r.get('device')} {r.get('dtype') or ''} | {t.get('parallel_workers')} parallel worker(s) "
        f"({t.get('backend')}), {t.get('torch_threads')} torch thread(s) | GPU: "
        + (gpu + (" (used)" if g.get("used") else " (not used)")),
    ]


def rows(rec: Optional[dict]) -> list[tuple[str, str, str]]:
    """(group, name, value) rows for the GUI's Run info table."""
    if not rec:
        return []
    out = []
    for key in ("started", "ended", "duration_s"):
        if key in rec:
            out.append(("Time", key.replace("_s", " (s)"), str(rec[key])))
    for group, title in (("software", "Software"), ("computer", "Computer"), ("gpu", "GPU"),
                         ("threads", "Threads"), ("run", "Run"), ("data", "Data")):
        for k, v in (rec.get(group) or {}).items():
            if k == "devices":
                v = "; ".join(f"{d.get('name')} ({d.get('memory_gb')} GB)" for d in v)
            out.append((title, k, "-" if v is None else str(v)))
    return out


def text(rec: Optional[dict]) -> str:
    """The record as plain text (the GUI's Copy button)."""
    return "\n".join(f"{g} | {k}: {v}" for g, k, v in rows(rec))


if __name__ == "__main__":  # benchmark jobs: the record of another Python, as JSON
    dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    print(json.dumps(collect(device=dev)))
