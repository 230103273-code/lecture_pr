import ctypes
import hashlib
import json
import os
import platform
import time
from typing import Any, Dict

try:
    import resource  # type: ignore
    HAS_RESOURCE = True
except ImportError:
    resource = None  # type: ignore
    HAS_RESOURCE = False


def get_machine_id() -> str:
    if hasattr(os, "uname"):
        node = os.uname().nodename
    else:
        node = platform.node() or os.environ.get("COMPUTERNAME", "unknown-host")
    try:
        user = os.getlogin()
    except OSError:
        user = os.environ.get("USER") or os.environ.get("USERNAME") or "unknown-user"
    return f"{node}:{user}"


def worker_seed_hex(worker_id: int, extra: str = "") -> str:
    machine_id = get_machine_id()
    payload = f"{machine_id}:{worker_id}" if not extra else f"{machine_id}:{worker_id}:{extra}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _win_rusage() -> Dict[str, Any]:
    class FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
    hproc = kernel32.GetCurrentProcess()

    c_time, e_time, k_time, u_time = FILETIME(), FILETIME(), FILETIME(), FILETIME()
    kernel32.GetProcessTimes(
        hproc,
        ctypes.byref(c_time),
        ctypes.byref(e_time),
        ctypes.byref(k_time),
        ctypes.byref(u_time),
    )

    def _ft_to_sec(ft: FILETIME) -> float:
        ticks = (ft.dwHighDateTime << 32) | ft.dwLowDateTime
        return ticks * 1e-7

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb)

    peak_kib = int(pmc.PeakWorkingSetSize // 1024)
    return {
        "ru_utime": _ft_to_sec(u_time),
        "ru_stime": _ft_to_sec(k_time),
        "ru_maxrss": peak_kib,
        "ru_nvcsw": 0,
        "ru_nivcsw": int(pmc.PageFaultCount),
    }


def snapshot_rusage() -> Dict[str, Any]:
    if HAS_RESOURCE and resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return {
            "ru_utime": ru.ru_utime,
            "ru_stime": ru.ru_stime,
            "ru_maxrss": ru.ru_maxrss,
            "ru_nvcsw": ru.ru_nvcsw,
            "ru_nivcsw": ru.ru_nivcsw,
        }
    if os.name == "nt":
        return _win_rusage()
    return {
        "ru_utime": time.process_time(),
        "ru_stime": 0.0,
        "ru_maxrss": 0,
        "ru_nvcsw": 0,
        "ru_nivcsw": 0,
    }


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def compute_gustafson_metrics(
    t_total: float,
    t_serial_component: float,
    t1_ref: float,
    p: int,
) -> Dict[str, float]:
    alpha_p = t_serial_component / t_total if t_total > 0 else 0.0
    alpha_p = max(0.0, min(1.0, alpha_p))
    e_weak = t1_ref / t_total if t_total > 0 else 0.0
    s_scaled = (1.0 - alpha_p) * p + alpha_p
    return {
        "alpha_p": alpha_p,
        "E_weak": e_weak,
        "S_scaled": s_scaled,
    }
