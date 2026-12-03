import argparse
import array
import hashlib
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

from telemetry import (
    append_jsonl,
    compute_gustafson_metrics,
    get_machine_id,
    snapshot_rusage,
    worker_seed_hex,
)

SWEEPS = 40
MASK_64 = (1 << 64) - 1


def _membw_worker(args: Tuple[int, int, int, str]) -> Tuple[int, int, str]:
    worker_id, m_elems, sweeps, seed_hex = args
    pid = os.getpid()
    arr = array("Q", [0]) * m_elems

    seed_int = int(seed_hex[:16], 16) ^ (worker_id * 0x9E3779B97F4A7C15)
    for idx in range(m_elems):
        seed_int = (seed_int * 6364136223846793005 + 1442695040888963407) & MASK_64
        arr[idx] = seed_int

    rng = random.Random(seed_int ^ sweeps)
    stride = 131
    if m_elems > 1:
        while stride >= m_elems or (stride & 1) == 0:
            stride = (stride // 2) | 1
            if stride <= 1:
                stride = 1
                break

    acc = 0
    for s in range(sweeps):
        pos = (worker_id * 4099 + s * 104729) % m_elems
        jitter = rng.randrange(0, stride) if m_elems > stride else 0
        for step in range(m_elems):
            idx = (pos + step * stride + jitter) % m_elems
            val = arr[idx]
            val ^= (val >> 30) & MASK_64
            val = (val * 0xBF58476D1CE4E5B9) & MASK_64
            val ^= (val >> 27) & MASK_64
            val = (val * 0x94D049BB133111EB) & MASK_64
            val ^= (val >> 31) & MASK_64
            arr[idx] = val
            acc = (acc + val + idx) & MASK_64

    digest = hashlib.sha256(f"{worker_id}:{pid}:{m_elems}:{sweeps}:{acc}".encode("utf-8")).hexdigest()
    return pid, acc, digest


def run_trial(p: int, m1: int, trial_idx: int, mode: str = "trial") -> Dict[str, Any]:
    t0_ns = time.perf_counter_ns()
    ru_start = snapshot_rusage()

    t_setup_start = time.perf_counter_ns()
    m_total = p * m1
    tasks = [(w_id, m1, SWEEPS, worker_seed_hex(w_id, f"task2:{trial_idx}")) for w_id in range(p)]
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    results = []
    with ProcessPoolExecutor(max_workers=p) as ex:
        for item in ex.map(_membw_worker, tasks, chunksize=1):
            results.append(item)
    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    worker_pids: List[int] = []
    part_hashes: List[str] = []
    total_acc = 0
    for pid, w_acc, w_dig in results:
        worker_pids.append(pid)
        part_hashes.append(w_dig)
        total_acc = (total_acc ^ w_acc) & MASK_64
    state_hash = hashlib.sha256(
        f"{p}:{m1}:{m_total}:{total_acc}:{':'.join(part_hashes)}".encode("utf-8")
    ).hexdigest()
    t_red_end = time.perf_counter_ns()

    ru_end = snapshot_rusage()
    t1_ns = time.perf_counter_ns()

    return {
        "task": "task2_membw",
        "mode": mode,
        "machine_id": get_machine_id(),
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "p": p,
        "trial": trial_idx,
        "W1": m1,
        "W_p": m_total,
        "w_ratio": float(p),
        "bytes_per_worker": m1 * 8,
        "total_bytes": m_total * 8,
        "sweeps": SWEEPS,
        "t_start_ns": t0_ns,
        "t_end_ns": t1_ns,
        "T_setup": (t_setup_end - t_setup_start) / 1e9,
        "T_parallel": (t_par_end - t_par_start) / 1e9,
        "T_reduce": (t_red_end - t_red_start) / 1e9,
        "T_p": (t1_ns - t0_ns) / 1e9,
        "rusage_start": ru_start,
        "rusage_end": ru_end,
        "state_sha256": state_hash,
    }


def calibrate_m1(log_path: str, target_sec: float = 150.0) -> int:
    m1 = 4_000_000
    for step in range(1, 10):
        rec = run_trial(p=1, m1=m1, trial_idx=step, mode="calibration")
        rec["T1_ref"] = rec["T_p"]
        rec.update(compute_gustafson_metrics(rec["T_p"], rec["T_setup"] + rec["T_reduce"], rec["T_p"], 1))
        append_jsonl(log_path, rec)
        dt = rec["T_p"]
        print(f"[task2 calib {step}] M1={m1} ({m1*8/(1024*1024):.1f} MB) -> T1={dt:.2f}s", flush=True)
        if 0.88 * target_sec <= dt <= 1.12 * target_sec:
            return m1
        ratio = target_sec / max(dt, 0.05)
        ratio = max(0.4, min(5.0, ratio))
        m1 = max(250_000, int(round(m1 * ratio)))
    return m1


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 2: Memory Bandwidth & Cache Contention")
    parser.add_argument("--log", default="logs/task2.jsonl")
    parser.add_argument("--m1", type=int, default=0)
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()

    if args.m1 > 0:
        m1 = args.m1
        base = run_trial(p=1, m1=m1, trial_idx=0, mode="baseline_ref")
        t1_ref = base["T_p"]
        base["T1_ref"] = t1_ref
        base.update(compute_gustafson_metrics(base["T_p"], base["T_setup"] + base["T_reduce"], t1_ref, 1))
        append_jsonl(args.log, base)
    else:
        m1 = calibrate_m1(args.log, 150.0)
        t1_ref = None

    for p in [1, 2, 4, 8]:
        for tr in range(1, args.trials + 1):
            rec = run_trial(p=p, m1=m1, trial_idx=tr, mode="trial")
            if t1_ref is None and p == 1:
                t1_ref = rec["T_p"]
            ref = t1_ref if t1_ref is not None else rec["T_p"]
            rec["T1_ref"] = ref
            rec.update(
                compute_gustafson_metrics(
                    t_total=rec["T_p"],
                    t_serial_component=rec["T_setup"] + rec["T_reduce"],
                    t1_ref=ref,
                    p=p,
                )
            )
            append_jsonl(args.log, rec)
            print(
                f"[task2] p={p} trial={tr} M(p)={p*m1} T_p={rec['T_p']:.2f}s "
                f"alpha={rec['alpha_p']:.4f} E_weak={rec['E_weak']:.4f} S_scaled={rec['S_scaled']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
