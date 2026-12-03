import argparse
import hashlib
import math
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


def _mc_chunk_worker(args: Tuple[int, int, str]) -> Tuple[int, float, float, str]:
    worker_id, n_samples, seed_hex = args
    pid = os.getpid()
    rng = random.Random(int(seed_hex[:16], 16) ^ (worker_id * 1000003))

    acc_sum = 0.0
    acc_comp = 0.0
    inv_n = 1.0 / max(1, n_samples)

    for i in range(n_samples):
        u1 = rng.random()
        u2 = rng.random()
        r = math.sqrt(-2.0 * math.log(u1 if u1 > 1e-15 else 1e-15))
        theta = 6.283185307179586 * u2
        x = r * math.cos(theta)
        y = r * math.sin(theta)
        val = math.exp(-0.5 * (x * x + y * y)) * (1.0 + 0.25 * math.sin(x * 3.141592653589793 + i * inv_n))
        t = acc_sum + val
        if abs(acc_sum) >= abs(val):
            acc_comp += (acc_sum - t) + val
        else:
            acc_comp += (val - t) + acc_sum
        acc_sum = t

    total = acc_sum + acc_comp
    digest = hashlib.sha256(f"{worker_id}:{pid}:{n_samples}:{total:.15e}".encode("utf-8")).hexdigest()
    return pid, total, acc_comp, digest


def run_single_trial(p: int, n1: int, trial_idx: int, mode: str = "trial") -> Dict[str, Any]:
    t0_ns = time.perf_counter_ns()
    ru_start = snapshot_rusage()

    t_setup_start = time.perf_counter_ns()
    n_total = p * n1
    tasks = [(w_id, n1, worker_seed_hex(w_id, f"task1:{trial_idx}")) for w_id in range(p)]
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    worker_results = []
    with ProcessPoolExecutor(max_workers=p) as ex:
        for res in ex.map(_mc_chunk_worker, tasks, chunksize=1):
            worker_results.append(res)
    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    agg_sum = 0.0
    agg_comp = 0.0
    worker_pids: List[int] = []
    part_digests: List[str] = []
    for pid, w_sum, w_comp, w_dig in worker_results:
        worker_pids.append(pid)
        part_digests.append(w_dig)
        t = agg_sum + w_sum
        if abs(agg_sum) >= abs(w_sum):
            agg_comp += (agg_sum - t) + w_sum + w_comp
        else:
            agg_comp += (w_sum - t) + agg_sum + w_comp
        agg_sum = t

    final_val = agg_sum + agg_comp
    state_hash = hashlib.sha256(
        f"{p}:{n1}:{n_total}:{final_val:.15e}:{':'.join(part_digests)}".encode("utf-8")
    ).hexdigest()
    t_red_end = time.perf_counter_ns()

    ru_end = snapshot_rusage()
    t1_ns = time.perf_counter_ns()

    t_setup = (t_setup_end - t_setup_start) / 1e9
    t_parallel = (t_par_end - t_par_start) / 1e9
    t_reduce = (t_red_end - t_red_start) / 1e9
    t_total = (t1_ns - t0_ns) / 1e9

    return {
        "task": "task1_mc",
        "mode": mode,
        "machine_id": get_machine_id(),
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "p": p,
        "trial": trial_idx,
        "W1": n1,
        "W_p": n_total,
        "w_ratio": float(p),
        "t_start_ns": t0_ns,
        "t_end_ns": t1_ns,
        "T_setup": t_setup,
        "T_parallel": t_parallel,
        "T_reduce": t_reduce,
        "T_p": t_total,
        "rusage_start": ru_start,
        "rusage_end": ru_end,
        "final_value": final_val,
        "state_sha256": state_hash,
    }


def calibrate_n1(log_path: str, target_min: float = 180.0, target_max: float = 210.0) -> int:
    n1 = 250_000
    for step in range(1, 12):
        rec = run_single_trial(p=1, n1=n1, trial_idx=step, mode="calibration")
        rec["T1_ref"] = rec["T_p"]
        rec.update(compute_gustafson_metrics(rec["T_p"], rec["T_setup"] + rec["T_reduce"], rec["T_p"], 1))
        append_jsonl(log_path, rec)
        dt = rec["T_p"]
        print(f"[calib step {step}] N1={n1} -> T1={dt:.2f}s", flush=True)
        if target_min <= dt <= target_max:
            return n1
        target_mid = 0.5 * (target_min + target_max)
        ratio = target_mid / max(dt, 0.05)
        ratio = max(1.25, min(6.0, ratio)) if dt < target_min else max(0.5, min(0.9, ratio))
        n1 = max(10_000, int(round(n1 * ratio)))
    return n1


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 1: Calibration & Embarrassingly Parallel MC Weak Scaling")
    parser.add_argument("--log", default="logs/task1.jsonl")
    parser.add_argument("--n1", type=int, default=0, help="Optional fixed N1; 0 triggers auto-calibration")
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    if args.n1 > 0:
        n1 = args.n1
        base_rec = run_single_trial(p=1, n1=n1, trial_idx=0, mode="baseline_ref")
        t1_ref = base_rec["T_p"]
        base_rec["T1_ref"] = t1_ref
        base_rec.update(compute_gustafson_metrics(base_rec["T_p"], base_rec["T_setup"] + base_rec["T_reduce"], t1_ref, 1))
        append_jsonl(args.log, base_rec)
    else:
        n1 = calibrate_n1(args.log, 180.0, 210.0)
        t1_ref = None

    p_values = [1, 2, 4, 8]
    for p in p_values:
        for tr in range(1, args.trials + 1):
            rec = run_single_trial(p=p, n1=n1, trial_idx=tr, mode="trial")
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
                f"[task1] p={p} trial={tr} N(p)={p*n1} T_p={rec['T_p']:.2f}s "
                f"alpha={rec['alpha_p']:.4f} E_weak={rec['E_weak']:.4f} S_scaled={rec['S_scaled']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
