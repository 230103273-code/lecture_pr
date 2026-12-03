import argparse
import hashlib
import os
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


def _extract_worker(args: Tuple[int, int, str]) -> Tuple[int, List[Tuple[int, int, int]], str]:
    worker_id, k_records, seed_hex = args
    pid = os.getpid()
    h_state = int(seed_hex[:16], 16) ^ (worker_id * 0xD1B54A32D192ED03)
    mask64 = (1 << 64) - 1
    candidates: List[Tuple[int, int, int]] = []

    for idx in range(k_records):
        h_state = (h_state * 2862933555777941757 + 3037000493) & mask64
        tag = (h_state >> 16) & 0xFFFFFFFF
        payload = ((h_state ^ (idx * 2654435761)) * 11400714819323198485) & mask64
        if (tag & 0x1F) == 0:
            bucket = tag & 0x3FF
            score = (payload ^ tag) & 0xFFFFFFFFFFFF
            candidates.append((bucket, score, (idx * 131 + worker_id) & 0xFFFFFFFF))

    digest = hashlib.sha256(f"{worker_id}:{pid}:{k_records}:{len(candidates)}".encode("utf-8")).hexdigest()
    return pid, candidates, digest


def run_trial(p: int, k1: int, trial_idx: int, mode: str = "trial") -> Dict[str, Any]:
    t0_ns = time.perf_counter_ns()
    ru_start = snapshot_rusage()

    t_setup_start = time.perf_counter_ns()
    k_total = p * k1
    tasks = [(w_id, k1, worker_seed_hex(w_id, f"task3:{trial_idx}")) for w_id in range(p)]
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    worker_outputs = []
    with ProcessPoolExecutor(max_workers=p) as ex:
        for out in ex.map(_extract_worker, tasks, chunksize=1):
            worker_outputs.append(out)
    t_par_end = time.perf_counter_ns()

    t_red_start = time.perf_counter_ns()
    worker_pids: List[int] = []
    part_hashes: List[str] = []
    merged: List[Tuple[int, int, int]] = []
    for pid, cand_list, dig in worker_outputs:
        worker_pids.append(pid)
        part_hashes.append(dig)
        merged.extend(cand_list)

    seen = set()
    deduped: List[Tuple[int, int, int]] = []
    for item in merged:
        key = (item[0], item[1])
        if key not in seen:
            seen.add(key)
            deduped.append(item)

    corr_acc = 0
    n_dedup = len(deduped)
    for i in range(n_dedup):
        b_i, s_i, x_i = deduped[i]
        j_end = min(n_dedup, i + 16)
        for j in range(i + 1, j_end):
            b_j, s_j, x_j = deduped[j]
            if b_i == b_j:
                corr_acc = (corr_acc + ((s_i ^ s_j) + (x_i * x_j))) & ((1 << 64) - 1)

    deduped.sort()
    top_slice = deduped[:256]
    state_hash = hashlib.sha256(
        f"{p}:{k1}:{k_total}:{n_dedup}:{corr_acc}:{top_slice}:{':'.join(part_hashes)}".encode("utf-8")
    ).hexdigest()
    t_red_end = time.perf_counter_ns()

    ru_end = snapshot_rusage()
    t1_ns = time.perf_counter_ns()

    return {
        "task": "task3_serial_dom",
        "mode": mode,
        "machine_id": get_machine_id(),
        "parent_pid": os.getpid(),
        "worker_pids": worker_pids,
        "p": p,
        "trial": trial_idx,
        "W1": k1,
        "W_p": k_total,
        "w_ratio": float(p),
        "candidates_total": len(merged),
        "candidates_dedup": n_dedup,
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


def calibrate_k1(log_path: str, target_sec: float = 150.0) -> int:
    k1 = 1_500_000
    for step in range(1, 10):
        rec = run_trial(p=1, k1=k1, trial_idx=step, mode="calibration")
        rec["T1_ref"] = rec["T_p"]
        rec.update(compute_gustafson_metrics(rec["T_p"], rec["T_setup"] + rec["T_reduce"], rec["T_p"], 1))
        append_jsonl(log_path, rec)
        dt = rec["T_p"]
        print(f"[task3 calib {step}] K1={k1} -> T1={dt:.2f}s", flush=True)
        if 0.88 * target_sec <= dt <= 1.12 * target_sec:
            return k1
        ratio = max(0.4, min(5.0, target_sec / max(dt, 0.05)))
        k1 = max(50_000, int(round(k1 * ratio)))
    return k1


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 3: Non-Negligible Serial Aggregation")
    parser.add_argument("--log", default="logs/task3.jsonl")
    parser.add_argument("--k1", type=int, default=0)
    parser.add_argument("--trials", type=int, default=2)
    args = parser.parse_args()

    if args.k1 > 0:
        k1 = args.k1
        base = run_trial(p=1, k1=k1, trial_idx=0, mode="baseline_ref")
        t1_ref = base["T_p"]
        base["T1_ref"] = t1_ref
        base.update(compute_gustafson_metrics(base["T_p"], base["T_setup"] + base["T_reduce"], t1_ref, 1))
        append_jsonl(args.log, base)
    else:
        k1 = calibrate_k1(args.log, 150.0)
        t1_ref = None

    for p in [1, 2, 4, 8]:
        for tr in range(1, args.trials + 1):
            rec = run_trial(p=p, k1=k1, trial_idx=tr, mode="trial")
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
                f"[task3] p={p} trial={tr} K(p)={p*k1} T_p={rec['T_p']:.2f}s "
                f"alpha={rec['alpha_p']:.4f} E_weak={rec['E_weak']:.4f} S_scaled={rec['S_scaled']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
