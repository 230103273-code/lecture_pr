import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

REQUIRED_KEYS = {
    "task",
    "parent_pid",
    "worker_pids",
    "p",
    "T_setup",
    "T_parallel",
    "T_reduce",
    "T_p",
    "rusage_start",
    "rusage_end",
    "state_sha256",
}


def load_and_validate_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing log file: {path}")
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            missing = REQUIRED_KEYS - set(obj.keys())
            if missing:
                raise ValueError(f"{path}:{line_no} missing keys: {sorted(missing)}")
            if not isinstance(obj["state_sha256"], str) or len(obj["state_sha256"]) != 64:
                raise ValueError(f"{path}:{line_no} invalid state_sha256")
            if obj["T_p"] <= 0:
                raise ValueError(f"{path}:{line_no} non-positive T_p")
            records.append(obj)
    if not records:
        raise ValueError(f"{path} contains no records")
    return records


def check_task4_hash_consistency(task4_records: List[Dict[str, Any]]) -> None:
    grouped: Dict[Tuple[int, int, int], Dict[str, str]] = defaultdict(dict)
    for r in task4_records:
        comm = r.get("comm_mode", "")
        if comm in ("ipc", "shm"):
            key = (int(r["p"]), int(r["N"]), int(r.get("trial", 1)))
            grouped[key][comm] = r["state_sha256"]

    if not grouped:
        raise ValueError("No IPC/SHM pairs found in logs/task4.jsonl")

    for key, modes in sorted(grouped.items()):
        if "ipc" not in modes or "shm" not in modes:
            raise ValueError(f"Incomplete IPC/SHM pair for p={key[0]}, N={key[1]}, trial={key[2]}")
        if modes["ipc"] != modes["shm"]:
            raise AssertionError(
                f"Hash mismatch for p={key[0]}, N={key[1]}: ipc={modes['ipc']} vs shm={modes['shm']}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Gustafson scaling telemetry logs and print summary table")
    parser.add_argument("--logs-dir", default="logs")
    parser.add_argument("--min-runtime-sec", type=float, default=5700.0)
    args = parser.parse_args()

    task_files = [
        ("task1_mc", os.path.join(args.logs_dir, "task1.jsonl")),
        ("task2_membw", os.path.join(args.logs_dir, "task2.jsonl")),
        ("task3_serial_dom", os.path.join(args.logs_dir, "task3.jsonl")),
        ("task4_nbody_weak", os.path.join(args.logs_dir, "task4.jsonl")),
    ]

    all_by_task: Dict[str, List[Dict[str, Any]]] = {}
    cumulative_runtime_sec = 0.0

    for task_name, path in task_files:
        recs = load_and_validate_jsonl(path)
        all_by_task[task_name] = recs
        cumulative_runtime_sec += sum(float(r["T_p"]) for r in recs)

    check_task4_hash_consistency(all_by_task["task4_nbody_weak"])

    print("=== GUSTAFSON WEAK-SCALING VERIFICATION REPORT ===")
    print(f"Total records validated : {sum(len(v) for v in all_by_task.values())}")
    print(f"Cumulative T_p runtime: {cumulative_runtime_sec:.2f}s (target >= {args.min_runtime_sec:.1f}s)")
    print("Task 4 IPC vs SHM SHA-256 consistency: PASS")
    print()

    header = f"{'Task':<18} | {'p':>2} | {'W(p)/W1':>8} | {'T_p (s)':>9} | {'alpha_p':>8} | {'E_weak':>8} | {'S_scaled':>8}"
    sep = "-" * len(header)
    print(header)
    print(sep)

    for task_name, recs in all_by_task.items():
        buckets: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
        for r in recs:
            b_key = (int(r["p"]), r.get("comm_mode", "")) if task_name == "task4_nbody_weak" else (int(r["p"]),)
            buckets[b_key].append(r)

        for b_key in sorted(buckets.keys()):
            group = buckets[b_key]
            p_val = group[0]["p"]
            label = task_name if not b_key[1:] or not b_key[1] else f"{task_name}[{b_key[1]}]"
            w_ratio = sum(float(x.get("w_ratio", p_val)) for x in group) / len(group)
            avg_tp = sum(float(x["T_p"]) for x in group) / len(group)
            avg_alpha = sum(float(x.get("alpha_p", 0.0)) for x in group) / len(group)
            avg_eweak = sum(float(x.get("E_weak", 0.0)) for x in group) / len(group)
            avg_sscaled = sum(float(x.get("S_scaled", 0.0)) for x in group) / len(group)
            print(
                f"{label:<18} | {p_val:>2} | {w_ratio:>8.2f} | {avg_tp:>9.2f} | "
                f"{avg_alpha:>8.4f} | {avg_eweak:>8.4f} | {avg_sscaled:>8.4f}"
            )

    print(sep)
    if cumulative_runtime_sec < args.min_runtime_sec:
        print(
            f"WARNING: Cumulative recorded runtime ({cumulative_runtime_sec:.2f}s) is below "
            f"{args.min_runtime_sec:.1f}s.",
            file=sys.stderr,
        )
        return 1

    print("STATUS: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
