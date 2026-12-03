import argparse
import array
import hashlib
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import random
import time
from typing import Any, Dict, List, Tuple

from telemetry import (
    append_jsonl,
    compute_gustafson_metrics,
    get_machine_id,
    snapshot_rusage,
    worker_seed_hex,
)

STEPS = 25
DT = 1e-4
EPS2 = 1e-6


def _init_particles(n_particles: int, seed_hex: str) -> Tuple[List[float], List[float], List[float], List[float], List[float], List[float], List[float]]:
    rng = random.Random(int(seed_hex[:16], 16))
    x = [rng.uniform(-10.0, 10.0) for _ in range(n_particles)]
    y = [rng.uniform(-10.0, 10.0) for _ in range(n_particles)]
    z = [rng.uniform(-10.0, 10.0) for _ in range(n_particles)]
    vx = [rng.uniform(-0.5, 0.5) for _ in range(n_particles)]
    vy = [rng.uniform(-0.5, 0.5) for _ in range(n_particles)]
    vz = [rng.uniform(-0.5, 0.5) for _ in range(n_particles)]
    m = [rng.uniform(0.5, 2.0) for _ in range(n_particles)]
    return x, y, z, vx, vy, vz, m


def _force_range_ipc(
    args: Tuple[int, int, List[float], List[float], List[float], List[float]]
) -> Tuple[int, List[float], List[float], List[float]]:
    start, end, x, y, z, m = args
    pid = os.getpid()
    n = len(x)
    ax_part = [0.0] * (end - start)
    ay_part = [0.0] * (end - start)
    az_part = [0.0] * (end - start)

    for idx_local, i in enumerate(range(start, end)):
        xi = x[i]
        yi = y[i]
        zi = z[i]
        fx = 0.0
        fy = 0.0
        fz = 0.0
        for j in range(n):
            if i == j:
                continue
            dx = x[j] - xi
            dy = y[j] - yi
            dz = z[j] - zi
            dist2 = dx * dx + dy * dy + dz * dz + EPS2
            inv_dist3 = 1.0 / (dist2 * math.sqrt(dist2))
            s = m[j] * inv_dist3
            fx += dx * s
            fy += dy * s
            fz += dz * s
        ax_part[idx_local] = fx
        ay_part[idx_local] = fy
        az_part[idx_local] = fz

    return pid, ax_part, ay_part, az_part


def _hash_particles(n: int, x: List[float], y: List[float], z: List[float], vx: List[float], vy: List[float], vz: List[float]) -> str:
    h = hashlib.sha256()
    h.update(f"{n}:".encode("utf-8"))
    for i in range(n):
        h.update(
            f"{x[i]:.12f},{y[i]:.12f},{z[i]:.12f},{vx[i]:.12f},{vy[i]:.12f},{vz[i]:.12f};".encode("utf-8")
        )
    return h.hexdigest()


def run_ipc_trial(p: int, n_particles: int, trial_idx: int, t1_ref: float, mode: str) -> Dict[str, Any]:
    t0_ns = time.perf_counter_ns()
    ru_start = snapshot_rusage()

    t_setup_start = time.perf_counter_ns()
    x, y, z, vx, vy, vz, m = _init_particles(n_particles, worker_seed_hex(0, f"nbody_init:{n_particles}"))
    ranges: List[Tuple[int, int]] = []
    base = n_particles // p
    rem = n_particles % p
    cur = 0
    for w in range(p):
        cnt = base + (1 if w < rem else 0)
        ranges.append((cur, cur + cnt))
        cur += cnt
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    t_red_acc_ns = 0
    worker_pids_set = set()

    with mp.Pool(processes=p) as pool:
        for _step in range(STEPS):
            tasks = [(s, e, x, y, z, m) for (s, e) in ranges]
            parts = pool.map(_force_range_ipc, tasks)

            r0 = time.perf_counter_ns()
            for pid, ax_p, ay_p, az_p in parts:
                worker_pids_set.add(pid)
            for (s, e), (_, ax_p, ay_p, az_p) in zip(ranges, parts):
                for k_idx, i in enumerate(range(s, e)):
                    vx[i] += ax_p[k_idx] * DT
                    vy[i] += ay_p[k_idx] * DT
                    vz[i] += az_p[k_idx] * DT
                    x[i] += vx[i] * DT
                    y[i] += vy[i] * DT
                    z[i] += vz[i] * DT
            t_red_acc_ns += time.perf_counter_ns() - r0

    t_par_end = time.perf_counter_ns()

    r_fin_0 = time.perf_counter_ns()
    state_hash = _hash_particles(n_particles, x, y, z, vx, vy, vz)
    t_red_acc_ns += time.perf_counter_ns() - r_fin_0

    ru_end = snapshot_rusage()
    t1_ns = time.perf_counter_ns()

    t_setup = (t_setup_end - t_setup_start) / 1e9
    t_reduce = t_red_acc_ns / 1e9
    t_total = (t1_ns - t0_ns) / 1e9
    t_parallel = max(0.0, t_total - t_setup - t_reduce)

    rec = {
        "task": "task4_nbody_weak",
        "comm_mode": "ipc",
        "mode": mode,
        "machine_id": get_machine_id(),
        "parent_pid": os.getpid(),
        "worker_pids": sorted(worker_pids_set),
        "p": p,
        "trial": trial_idx,
        "N": n_particles,
        "steps": STEPS,
        "w_ratio": float(p),
        "t_start_ns": t0_ns,
        "t_end_ns": t1_ns,
        "T_setup": t_setup,
        "T_parallel": t_parallel,
        "T_reduce": t_reduce,
        "T_p": t_total,
        "T1_ref": t1_ref,
        "rusage_start": ru_start,
        "rusage_end": ru_end,
        "state_sha256": state_hash,
    }
    rec.update(compute_gustafson_metrics(t_total, t_setup + t_reduce, t1_ref, p))
    return rec


def _shm_worker(
    w_id: int,
    start: int,
    end: int,
    n_particles: int,
    shm_name: str,
    barrier: Any,
    pid_queue: Any,
) -> None:
    pid_queue.put((w_id, os.getpid()))
    existing = shared_memory.SharedMemory(name=shm_name)
    buf = existing.buf
    stride_elems = n_particles

    def _view(idx_arr: int) -> memoryview:
        off = idx_arr * stride_elems * 8
        return buf[off : off + stride_elems * 8]

    x_mem = _view(0)
    y_mem = _view(1)
    z_mem = _view(2)
    m_mem = _view(6)

    for _step in range(STEPS):
        barrier.wait()

        arr_x = array.array("d")
        arr_y = array.array("d")
        arr_z = array.array("d")
        arr_m = array.array("d")
        arr_x.frombytes(x_mem)
        arr_y.frombytes(y_mem)
        arr_z.frombytes(z_mem)
        arr_m.frombytes(m_mem)

        ax_local = [0.0] * (end - start)
        ay_local = [0.0] * (end - start)
        az_local = [0.0] * (end - start)

        for loc_i, i in enumerate(range(start, end)):
            xi = arr_x[i]
            yi = arr_y[i]
            zi = arr_z[i]
            fx = 0.0
            fy = 0.0
            fz = 0.0
            for j in range(n_particles):
                if i == j:
                    continue
                dx = arr_x[j] - xi
                dy = arr_y[j] - yi
                dz = arr_z[j] - zi
                dist2 = dx * dx + dy * dy + dz * dz + EPS2
                inv_dist3 = 1.0 / (dist2 * math.sqrt(dist2))
                s = arr_m[j] * inv_dist3
                fx += dx * s
                fy += dy * s
                fz += dz * s
            ax_local[loc_i] = fx
            ay_local[loc_i] = fy
            az_local[loc_i] = fz

        off_ax = (7 * stride_elems + start) * 8
        off_ay = (8 * stride_elems + start) * 8
        off_az = (9 * stride_elems + start) * 8
        buf[off_ax : off_ax + (end - start) * 8] = array.array("d", ax_local).tobytes()
        buf[off_ay : off_ay + (end - start) * 8] = array.array("d", ay_local).tobytes()
        buf[off_az : off_az + (end - start) * 8] = array.array("d", az_local).tobytes()

        barrier.wait()

    existing.close()


def run_shm_trial(p: int, n_particles: int, trial_idx: int, t1_ref: float, mode: str) -> Dict[str, Any]:
    t0_ns = time.perf_counter_ns()
    ru_start = snapshot_rusage()

    t_setup_start = time.perf_counter_ns()
    x, y, z, vx, vy, vz, m = _init_particles(n_particles, worker_seed_hex(0, f"nbody_init:{n_particles}"))
    nbytes = 10 * n_particles * 8
    shm = shared_memory.SharedMemory(create=True, size=nbytes)
    barrier = mp.Barrier(p + 1)
    pid_queue: mp.Queue = mp.Queue()

    ranges: List[Tuple[int, int]] = []
    base = n_particles // p
    rem = n_particles % p
    cur = 0
    for w in range(p):
        cnt = base + (1 if w < rem else 0)
        ranges.append((cur, cur + cnt))
        cur += cnt

    procs = []
    for w_id, (s, e) in enumerate(ranges):
        pr = mp.Process(target=_shm_worker, args=(w_id, s, e, n_particles, shm.name, barrier, pid_queue))
        pr.start()
        procs.append(pr)

    worker_pids = [pid_queue.get(timeout=20)[1] for _ in range(p)]
    t_setup_end = time.perf_counter_ns()

    t_par_start = time.perf_counter_ns()
    t_red_acc_ns = 0

    for _step in range(STEPS):
        r0 = time.perf_counter_ns()
        buf = shm.buf
        stride = n_particles * 8
        buf[0 * stride : 1 * stride] = array.array("d", x).tobytes()
        buf[1 * stride : 2 * stride] = array.array("d", y).tobytes()
        buf[2 * stride : 3 * stride] = array.array("d", z).tobytes()
        buf[6 * stride : 7 * stride] = array.array("d", m).tobytes()
        t_red_acc_ns += time.perf_counter_ns() - r0

        barrier.wait()
        barrier.wait()

        r1 = time.perf_counter_ns()
        ax = array.array("d")
        ay = array.array("d")
        az = array.array("d")
        ax.frombytes(shm.buf[7 * stride : 8 * stride])
        ay.frombytes(shm.buf[8 * stride : 9 * stride])
        az.frombytes(shm.buf[9 * stride : 10 * stride])
        for i in range(n_particles):
            vx[i] += ax[i] * DT
            vy[i] += ay[i] * DT
            vz[i] += az[i] * DT
            x[i] += vx[i] * DT
            y[i] += vy[i] * DT
            z[i] += vz[i] * DT
        t_red_acc_ns += time.perf_counter_ns() - r1

    for pr in procs:
        pr.join()
    shm.close()
    try:
        shm.unlink()
    except FileNotFoundError:
        pass

    t_par_end = time.perf_counter_ns()

    r_fin = time.perf_counter_ns()
    state_hash = _hash_particles(n_particles, x, y, z, vx, vy, vz)
    t_red_acc_ns += time.perf_counter_ns() - r_fin

    ru_end = snapshot_rusage()
    t1_ns = time.perf_counter_ns()

    t_setup = (t_setup_end - t_setup_start) / 1e9
    t_reduce = t_red_acc_ns / 1e9
    t_total = (t1_ns - t0_ns) / 1e9
    t_parallel = max(0.0, t_total - t_setup - t_reduce)

    rec = {
        "task": "task4_nbody_weak",
        "comm_mode": "shm",
        "mode": mode,
        "machine_id": get_machine_id(),
        "parent_pid": os.getpid(),
        "worker_pids": sorted(worker_pids),
        "p": p,
        "trial": trial_idx,
        "N": n_particles,
        "steps": STEPS,
        "w_ratio": float(p),
        "t_start_ns": t0_ns,
        "t_end_ns": t1_ns,
        "T_setup": t_setup,
        "T_parallel": t_parallel,
        "T_reduce": t_reduce,
        "T_p": t_total,
        "T1_ref": t1_ref,
        "rusage_start": ru_start,
        "rusage_end": ru_end,
        "state_sha256": state_hash,
    }
    rec.update(compute_gustafson_metrics(t_total, t_setup + t_reduce, t1_ref, p))
    return rec


def calibrate_n1(log_path: str, target_sec: float = 160.0) -> int:
    n1 = 450
    for step in range(1, 10):
        rec = run_shm_trial(p=1, n_particles=n1, trial_idx=step, t1_ref=1.0, mode="calibration")
        rec["T1_ref"] = rec["T_p"]
        rec.update(compute_gustafson_metrics(rec["T_p"], rec["T_setup"] + rec["T_reduce"], rec["T_p"], 1))
        append_jsonl(log_path, rec)
        dt = rec["T_p"]
        print(f"[task4 calib {step}] N1={n1} -> T1={dt:.2f}s", flush=True)
        if 0.88 * target_sec <= dt <= 1.12 * target_sec:
            return n1
        scale = math.sqrt(target_sec / max(dt, 0.05))
        scale = max(0.6, min(2.2, scale))
        n1 = max(80, int(round(n1 * scale)))
    return n1


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 4: Iso-Work N-Body Weak Scaling (IPC vs SharedMemory)")
    parser.add_argument("--log", default="logs/task4.jsonl")
    parser.add_argument("--n1", type=int, default=0)
    args = parser.parse_args()

    if args.n1 > 0:
        n1 = args.n1
        base = run_shm_trial(p=1, n_particles=n1, trial_idx=0, t1_ref=1.0, mode="baseline_ref")
        t1_ref = base["T_p"]
        base["T1_ref"] = t1_ref
        base.update(compute_gustafson_metrics(base["T_p"], base["T_setup"] + base["T_reduce"], t1_ref, 1))
        append_jsonl(args.log, base)
    else:
        n1 = calibrate_n1(args.log, 160.0)
        t1_ref = None

    for p in [1, 2, 4, 8]:
        n_p = int(round(math.sqrt(p) * n1))
        rec_ipc = run_ipc_trial(p=p, n_particles=n_p, trial_idx=1, t1_ref=t1_ref or 1.0, mode="trial_ipc")
        if t1_ref is None and p == 1:
            t1_ref = rec_ipc["T_p"]
            rec_ipc["T1_ref"] = t1_ref
            rec_ipc.update(
                compute_gustafson_metrics(
                    rec_ipc["T_p"], rec_ipc["T_setup"] + rec_ipc["T_reduce"], t1_ref, p
                )
            )
        append_jsonl(args.log, rec_ipc)

        rec_shm = run_shm_trial(p=p, n_particles=n_p, trial_idx=1, t1_ref=t1_ref or rec_ipc["T_p"], mode="trial_shm")
        if t1_ref is not None:
            rec_shm["T1_ref"] = t1_ref
            rec_shm.update(
                compute_gustafson_metrics(
                    rec_shm["T_p"], rec_shm["T_setup"] + rec_shm["T_reduce"], t1_ref, p
                )
            )
        append_jsonl(args.log, rec_shm)

        hash_match = rec_ipc["state_sha256"] == rec_shm["state_sha256"]
        print(
            f"[task4] p={p} N(p)={n_p} hash_match={hash_match} "
            f"IPC={rec_ipc['T_p']:.2f}s SHM={rec_shm['T_p']:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
