"""
Lab 1.4: Non-Blocking Ring Shift with Latency Hiding.

Run with:
    mpirun --oversubscribe -np 8 python3 lab04_ring_overlap.py
"""
import getpass
import hashlib
import os
import socket
import numpy as np
from mpi4py import MPI


def get_seed() -> tuple[str, str, int]:
    user = getpass.getuser()
    host = socket.gethostname()
    seed = int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)
    return user, host, seed


def do_local_compute(A: np.ndarray, x: np.ndarray) -> float:
    y = A @ x
    return float(np.dot(x, y))


def run_ring(comm: MPI.Comm, seed: int, overlap: bool) -> tuple[float, bool, float]:
    rank = comm.Get_rank()
    size = comm.Get_size()
    vec_len = 2_000_000

    init_val = (seed % 97) + rank * 0.5
    cur_buf = np.full(vec_len, init_val, dtype=np.float64)
    orig_buf = cur_buf.copy()

    mat_dim = 1024
    rng = np.random.default_rng(seed + rank * 131)
    A = rng.standard_normal((mat_dim, mat_dim), dtype=np.float64) * 0.01
    x = rng.standard_normal(mat_dim, dtype=np.float64)

    dst = (rank + 1) % size
    src = (rank - 1) % size

    acc = 0.0
    comm.Barrier()
    t0 = MPI.Wtime()

    for _hop in range(size):
        next_buf = np.empty(vec_len, dtype=np.float64)
        req_recv = comm.Irecv(next_buf, source=src, tag=77)
        req_send = comm.Isend(cur_buf, dest=dst, tag=77)

        if overlap:
            acc += do_local_compute(A, x)
            MPI.Request.Waitall([req_recv, req_send])
        else:
            MPI.Request.Waitall([req_recv, req_send])
            acc += do_local_compute(A, x)

        cur_buf = next_buf

    elapsed = MPI.Wtime() - t0
    ok = bool(np.allclose(cur_buf, orig_buf, rtol=0.0, atol=0.0))
    return elapsed, ok, acc


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    user, host, seed = get_seed()

    t_ser, ok_ser, acc_ser = run_ring(comm, seed, overlap=False)
    t_ovl, ok_ovl, acc_ovl = run_ring(comm, seed, overlap=True)

    all_ok = comm.allreduce(ok_ser and ok_ovl, op=MPI.LAND)
    max_ser = comm.reduce(t_ser, op=MPI.MAX, root=0)
    max_ovl = comm.reduce(t_ovl, op=MPI.MAX, root=0)
    per_rank = comm.gather((rank, os.getpid(), t_ser, t_ovl, ok_ser and ok_ovl), root=0)

    if rank == 0:
        print(f"User={user} | Hostname={host} | Seed S={seed} | Ranks={size}")
        print(f"{\'Rank\':>4} | {\'PID\':>8} | {\'Serialized (s)\':>14} | {\'Overlapped (s)\':>14} | {\'Recovered\':>9}")
        print("-" * 64)
        for r, pid, ts, to, ok in sorted(per_rank):
            print(f"{r:>4} | {pid:>8} | {ts:>14.4f} | {to:>14.4f} | {str(ok):>9}")
        speedup = max_ser / max_ovl if max_ovl > 0 else float("inf")
        print(f"\nMax Serialized Time: {max_ser:.4f} s | Max Overlapped Time: {max_ovl:.4f} s | Ratio: {speedup:.2f}x")
        print(f"All ranks recovered exact initial vector: {all_ok} (checksum={acc_ser + acc_ovl:.4f})")


if __name__ == "__main__":
    main()
