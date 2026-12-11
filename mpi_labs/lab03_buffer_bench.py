"""
Lab 1.3: Pickle Serialization Overhead vs. Direct Buffer Protocol.

Run with:
    mpirun --oversubscribe -np 4 python3 lab03_buffer_bench.py

[Memory-Layout Error Analysis — Record Observed Output]
- Passing a strided non-contiguous slice like M[:, ::2] directly to comm.Bcast(buf, root=0)
  typically raises ValueError (e.g., ndarray is not C-contiguous) in mpi4py because
  raw buffer exports require contiguous memory matching the MPI datatype layout.
- Converting via np.ascontiguousarray(M[:, ::2]) creates a compact C-contiguous copy
  before broadcasting.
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


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    user, host, seed = get_seed()

    rows, cols = 4096, 4096
    warmups = 2
    iters = 15

    if rank == 0:
        rng = np.random.default_rng(seed)
        M = rng.standard_normal((rows, cols), dtype=np.float64)
        print(
            f"User={user} | Hostname={host} | Seed S={seed} | Ranks={size} | "
            f"Matrix={(rows, cols)} float64 ({M.nbytes / (1024**2):.1f} MiB)"
        )
    else:
        M = None

    bcast_times = []
    for i in range(warmups + iters):
        comm.Barrier()
        t0 = MPI.Wtime()
        obj = comm.bcast(M if rank == 0 else None, root=0)
        dt = MPI.Wtime() - t0
        if i >= warmups:
            bcast_times.append(dt)
        if rank != 0 and i == warmups + iters - 1:
            assert isinstance(obj, np.ndarray) and obj.shape == (rows, cols)

    buf = np.empty((rows, cols), dtype=np.float64)
    if rank == 0:
        buf[:] = M

    Bcast_times = []
    for i in range(warmups + iters):
        comm.Barrier()
        t0 = MPI.Wtime()
        comm.Bcast(buf, root=0)
        dt = MPI.Wtime() - t0
        if i >= warmups:
            Bcast_times.append(dt)

    slice_err_msg = None
    if rank == 0:
        non_contig = M[:, ::2]
        try:
            comm.Bcast(non_contig, root=0)
        except Exception as exc:
            slice_err_msg = f"{type(exc).__name__}: {exc}"

    contig_slice = np.ascontiguousarray(M[:, ::2]) if rank == 0 else np.empty((rows, cols // 2), dtype=np.float64)
    comm.Bcast(contig_slice, root=0)

    avg_bcast = sum(bcast_times) / len(bcast_times)
    avg_Bcast = sum(Bcast_times) / len(Bcast_times)
    min_bcast = min(bcast_times)
    min_Bcast = min(Bcast_times)

    local_summary = (rank, os.getpid(), avg_bcast, min_bcast, avg_Bcast, min_Bcast, slice_err_msg)
    all_summaries = comm.gather(local_summary, root=0)

    if rank == 0:
        print("\nTiming Summary (15 measured iterations after 2 warmup runs):")
        print(f"{\'Rank\':>4} | {\'PID\':>8} | {\'comm.bcast avg (ms)\':>20} | {\'comm.Bcast avg (ms)\':>20} | {\'Speedup (avg)\':>13}")
        print("-" * 78)
        for r, pid, a_pkl, _, a_buf, _, _ in sorted(all_summaries):
            sp = a_pkl / a_buf if a_buf > 0 else float("inf")
            print(f"{r:>4} | {pid:>8} | {a_pkl*1000:>20.3f} | {a_buf*1000:>20.3f} | {sp:>12.2f}x")
        print(f"\nNon-contiguous M[:, ::2] direct Bcast result: {slice_err_msg}")
        print(
            f"Contiguous slice shape after Bcast on rank 0: {contig_slice.shape}, "
            f"contiguous={contig_slice.flags[\'C_CONTIGUOUS\']}"
        )


if __name__ == "__main__":
    main()
