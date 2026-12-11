"""
Lab 3.1: Custom MPI Reduction Operator (Top-K Distributed Merge).

Run with:
    mpirun --oversubscribe -np 6 python3 lab08_custom_op.py
"""
import getpass
import hashlib
import os
import socket
import numpy as np
from mpi4py import MPI


K = 12
PER_RANK = 50_000


def get_seed() -> tuple[str, str, int]:
    user = getpass.getuser()
    host = socket.gethostname()
    seed = int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)
    return user, host, seed


def top_k_unique_desc(arr: np.ndarray, k: int = K) -> np.ndarray:
    uniq = np.unique(arr)
    top = np.sort(uniq)[::-1][:k]
    if top.size < k:
        pad = np.full(k - top.size, -np.inf, dtype=np.float64)
        top = np.concatenate([top, pad])
    return np.ascontiguousarray(top, dtype=np.float64)


def merge_topk_op(invec: np.ndarray, inoutvec: np.ndarray, datatype: MPI.Datatype) -> None:
    _ = datatype
    combined = np.concatenate([invec, inoutvec])
    inoutvec[:] = top_k_unique_desc(combined, K)


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    user, host, seed = get_seed()

    rng = np.random.default_rng(seed + rank * 7919)
    local_samples = rng.random(PER_RANK, dtype=np.float64)
    local_top = top_k_unique_desc(local_samples, K)

    all_samples = comm.gather(local_samples, root=0) if rank == 0 else None

    op = MPI.Op.Create(merge_topk_op, commute=True)
    reduced_top = np.empty(K, dtype=np.float64) if rank == 0 else None

    try:
        comm.Reduce(local_top, reduced_top, op=op, root=0)
    finally:
        op.Free()

    if rank == 0:
        global_all = np.concatenate(all_samples)
        expected_top = top_k_unique_desc(global_all, K)
        exact_match = bool(np.allclose(reduced_top, expected_top, rtol=0.0, atol=0.0))
        print(f"User={user} | Hostname={host} | Seed S={seed} | PID={os.getpid()} | Ranks={size} | Total={global_all.size}")
        print(f"Exact Top-{K} match: {exact_match}")
        print("Reduced Top-12 :", np.round(reduced_top, 8))
        print("Expected Top-12:", np.round(expected_top, 8))


if __name__ == "__main__":
    main()
