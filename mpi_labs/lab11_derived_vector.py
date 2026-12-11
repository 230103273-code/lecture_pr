"""
Lab 4.1: Strided Column Extraction via MPI Derived Vector Datatypes.

Run with:
    mpirun --oversubscribe -np 2 python3 lab11_derived_vector.py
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

    if size != 2:
        if rank == 0:
            print("Please run with -np 2.")
        return

    rows, cols = 1000, 1000
    col_idx = seed % cols

    col_type = MPI.DOUBLE.Create_vector(count=rows, blocklength=1, stride=cols)
    col_type.Commit()

    try:
        if rank == 0:
            rng = np.random.default_rng(seed)
            M = np.ascontiguousarray(rng.standard_normal((rows, cols)), dtype=np.float64)
            comm.Send([M, col_idx, 1, col_type], dest=1, tag=55)
            expected_col = M[:, col_idx].copy()
        else:
            recv_col = np.empty(rows, dtype=np.float64)
            comm.Recv([recv_col, MPI.DOUBLE], source=0, tag=55)
    finally:
        col_type.Free()

    if rank == 0:
        comm.Send(expected_col, dest=1, tag=56)
        print(f"User={user} | Hostname={host} | Seed S={seed} | PID={os.getpid()} | Transmitted col={col_idx}")
    else:
        ref_col = np.empty(rows, dtype=np.float64)
        comm.Recv(ref_col, source=0, tag=56)
        bit_exact = (recv_col.view(np.uint64) == ref_col.view(np.uint64)).all()
        assert bit_exact, "Bit-for-bit column mismatch!"
        print(f"Rank {rank} (PID={os.getpid()}) verified bit-for-bit exactness for column {col_idx}: {bit_exact}")


if __name__ == "__main__":
    main()
