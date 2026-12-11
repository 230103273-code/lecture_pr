"""
Lab 4.3: Parallel Binary File I/O with Collective File Views.

Run with:
    mpirun --oversubscribe -np 4 python3 lab13_mpi_io.py
"""
import getpass
import hashlib
import os
import socket
import numpy as np
from mpi4py import MPI


PER_RANK = 25_000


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

    filename = f"output_{seed}.bin"
    k = np.arange(PER_RANK, dtype=np.int64)
    local_arr = np.ascontiguousarray(seed + rank * 100_000 + k, dtype=np.int64)

    fh = MPI.File.Open(comm, filename, amode=MPI.MODE_CREATE | MPI.MODE_WRONLY)
    disp = rank * PER_RANK * 8
    fh.Set_view(disp=disp, etype=MPI.INT64_T, filetype=MPI.INT64_T)
    fh.Write_all(local_arr)
    fh.Close()

    comm.Barrier()

    if rank == 0:
        expected_total = PER_RANK * size
        read_back = np.fromfile(filename, dtype=np.int64)
        expected_all = np.concatenate([
            seed + r * 100_000 + np.arange(PER_RANK, dtype=np.int64)
            for r in range(size)
        ])
        is_exact = (read_back.size == expected_total) and bool(np.array_equal(read_back, expected_all))
        assert is_exact, "Binary readback verification failed!"
        os.remove(filename)
        print(
            f"User={user} | Hostname={host} | Seed S={seed} | PID={os.getpid()} | "
            f"Count={read_back.size} | Exact={is_exact} | Removed={filename}"
        )


if __name__ == "__main__":
    main()
