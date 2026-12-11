"""
Lab 2.2: Uneven Scatterv / Gatherv Displacement Corruption.

Run across -np 3, -np 5, and -np 7:
    mpirun --oversubscribe -np 3 python3 lab06_scatterv_repair.py
    mpirun --oversubscribe -np 5 python3 lab06_scatterv_repair.py
    mpirun --oversubscribe -np 7 python3 lab06_scatterv_repair.py

Three bugs in the original snippet:
1. Element loss / uneven remainder: L // size drops L % size elements; remainder
   elements must be distributed +1 to ranks 0 .. (L % size) - 1, and displs must
   be cumulative prefix sums of counts (not i * (L // size)).
2. Buffer sizing: local_buf was allocated as L // size instead of counts[rank],
   risking truncation or out-of-bounds mismatch on ranks receiving an extra element.
3. Array reassignment / type-layout assumptions: `local_buf = np.sin(local_buf) + rank`
   rebinds local_buf to a new array rather than updating in-place (`local_buf[:] = ...`),
   and out_arr on root must be pre-allocated with length L and dtype=np.float64.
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


def compute_counts_displs(length: int, size: int) -> tuple[list[int], list[int]]:
    base, rem = divmod(length, size)
    counts = [base + (1 if r < rem else 0) for r in range(size)]
    displs = [0] * size
    for r in range(1, size):
        displs[r] = displs[r - 1] + counts[r - 1]
    return counts, displs


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    user, host, seed = get_seed()

    L = 1000 + (seed % 313)
    counts, displs = compute_counts_displs(L, size)

    if rank == 0:
        rng = np.random.default_rng(seed)
        global_arr = np.ascontiguousarray(rng.standard_normal(L), dtype=np.float64)
        out_arr = np.empty(L, dtype=np.float64)
    else:
        global_arr = None
        out_arr = None

    local_buf = np.empty(counts[rank], dtype=np.float64)

    comm.Scatterv([global_arr, counts, displs, MPI.DOUBLE], local_buf, root=0)
    local_buf[:] = np.sin(local_buf) + rank
    comm.Gatherv(local_buf, [out_arr, counts, displs, MPI.DOUBLE], root=0)

    if rank == 0:
        ref = np.empty(L, dtype=np.float64)
        for r in range(size):
            s = displs[r]
            e = s + counts[r]
            ref[s:e] = np.sin(global_arr[s:e]) + r

        exact_match = bool(np.array_equal(out_arr, ref))
        assert exact_match, "Mismatch against serial NumPy reference!"
        print(
            f"User={user} | Hostname={host} | Seed S={seed} | PID={os.getpid()} | "
            f"np={size} | L={L} | counts={counts} | exact_equal={exact_match}"
        )


if __name__ == "__main__":
    main()
