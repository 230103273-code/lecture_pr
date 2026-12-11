"""
Lab 2.3: Collective Divergence & Conditional Barrier Deadlock.

Run with:
    mpirun --oversubscribe -np 4 python3 lab07_collective_sync.py
"""
import getpass
import hashlib
import os
import socket
import subprocess
import sys
import numpy as np
from mpi4py import MPI


def get_seed() -> tuple[str, str, int]:
    user = os.environ.get("LAB_USER", getpass.getuser())
    host = os.environ.get("LAB_HOST", socket.gethostname())
    seed = int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)
    return user, host, seed


def find_first_early_exit_iter(seed: int, size: int = 4, max_iters: int = 500) -> tuple[int | None, int | None, float | None]:
    for it in range(1, max_iters + 1):
        for r in range(size):
            res = float(abs(np.sin(seed + r * it)))
            if res < 0.05:
                return it, r, res
    return None, None, None


def run_synchronized_solver(comm: MPI.Comm, seed: int, tol: float = 0.05, max_iters: int = 500) -> tuple[int, float, bool]:
    rank = comm.Get_rank()
    converged_iter = max_iters
    final_global_max = 0.0
    converged = False

    for it in range(1, max_iters + 1):
        local_res = float(abs(np.sin(seed + rank * it)))
        global_max = float(comm.allreduce(local_res, op=MPI.MAX))
        final_global_max = global_max
        stop_flag = comm.allreduce(1 if global_max < tol else 0, op=MPI.LAND)
        if stop_flag == 1:
            converged_iter = it
            converged = True
            break

    return converged_iter, final_global_max, converged


def main() -> None:
    if "--sync-only" in sys.argv:
        comm = MPI.COMM_WORLD
        _, _, seed = get_seed()
        it_done, g_max, ok = run_synchronized_solver(comm, seed)
        if comm.Get_rank() == 0:
            print(f"Synchronized solver finished: iter={it_done}, converged={ok}, global_max={g_max:.6f}")
        return

    user, host, seed = get_seed()
    comm = MPI.COMM_WORLD
    if comm.Get_rank() == 0:
        first_it, first_rank, first_res = find_first_early_exit_iter(seed, size=4)
        print(f"User={user} | Hostname={host} | Seed S={seed} | PID={os.getpid()}")
        if first_it is not None:
            print(
                f"Divergence point in faulty loop: iteration {first_it}, rank {first_rank} "
                f"breaks early (res={first_res:.6f} < 0.05) while peers enter allreduce -> HANG"
            )
        else:
            print("No rank has res < 0.05 within 500 iterations for this seed.")

        env = os.environ.copy()
        env["LAB_USER"] = user
        env["LAB_HOST"] = host
        proc = subprocess.run(
            ["mpirun", "--oversubscribe", "-np", "4", sys.executable, __file__, "--sync-only"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        print(proc.stdout.strip())


if __name__ == "__main__":
    main()
