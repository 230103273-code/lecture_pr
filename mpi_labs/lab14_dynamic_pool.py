"""
Lab 4.4: Master-Worker Dynamic Task Pool with Poison-Pill Termination.

Run with:
    mpirun --oversubscribe -np 6 python3 lab14_dynamic_pool.py
"""
import getpass
import hashlib
import math
import os
import socket
import time
from mpi4py import MPI


TAG_WORK = 1
TAG_STOP = 2
NUM_TASKS = 64


def get_seed() -> tuple[str, str, int]:
    user = getpass.getuser()
    host = socket.gethostname()
    seed = int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)
    return user, host, seed


def make_tasks(seed: int, num_tasks: int = NUM_TASKS) -> list[tuple[int, int]]:
    base = (10**12) + (seed % (10**6))
    return [(t, base + t * 9973) for t in range(num_tasks)]


def trial_division_check(n: int) -> tuple[bool, int]:
    if n < 2:
        return False, 0
    if n % 2 == 0:
        return False, 2
    limit = math.isqrt(n)
    d = 3
    while d <= limit:
        if n % d == 0:
            return False, d
        d += 2
    return True, 0


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    user, host, seed = get_seed()

    if size != 6:
        if rank == 0:
            print("Please run with -np 6 (1 master + 5 workers).")
        return

    tasks = make_tasks(seed, NUM_TASKS)

    if rank == 0:
        t_start = MPI.Wtime()
        next_idx = 0
        completed = 0
        worker_tasks = {r: 0 for r in range(1, size)}
        worker_busy = {r: 0.0 for r in range(1, size)}
        results = {}

        for w in range(1, size):
            if next_idx < len(tasks):
                t_id, n_val = tasks[next_idx]
                comm.send((t_id, n_val), dest=w, tag=TAG_WORK)
                next_idx += 1
            else:
                comm.send(None, dest=w, tag=TAG_STOP)

        while completed < len(tasks):
            status = MPI.Status()
            comm.probe(source=MPI.ANY_SOURCE, tag=TAG_WORK, status=status)
            src = status.Get_source()
            t_id, is_prime, factor, elapsed = comm.recv(source=src, tag=TAG_WORK)

            completed += 1
            worker_tasks[src] += 1
            worker_busy[src] += elapsed
            results[t_id] = (is_prime, factor)

            if next_idx < len(tasks):
                nt_id, nn_val = tasks[next_idx]
                comm.send((nt_id, nn_val), dest=src, tag=TAG_WORK)
                next_idx += 1

        for w in range(1, size):
            comm.send(None, dest=w, tag=TAG_STOP)

        parallel_time = MPI.Wtime() - t_start

        s_start = time.perf_counter()
        serial_results = {}
        for t_id, n_val in tasks:
            serial_results[t_id] = trial_division_check(n_val)
        serial_time = time.perf_counter() - s_start

        assert results == serial_results, "Task results mismatch serial baseline!"
        speedup = serial_time / parallel_time if parallel_time > 0 else float("inf")

        print(f"User={user} | Hostname={host} | Seed S={seed} | Master PID={os.getpid()}")
        print(f"{\'Worker\':>6} | {\'Tasks\':>6} | {\'Busy Time (s)\':>14} | {\'Share of Busy\':>13}")
        print("-" * 48)
        total_busy = sum(worker_busy.values())
        for w in range(1, size):
            share = (worker_busy[w] / total_busy * 100.0) if total_busy > 0 else 0.0
            print(f"{w:>6} | {worker_tasks[w]:>6} | {worker_busy[w]:>14.4f} | {share:>12.1f}%")
        print(f"\nParallel wall time : {parallel_time:.4f} s")
        print(f"Serial baseline    : {serial_time:.4f} s")
        print(f"Speedup ratio      : {speedup:.2f}x")
    else:
        while True:
            status = MPI.Status()
            msg = comm.recv(source=0, tag=MPI.ANY_TAG, status=status)
            if status.Get_tag() == TAG_STOP or msg is None:
                break
            t_id, n_val = msg
            t0 = time.perf_counter()
            is_prime, factor = trial_division_check(n_val)
            dt = time.perf_counter() - t0
            comm.send((t_id, is_prime, factor, dt), dest=0, tag=TAG_WORK)


if __name__ == "__main__":
    main()
