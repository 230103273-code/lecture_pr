"""
Lab 3.2: Parallel Monte Carlo Integration with Sub-Stream Independence.

Run with:
    mpirun --oversubscribe -np 8 python3 lab09_mc_integral.py
"""
import getpass
import hashlib
import math
import os
import socket
import numpy as np
from mpi4py import MPI


SAMPLES_PER_RANK = 2_500_000


def get_seed() -> tuple[str, str, int]:
    user = getpass.getuser()
    host = socket.gethostname()
    seed = int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)
    return user, host, seed


def integrand_5d(x: np.ndarray) -> np.ndarray:
    sq_sum = np.sum(x * x, axis=1)
    phase = x[:, 0] * x[:, 1] + x[:, 2] - x[:, 3] * x[:, 4]
    return np.exp(-sq_sum) * np.cos(phase)


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    user, host, seed = get_seed()

    root_seq = np.random.SeedSequence(seed)
    child_seqs = root_seq.spawn(size)
    spawn_key = child_seqs[rank].spawn_key
    rng = np.random.default_rng(child_seqs[rank])

    x = rng.random((SAMPLES_PER_RANK, 5), dtype=np.float64)
    vals = integrand_5d(x)

    n = float(SAMPLES_PER_RANK)
    local_sum = float(np.sum(vals))
    local_sum_sq = float(np.sum(vals * vals))

    packed_in = np.array([local_sum, local_sum_sq], dtype=np.float64)
    packed_out = np.empty(2, dtype=np.float64)
    comm.Allreduce(packed_in, packed_out, op=MPI.SUM)

    total_n = n * size
    total_sum, total_sum_sq = float(packed_out[0]), float(packed_out[1])
    mean_est = total_sum / total_n
    sample_var = (total_sum_sq - (total_sum * total_sum) / total_n) / (total_n - 1.0)
    std_err = math.sqrt(max(sample_var, 0.0) / total_n)
    z_99 = 2.5758293035489004
    ci_low = mean_est - z_99 * std_err
    ci_high = mean_est + z_99 * std_err

    keys_all = comm.gather((rank, os.getpid(), spawn_key), root=0)

    if rank == 0:
        print(f"User={user} | Hostname={host} | Seed S={seed} | PID={os.getpid()} | Total Samples={int(total_n)}")
        for r, pid, sk in sorted(keys_all):
            print(f"  Rank {r} (PID={pid}): SeedSequence spawn_key={sk}")
        print(f"\n5D Integral Estimate : {mean_est:.8f}")
        print(f"Pooled Sample Var   : {sample_var:.8e}")
        print(f"99% Confidence Int. : [{ci_low:.8f}, {ci_high:.8f}] (half-width={z_99*std_err:.8e})")


if __name__ == "__main__":
    main()
