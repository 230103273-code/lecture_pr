"""
Lab 1.2: Eager Limit Threshold & The Synchronous Deadlock Trap.

Run with:
    mpirun --oversubscribe -np 2 python3 lab02_eager_probe.py
"""
import getpass
import hashlib
import os
import socket
import subprocess
import sys
import time
import numpy as np
from mpi4py import MPI


def get_seed() -> tuple[str, str, int]:
    user = os.environ.get("LAB_USER", getpass.getuser())
    host = os.environ.get("LAB_HOST", socket.gethostname())
    seed = int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)
    return user, host, seed


def worker_deadlock_test(n_elems: int) -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    if comm.Get_size() != 2:
        return
    peer = 1 - rank
    buf = np.full(n_elems, rank + 1, dtype=np.int64)
    recv_buf = np.empty(n_elems, dtype=np.int64)

    comm.Send(buf, dest=peer, tag=10)
    comm.Recv(recv_buf, source=peer, tag=10)


def run_binary_search_deadlock(user: str, host: str, seed: int) -> tuple[int | None, int | None]:
    k_values = list(range(4, 21))
    low_idx = 0
    high_idx = len(k_values) - 1
    first_deadlock_k = None

    env = os.environ.copy()
    env["LAB_USER"] = user
    env["LAB_HOST"] = host

    def probe_k(k_val: int) -> bool:
        n_elems = 1 << k_val
        cmd = ["mpirun", "--oversubscribe", "-np", "2", sys.executable, __file__, "--probe-n", str(n_elems)]
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(cmd, env=env, timeout=2.0, capture_output=True, text=True)
            elapsed = time.perf_counter() - t0
            if proc.returncode != 0:
                print(f"  [k={k_val:2d}, N={n_elems:7d}, bytes={n_elems*8:8d}] non-zero exit ({proc.returncode})")
                return False
            print(f"  [k={k_val:2d}, N={n_elems:7d}, bytes={n_elems*8:8d}] OK in {elapsed*1000:.1f} ms")
            return True
        except subprocess.TimeoutExpired:
            print(f"  [k={k_val:2d}, N={n_elems:7d}, bytes={n_elems*8:8d}] TIMEOUT (>2.0s -> deadlock/rendezvous)")
            return False

    while low_idx <= high_idx:
        mid = (low_idx + high_idx) // 2
        k_mid = k_values[mid]
        ok = probe_k(k_mid)
        if ok:
            low_idx = mid + 1
        else:
            first_deadlock_k = k_mid
            high_idx = mid - 1

    if first_deadlock_k is not None:
        n_dead = 1 << first_deadlock_k
        return n_dead, n_dead * 8
    return None, None


def verify_sendrecv(seed: int, n_elems: int = 1 << 18) -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    if size != 2:
        return
    peer = 1 - rank
    rng = np.random.default_rng(seed + rank)
    send_buf = rng.integers(0, 10**9, size=n_elems, dtype=np.int64)
    recv_buf = np.empty(n_elems, dtype=np.int64)

    comm.Sendrecv(
        sendbuf=send_buf,
        dest=peer,
        sendtag=20,
        recvbuf=recv_buf,
        source=peer,
        recvtag=20,
    )

    expected_rng = np.random.default_rng(seed + peer)
    expected_buf = expected_rng.integers(0, 10**9, size=n_elems, dtype=np.int64)
    received_hash = hashlib.sha256(recv_buf.tobytes()).hexdigest()
    expected_hash = hashlib.sha256(expected_buf.tobytes()).hexdigest()
    matched = (received_hash == expected_hash) and np.array_equal(recv_buf, expected_buf)

    print(
        f"[Rank {rank} | PID={os.getpid()}] Sendrecv N={n_elems} ({n_elems*8} B) "
        f"sha256={received_hash[:16]}... expected={expected_hash[:16]}... match={matched}"
    )


def main() -> None:
    if "--probe-n" in sys.argv:
        idx = sys.argv.index("--probe-n")
        n_elems = int(sys.argv[idx + 1])
        worker_deadlock_test(n_elems)
        return

    if "--sendrecv-only" in sys.argv:
        _, _, seed = get_seed()
        verify_sendrecv(seed)
        return

    user, host, seed = get_seed()
    print(f"User={user} | Hostname={host} | Seed S={seed} | Controller PID={os.getpid()}")
    print("Searching eager/rendezvous deadlock threshold for N = 2^k (k=4..20), int64:")
    n_dead, bytes_dead = run_binary_search_deadlock(user, host, seed)
    if n_dead is not None:
        print(f"First observed timeout/deadlock boundary: N={n_dead} elements ({bytes_dead} bytes)")
    else:
        print("No timeout observed up to k=20 (8 MiB).")

    print("\nVerifying deadlock-free exchange via MPI.Sendrecv:")
    env = os.environ.copy()
    env["LAB_USER"] = user
    env["LAB_HOST"] = host
    res = subprocess.run(
        ["mpirun", "--oversubscribe", "-np", "2", sys.executable, __file__, "--sendrecv-only"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    print(res.stdout.strip())


if __name__ == "__main__":
    main()
