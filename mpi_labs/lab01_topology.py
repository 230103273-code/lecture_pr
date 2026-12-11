"""
Lab 1.1: Process Identity, Oversubscription & Pinning Telemetry.

Run normally:
    mpirun --oversubscribe -np 6 python3 lab01_topology.py
Run with binding:
    mpirun --oversubscribe -np 6 --bind-to core python3 lab01_topology.py

[Diagnostic Notes — Fill/Verify After Running on Your Laptop]
- Parent PID (PPID) structure: Under mpirun/mpiexec, rank processes are spawned
  by the MPI runtime daemon (e.g., orted / prted) or launcher hierarchy; compare
  PPIDs across ranks and check whether all ranks share one daemon PPID or have
  per-slot/per-node launcher processes.
- CPU affinity comparison: Without --bind-to core, the OS scheduler may allow
  all logical CPUs (or a broader mask), whereas --bind-to core restricts each
  rank's affinity set to specific core(s)/logical CPUs according to the mapping
  policy (--map-by).
"""
import getpass
import hashlib
import os
import socket
from mpi4py import MPI


def get_seed() -> tuple[str, str, int]:
    user = getpass.getuser()
    host = socket.gethostname()
    seed = int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)
    return user, host, seed


def get_affinity() -> list[int]:
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    try:
        import psutil
        return sorted(psutil.Process().cpu_affinity())
    except Exception:
        return [-1]


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    user, host, seed = get_seed()
    pid = os.getpid()
    ppid = os.getppid()
    proc_name = MPI.Get_processor_name()
    affinity = get_affinity()

    info = {
        "rank": rank,
        "pid": pid,
        "ppid": ppid,
        "host": proc_name,
        "affinity": affinity,
    }
    gathered = comm.gather(info, root=0)

    if rank == 0:
        print(f"User={user} | Hostname={host} | Seed S={seed} | World Size={size}")
        print(f"{\'Rank\':>4} | {\'PID\':>8} | {\'PPID\':>8} | {\'Processor\':<24} | {\'CPU Affinity\'}")
        print("-" * 80)
        for item in sorted(gathered, key=lambda x: x["rank"]):
            aff_str = ",".join(map(str, item["affinity"]))
            print(
                f"{item[\'rank\']:>4} | {item[\'pid\']:>8} | {item[\'ppid\']:>8} | "
                f"{item[\'host\']:<24} | [{aff_str}]"
            )


if __name__ == "__main__":
    main()
