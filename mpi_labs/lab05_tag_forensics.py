"""
Lab 2.1: Wildcard Tag Collision & Out-of-Order Envelope Matching.

Run with:
    mpirun --oversubscribe -np 5 python3 lab05_tag_forensics.py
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


def faulty_run_once(comm: MPI.Comm, seed: int) -> bool:
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        seen_phase_for_worker = {}
        out_of_order = False
        total_msgs = (size - 1) * 2
        for _step in range(total_msgs):
            status = MPI.Status()
            val = comm.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
            src = status.Get_source()
            tag = status.Get_tag()
            _ = val
            prev_tags = seen_phase_for_worker.setdefault(src, [])
            if tag == 2 and 1 not in prev_tags:
                out_of_order = True
            prev_tags.append(tag)
        return out_of_order
    else:
        for phase in (1, 2):
            payload = seed + rank * 100 + phase
            comm.send(payload, dest=0, tag=phase)
        return False


def fixed_phase_collector(comm: MPI.Comm, seed: int) -> dict[tuple[int, int], int]:
    rank = comm.Get_rank()
    size = comm.Get_size()
    results: dict[tuple[int, int], int] = {}

    if rank == 0:
        for phase in (1, 2):
            received_from = set()
            while len(received_from) < size - 1:
                status = MPI.Status()
                comm.probe(source=MPI.ANY_SOURCE, tag=phase, status=status)
                src = status.Get_source()
                if src in received_from:
                    continue
                val = comm.recv(source=src, tag=phase)
                results[(src, phase)] = val
                received_from.add(src)
            comm.Barrier()
        return results
    else:
        for phase in (1, 2):
            payload = seed + rank * 100 + phase
            comm.send(payload, dest=0, tag=phase)
            comm.Barrier()
        return results


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    user, host, seed = get_seed()

    if size != 5:
        if rank == 0:
            print("Please run with -np 5.")
        return

    trials = 20
    ooo_count = 0
    for _ in range(trials):
        flag = faulty_run_once(comm, seed)
        if rank == 0 and flag:
            ooo_count += 1

    reconstructed = fixed_phase_collector(comm, seed)

    if rank == 0:
        print(f"User={user} | Hostname={host} | Seed S={seed} | PID={os.getpid()}")
        print(f"Faulty wildcard loop out-of-order occurrences: {ooo_count}/{trials} ({ooo_count/trials*100:.1f}%)")
        expected = {(r, p): seed + r * 100 + p for r in range(1, size) for p in (1, 2)}
        print(f"Deterministic phase reconstruction exact match: {reconstructed == expected} ({len(reconstructed)} entries)")


if __name__ == "__main__":
    main()
