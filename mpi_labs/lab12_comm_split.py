"""
Lab 4.2: Communicator Splitting & Hierarchical Aggregation.

Run with:
    mpirun --oversubscribe -np 8 python3 lab12_comm_split.py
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
    world_rank = comm.Get_rank()
    user, host, seed = get_seed()

    color = world_rank % 2
    sub_comm = comm.Split(color=color, key=world_rank)
    sub_rank = sub_comm.Get_rank()

    shm_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    shm_rank = shm_comm.Get_rank()

    rng = np.random.default_rng(seed + world_rank)
    vec = rng.standard_normal(500)
    local_sum = float(np.sum(vec))

    exscan_val = sub_comm.exscan(local_sum)
    if sub_rank == 0:
        exscan_val = 0.0

    group_total = float(sub_comm.allreduce(local_sum, op=MPI.SUM))

    peer_remote_leader = 1 if color == 0 else 0
    inter_comm = sub_comm.Create_intercomm(
        local_leader=0,
        peer_comm=comm,
        remote_leader=peer_remote_leader,
        tag=90,
    )

    remote_group_total = 0.0
    if sub_rank == 0:
        remote_group_total = float(
            inter_comm.sendrecv(sendobj=group_total, dest=0, sendtag=91, source=0, recvtag=91)
        )

    remote_group_total = float(sub_comm.bcast(remote_group_total, root=0))
    inter_checksum = round(group_total + remote_group_total + float(exscan_val), 6)

    row = (world_rank, os.getpid(), color, sub_rank, shm_rank, group_total, remote_group_total, inter_checksum)
    table = comm.gather(row, root=0)

    if world_rank == 0:
        print(f"User={user} | Hostname={host} | Seed S={seed}")
        print(
            f"{\'World\':>5} | {\'PID\':>8} | {\'Color\':>7} | {\'SubRank\':>7} | "
            f"{\'ShmRank\':>7} | {\'GroupSum\':>12} | {\'PeerSum\':>12} | {\'Checksum\':>12}"
        )
        print("-" * 92)
        for wr, pid, col, sr, shr, gsum, psum, chk in sorted(table):
            cname = "Even(0)" if col == 0 else "Odd(1)"
            print(f"{wr:>5} | {pid:>8} | {cname:>7} | {sr:>7} | {shr:>7} | {gsum:>12.4f} | {psum:>12.4f} | {chk:>12.4f}")

    inter_comm.Free()
    shm_comm.Free()
    sub_comm.Free()


if __name__ == "__main__":
    main()
