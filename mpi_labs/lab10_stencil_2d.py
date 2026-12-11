"""
Lab 3.3: 2D Halo Exchange (Ghost-Cell Stencil) with Cartesian Topology.

Run with:
    mpirun --oversubscribe -np 6 python3 lab10_stencil_2d.py
    mpirun --oversubscribe -np 9 python3 lab10_stencil_2d.py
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


def exchange_halos(cart: MPI.Cartcomm, u: np.ndarray, nbr_n: int, nbr_s: int, nbr_w: int, nbr_e: int) -> None:
    send_n = np.ascontiguousarray(u[1, 1:-1])
    recv_s = np.empty(64, dtype=np.float64)
    cart.Sendrecv(send_n, dest=nbr_n, sendtag=1, recvbuf=recv_s, source=nbr_s, recvtag=1)
    u[-1, 1:-1] = recv_s

    send_s = np.ascontiguousarray(u[-2, 1:-1])
    recv_n = np.empty(64, dtype=np.float64)
    cart.Sendrecv(send_s, dest=nbr_s, sendtag=2, recvbuf=recv_n, source=nbr_n, recvtag=2)
    u[0, 1:-1] = recv_n

    send_w = np.ascontiguousarray(u[1:-1, 1])
    recv_e = np.empty(64, dtype=np.float64)
    cart.Sendrecv(send_w, dest=nbr_w, sendtag=3, recvbuf=recv_e, source=nbr_e, recvtag=3)
    u[1:-1, -1] = recv_e

    send_e = np.ascontiguousarray(u[1:-1, -2])
    recv_w = np.empty(64, dtype=np.float64)
    cart.Sendrecv(send_e, dest=nbr_e, sendtag=4, recvbuf=recv_w, source=nbr_w, recvtag=4)
    u[1:-1, 0] = recv_w


def step_laplace(u: np.ndarray) -> np.ndarray:
    u_next = u.copy()
    u_next[1:-1, 1:-1] = 0.2 * (
        u[1:-1, 1:-1]
        + u[:-2, 1:-1]
        + u[2:, 1:-1]
        + u[1:-1, :-2]
        + u[1:-1, 2:]
    )
    return u_next


def main() -> None:
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    user, host, seed = get_seed()

    dims = MPI.Compute_dims(size, [0, 0])
    cart = comm.Create_cart(dims, periods=[True, True], reorder=True)
    crank = cart.Get_rank()
    coords = cart.Get_coords(crank)

    nbr_n, nbr_s = cart.Shift(0, 1)
    nbr_w, nbr_e = cart.Shift(1, 1)

    init_val = float((seed % 50) + crank * 3.14)
    u = np.zeros((66, 66), dtype=np.float64)
    u[1:-1, 1:-1] = init_val

    checkpoints = {0, 125, 250}
    sums: dict[int, float] = {}

    def global_interior_sum(grid: np.ndarray) -> float:
        local_s = float(np.sum(grid[1:-1, 1:-1], dtype=np.float64))
        return float(cart.allreduce(local_s, op=MPI.SUM))

    if 0 in checkpoints:
        sums[0] = global_interior_sum(u)

    for step in range(1, 251):
        exchange_halos(cart, u, nbr_n, nbr_s, nbr_w, nbr_e)
        u = step_laplace(u)
        if step in checkpoints:
            sums[step] = global_interior_sum(u)

    if crank == 0:
        s0 = sums[0]
        drift_125 = abs(sums[125] - s0)
        drift_250 = abs(sums[250] - s0)
        assert drift_125 < 1e-9 and drift_250 < 1e-9, f"Conservation violated: {drift_125}, {drift_250}"
        print(f"User={user} | Hostname={host} | Seed S={seed} | PID={os.getpid()} | Dims={dims}")
        print(f"Rank 0 coords={coords} | neighbors (N,S,W,E)={(nbr_n, nbr_s, nbr_w, nbr_e)}")
        print(f"Sum step 0   : {sums[0]:.12f}")
        print(f"Sum step 125 : {sums[125]:.12f} (|drift|={drift_125:.3e})")
        print(f"Sum step 250 : {sums[250]:.12f} (|drift|={drift_250:.3e})")

    cart.Free()


if __name__ == "__main__":
    main()
