#!/usr/bin/env python3
import os
import time
import logging
import numpy as np
import h5py

from modules.HamiltonianBuilder3 import (
    build_hamiltonian_generic,
    construct_Wannier_function,
    IPR,
    weightedIPR,
)

# -------------------------
# Potentials
# -------------------------
def cosine_squared_potential(x, V0):
    return V0 / 2 * np.cos(2 * Nw * np.pi * x / L)

def secondary_potential(x, V1, phi):
    return V1 / 2 * np.cos(2 * g * Nw * np.pi * x / L + phi)

def _trapz_weights_uniform(x):
    dx = x[1] - x[0]
    w = np.full_like(x, dx, dtype=np.float64)
    w[0] *= 0.5
    w[-1] *= 0.5
    return w

def precompute_tb_static(Hp, W_coeffs, Wxs, X_pot):
    H_w = W_coeffs.T @ Hp @ W_coeffs
    d0 = np.diag(H_w).copy()
    J_nn = -np.diag(H_w, k=1).copy()
    w = _trapz_weights_uniform(X_pot)
    Wx2 = Wxs * Wxs
    Wnn = Wxs[:-1, :] * Wxs[1:, :]
    return d0, J_nn, w, Wx2, Wnn

def solve_tb_point(d0, J_nn, w, Wx2, Wnn, X_pot, ignore_onsites, V1, phi):
    V2x = secondary_potential(X_pot, V1=V1, phi=phi)
    VW = V2x * w
    d = d0 + (Wx2 @ VW) if not ignore_onsites else np.zeros_like(d0)
    delta_J = -(Wnn @ VW)
    J_new = J_nn + delta_J
    H_tb = np.diag(d)
    H_tb += np.diag(-J_new, k=1)
    H_tb += np.diag(-J_new, k=-1)
    E_tb, psi_tb = np.linalg.eigh(H_tb)  # sorted
    return E_tb, psi_tb, V2x

def main():
    # ---------- SLURM array chunking over (S_idx, rho_idx) ----------
    task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    n_tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", os.environ.get("N_TASKS", "1")))

    nS = len(S_range)
    nrho = len(rho_range)
    nphi = len(phi_range)

    N_total = nS * nrho
    chunk = (N_total + n_tasks - 1) // n_tasks
    start = task_id * chunk
    end = min(N_total, (task_id + 1) * chunk)

    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        filename=f"logs/run2_{task_id}.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
    )
    t0 = time.time()
    logging.info(f"[task {task_id}/{n_tasks}] N_total(S*rho)={N_total}, slice=[{start},{end})")

    # ---------- grids ----------
    Er = (Nw ** 2) * np.pi ** 2 / (2 * L ** 2)

    X_total = np.linspace(L_initial - bpg, L_initial + L + bpg, nx)
    mask = (X_total >= L_initial) & (X_total <= L_initial + L)
    X_pot = X_total[mask]
    nx_pot = X_pot.size

    # ---------- output file (per task, no collisions) ----------
    out_path = f"{output_prefix}_part_{task_id:04d}.h5"
    with h5py.File(out_path, "w") as f:
        # store axes
        f.create_dataset("S_range", data=np.asarray(S_range, dtype=np.float64))
        f.create_dataset("rho_range", data=np.asarray(rho_range, dtype=np.float64))
        f.create_dataset("phi_range", data=np.asarray(phi_range, dtype=np.float64))
        f.create_dataset("X_total", data=X_total.astype(np.float64))
        f.create_dataset("X_pot", data=X_pot.astype(np.float64))
        f.create_dataset("mask", data=mask.astype(np.bool_))

        # store which (S_idx, rho_idx) this file contains
        f.create_dataset("slice_start", data=np.int64(start))
        f.create_dataset("slice_end", data=np.int64(end))

        # results only for this slice:
        n_local = max(0, end - start)
        # map local index -> (S_idx, rho_idx)
        idx_map = f.create_dataset("idx_map", shape=(n_local, 2), dtype=np.int32)

        # datasets (local)
        dE = f.create_dataset("E", shape=(n_local, nphi, Nw), dtype=np.float64,
                              chunks=(1, nphi, Nw), compression="gzip", compression_opts=4, shuffle=True)
        dpsi = f.create_dataset("psi", shape=(n_local, nphi, Nw, Nw), dtype=np.complex128,
                                chunks=(1, 1, Nw, Nw), compression="gzip", compression_opts=4, shuffle=True)
        dipr = f.create_dataset("ipr", shape=(n_local, nphi, Nw), dtype=np.float64,
                                chunks=(1, nphi, Nw), compression="gzip", compression_opts=4, shuffle=True)
        dipr_w = f.create_dataset("ipr_w", shape=(n_local, nphi, Nw), dtype=np.float64,
                                  chunks=(1, nphi, Nw), compression="gzip", compression_opts=4, shuffle=True)
        ddens = f.create_dataset("densityx", shape=(n_local, nphi, Nw, nx), dtype=np.float64,
                                 chunks=(1, 1, Nw, nx), compression="gzip", compression_opts=4, shuffle=True)
        dpot = f.create_dataset("potentialx", shape=(n_local, nphi, nx_pot), dtype=np.float64,
                                chunks=(1, 1, nx_pot), compression="gzip", compression_opts=4, shuffle=True)
        dsorted = f.create_dataset("is_sorted", shape=(n_local, nphi), dtype=np.bool_,
                                   chunks=(1, nphi), compression="gzip", compression_opts=4, shuffle=True)

        dmaxgap = f.create_dataset("max_gap", shape=(n_local,), dtype=np.float64)
        dmingap = f.create_dataset("min_gap", shape=(n_local,), dtype=np.float64)
        dmingaprel = f.create_dataset("min_gap_rel", shape=(n_local,), dtype=np.float64)
        dphiopt = f.create_dataset("phi_opt", shape=(n_local,), dtype=np.float64)
        dwind = f.create_dataset("winding_idx_lower", shape=(n_local,), dtype=np.int64)
        # once, when creating the file:
        dset_Wxs_inside = f.create_dataset(
            "Wxs_inside",
            shape=(nS, Nw, nx_pot),
            dtype=np.float64,
            chunks=(1, Nw, nx_pot),
            compression="gzip", compression_opts=4, shuffle=True
        )
        
        # and if W_coeffs is (M, Nw):
        dset_W_coeffs = f.create_dataset(
            "W_coeffs",
            shape=(nS, W_coeffs.shape[0], W_coeffs.shape[1]),
            dtype=np.float64,
            chunks=(1, W_coeffs.shape[0], W_coeffs.shape[1]),
            compression="gzip", compression_opts=4, shuffle=True
        )

        # ---------- main loop over local items ----------
        for local, lin in enumerate(range(start, end)):
            s_idx = lin // nrho
            r_idx = lin % nrho
            idx_map[local, :] = (s_idx, r_idx)

            V0 = float(S_range[s_idx]) * Er
            V1 = V0 * float(rho_range[r_idx])

            # Heavy parts depend on S only:
            
            H = build_hamiltonian_generic(L, Nw, Mmax, Er, cosine_squared_potential, V0=V0)
            Wxs, W_coeffs = construct_Wannier_function(H, Nw, Mmax, L, nx_pot=nx_pot)

            Wxs_total = np.zeros((Nw, nx), dtype=np.float64)
            Wxs_total[:, mask] = Wxs

            dset_Wxs_inside[s_idx, :, :] = Wxs
            dset_W_coeffs[s_idx, :, :] = W_coeffs


            d0, J_nn, w, Wx2, Wnn = precompute_tb_static(H, W_coeffs, Wxs, X_pot)

            E_phi = np.empty((nphi, Nw), dtype=np.float64)

            for p_idx, phi in enumerate(phi_range):
                E_tb, psi_tb, V2x = solve_tb_point(d0, J_nn, w, Wx2, Wnn, X_pot, ignore_onsites, V1, float(phi))

                dE[local, p_idx, :] = E_tb
                dpsi[local, p_idx, :, :] = psi_tb.astype(np.complex128, copy=False)

                dipr[local, p_idx, :] = np.asarray(IPR(psi_tb), dtype=np.float64)
                dipr_w[local, p_idx, :] = np.asarray(weightedIPR(psi_tb, L_initial, L, IPRS_weight), dtype=np.float64)

                proj = psi_tb @ Wxs_total
                ddens[local, p_idx, :, :] = (proj.real * proj.real + proj.imag * proj.imag)

                dpot[local, p_idx, :] = cosine_squared_potential(X_pot, V0=V0) + V2x
                dsorted[local, p_idx] = bool(np.all(E_tb[:-1] <= E_tb[1:]))

                E_phi[p_idx, :] = E_tb

            # summaries for this (S,rho)
            diffs = np.abs(np.diff(E_phi, axis=1))           # (nphi, Nw-1)
            max_loc = np.unravel_index(np.argmax(diffs), diffs.shape)
            max_gap = float(diffs[max_loc])
            winding_lower = int(max_loc[1])
            winding_upper = winding_lower + 1

            pair_diffs = np.abs(E_phi[:, winding_upper] - E_phi[:, winding_lower])
            min_gap_idx = int(np.argmin(pair_diffs))
            min_gap = float(pair_diffs[min_gap_idx])
            phi_opt = float(phi_range[min_gap_idx])

            E_range = float(np.max(E_phi) - np.min(E_phi))
            min_gap_rel = min_gap / E_range if E_range != 0 else np.nan

            dmaxgap[local] = max_gap
            dmingap[local] = min_gap
            dmingaprel[local] = min_gap_rel
            dphiopt[local] = phi_opt
            dwind[local] = winding_lower

            if local % 10 == 0:
                logging.info(f"local={local}/{n_local} s_idx={s_idx} r_idx={r_idx}")

        f.attrs["task_id"] = task_id
        f.attrs["n_tasks"] = n_tasks
        f.attrs["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    logging.info(f"done. wrote {out_path}. elapsed={time.time()-t0:.1f}s")
    print(f"[task {task_id}/{n_tasks}] wrote {out_path}")

if __name__ == "__main__":
    # ======== paste your parameters here ========
    Nw = 13
    L = 5.0
    L_initial = 0.0
    bpg = 0.4
    nx = 256
    g = 2.0 / (1 + np.sqrt(5))
    Mmax = 800
    ignore_onsites = False
    IPRS_weight = int(2)

    # Full runs
    # S_range = np.linspace(1, 20, 200)
    # rho_range = np.linspace(0.0001, 10, 300)
    # phi_range = np.linspace(0.0, 2*np.pi, 1000)  # example

    # Example small run
    S_range = np.linspace(1, 20, 150)
    rho_range = np.linspace(0.0001, 10, 500)
    phi_range = np.linspace(0.0, 2*np.pi, 1000)

    output_prefix = "run2_hpc"
    main()
