import os
import time
import logging
import numpy as np
import plotly.graph_objects as go

from modules.GetMBdensity import (
    compute_rho_1,
    compute_density_from_rho_and_orbitals
)

from modules.HamiltonianBuilder3 import (
    build_hamiltonian_generic,
    construct_Wannier_function,
    construct_tight_binding_states_fast,
    IPR,
    weightedIPR
)

from modules.phasonspectrum import (
    compute_phason_spectrum
)

# ============================================================
# Global variables
# ============================================================

Nw = 13              # number of wells in lattice
L = 5.0              # box length, potential lives on [0, L]
L_initial = 0        # NEVER CHANGE THIS!!!
bpg = 0.2            # boundary padding gap
nx = 256             # position grid for full box including padding
g = 2.0 / (1 + np.sqrt(5))

phi_range_size = 1000   # phason sweep resolution
n_pow = 3               # unused in this script
Mmax = 800              # sine basis size
ignore_onsites = False  # ignore onsite energies?
IPR_weight = int(2)

# Full runs (your intended values)
# S_range = np.linspace(1, 20, 200)
# rho_range = np.linspace(0.0001, 10, 300)
# dphi_range = np.linspace(0.001, np.pi/2, 300)

# Small test runs (your current values)
S_range = np.linspace(1, 20, 2)
rho_range = np.linspace(0.0001, 10, 3)
dphi_range = np.linspace(0.001, np.pi/2, 3)

take_upper_winding_state_range = [False, True]  # If False: lower winding state

# ============================================================
# SLURM array handling (safe defaults)
# ============================================================
task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))

# Many clusters do not export SLURM_ARRAY_TASK_COUNT reliably.
# So we support either SLURM_ARRAY_TASK_COUNT or an env var N_TASKS.
n_tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", os.environ.get("N_TASKS", "1")))

# ============================================================
# Logging (to file, not spammy stdout)
# ============================================================
logging.basicConfig(
    filename=f"run_{task_id}.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
t0 = time.time()

# ============================================================
# Derived constants / grids
# ============================================================
Er = (Nw**2) * np.pi**2 / (2 * L**2)  # recoil energy

X_total = np.linspace(L_initial - bpg, L_initial + L + bpg, nx)
mask = (X_total >= L_initial) & (X_total <= L_initial + L)
X_pot = X_total[mask]
nx_pot = np.size(X_pot)

def cosine_squared_potential(x, V0):
    # primary lattice
    return V0 / 2 * np.cos(2 * Nw * np.pi * x / L)

def secondary_potential(x, V1, phi):
    # secondary (detuning) lattice
    return V1 / 2 * np.cos(2 * (g) * Nw * np.pi * x / L + phi)

def total_potential(x, V0, V1, phi):
    return cosine_squared_potential(x, V0) + secondary_potential(x, V1, phi)

# ============================================================
# Sizes and linear indexing for chunking
# ============================================================
nS = len(S_range)
nrho = len(rho_range)
ntake = len(take_upper_winding_state_range)
ndphi = len(dphi_range)

N_total = nS * nrho * ntake * ndphi

# Each task gets a contiguous slice of the linear index space
chunk = (N_total + n_tasks - 1) // n_tasks
start = task_id * chunk
end = min(N_total, (task_id + 1) * chunk)

logging.info(f"[task {task_id}/{n_tasks}] points total={N_total}, slice=[{start},{end})")

# ============================================================
# Memmap outputs (PER TASK, to avoid collisions)
# We write 1D arrays for this task slice + an index map file.
# ============================================================
n_local = max(0, end - start)

iprs_init_mm   = np.memmap(f"iprs_init_{task_id}.dat",   dtype=np.float32, mode="w+", shape=(n_local,))
iprs_fina_mm   = np.memmap(f"iprs_fina_{task_id}.dat",   dtype=np.float32, mode="w+", shape=(n_local,))
iprs_w_init_mm = np.memmap(f"iprs_w_init_{task_id}.dat", dtype=np.float32, mode="w+", shape=(n_local,))
iprs_w_fina_mm = np.memmap(f"iprs_w_fina_{task_id}.dat", dtype=np.float32, mode="w+", shape=(n_local,))

min_gap_mm     = np.memmap(f"min_gap_{task_id}.dat", dtype=np.float32, mode="w+", shape=(n_local,))

# Store the 4D indices for each local entry, so you can merge later.
indices_mm     = np.memmap(f"indices_{task_id}.dat", dtype=np.int32, mode="w+", shape=(n_local, 4))

# Initialize to NaN / -1 so unfinished work is detectable
iprs_init_mm[:]   = np.nan
iprs_fina_mm[:]   = np.nan
iprs_w_init_mm[:] = np.nan
iprs_w_fina_mm[:] = np.nan
min_gap_mm[:]     = np.nan
indices_mm[:]     = -1

# ============================================================
# KEEP your old list-based collectors, but we won’t use them.
# (Per request: do not delete append code yet — comment out later)
# ============================================================
min_gaps = []
iprs_init = []
iprs_fina = []
iprs_w_init = []
iprs_w_fina = []

# ============================================================
# Cached expensive work per (iS, irho)
# ============================================================
cache_key = None
cached = {}

# ============================================================
# Main sweep over assigned slice
# ============================================================
log_every = 10000
local = 0

for lin in range(start, end):
    iS, irho, itake, idphi = np.unravel_index(lin, (nS, nrho, ntake, ndphi))

    # Recompute heavy parts only when (iS, irho) changes
    key = (iS, irho)
    if key != cache_key:
        S_over_Er = S_range[iS]
        rho = rho_range[irho]

        V0 = S_over_Er * Er
        V1 = V0 * rho

        # Primary lattice Hamiltonian + Wannier
        H = build_hamiltonian_generic(L, Nw, Mmax, Er, cosine_squared_potential, V0=V0)
        Wxs, W_coeffs = construct_Wannier_function(H, Nw, Mmax, L, nx_pot=nx_pot)

        # Phason spectrum to get phi_opt and winding indices
        E_bands_phi_sorted, phi_opt, min_gap, winding_state_lower_idx, _ = compute_phason_spectrum(
            H, L, Nw, nx_pot, W_coeffs, Wxs, phi_range_size,
            ignore_onsites, "skip", secondary_potential, V1
        )

        Emax = np.max(E_bands_phi_sorted)
        Emin = np.min(E_bands_phi_sorted)
        E_range = Emax - Emin
        min_gap_norm = np.float32(min_gap / E_range) if E_range != 0 else np.float32(np.nan)

        cached = dict(
            H=H,
            Wxs=Wxs,
            W_coeffs=W_coeffs,
            V1=V1,
            phi_opt=phi_opt,
            winding_state_lower_idx=winding_state_lower_idx,
            min_gap_norm=min_gap_norm
        )
        cache_key = key

    take_upper_winding_state = take_upper_winding_state_range[itake]
    winding_index = cached["winding_state_lower_idx"] + int(take_upper_winding_state)
    delta_phi = dphi_range[idphi]

    # Initial
    E_tb_init, psi_tb_init = construct_tight_binding_states_fast(
        L, Nw, nx_pot,
        cached["H"], cached["W_coeffs"], cached["Wxs"],
        ignore_onsites, secondary_potential,
        V1=cached["V1"], phi=cached["phi_opt"] - delta_phi
    )

    # Final
    E_tb_fina, psi_tb_fina = construct_tight_binding_states_fast(
        L, Nw, nx_pot,
        cached["H"], cached["W_coeffs"], cached["Wxs"],
        ignore_onsites, secondary_potential,
        V1=cached["V1"], phi=cached["phi_opt"] + 2 * delta_phi
    )

    ipr_init = IPR(psi_tb_init[:, winding_index])
    ipr_fina = IPR(psi_tb_fina[:, winding_index])
    ipr_weighted_init = weightedIPR(psi_tb_init[:, winding_index], L_initial, L, IPR_weight)
    ipr_weighted_fina = weightedIPR(psi_tb_fina[:, winding_index], L_initial, L, IPR_weight)

    # Write task-local outputs
    iprs_init_mm[local]   = np.float32(ipr_init)
    iprs_fina_mm[local]   = np.float32(ipr_fina)
    iprs_w_init_mm[local] = np.float32(ipr_weighted_init)
    iprs_w_fina_mm[local] = np.float32(ipr_weighted_fina)
    min_gap_mm[local]     = cached["min_gap_norm"]
    indices_mm[local, :]  = (iS, irho, itake, idphi)

    # KEEP old append logic, but COMMENTED OUT (as requested)
    # iprs_init_consttake.append(ipr_init)
    # iprs_fina_consttake.append(ipr_fina)
    # iprs_w_init_consttake.append(ipr_weighted_init)
    # iprs_w_fina_consttake.append(ipr_weighted_fina)

    local += 1

    if local % log_every == 0:
        dt = time.time() - t0
        rate = local / dt if dt > 0 else float("nan")
        logging.info(f"local_processed={local}/{n_local} rate={rate:.2f} points/s")

# Flush outputs
iprs_init_mm.flush()
iprs_fina_mm.flush()
iprs_w_init_mm.flush()
iprs_w_fina_mm.flush()
min_gap_mm.flush()
indices_mm.flush()

logging.info(f"done. local={local}, elapsed={time.time()-t0:.1f}s")
print(f"[task {task_id}/{n_tasks}] wrote {local} points to memmaps.")
