import numpy as np

#This was entrierly written by AI. No idea, if it works.

def compute_rho_1(focks, coeff, statistics="boson"):
    """
    Compute the one-body density matrix rho_{qk} = <a_q^† a_k>
    for a state |Psi> = sum_alpha coeff[alpha] |focks[alpha]>.

    Parameters
    ----------
    focks : ndarray, shape (n_configs, M)
        Fock states (occupation number vectors n_k^(alpha)).
        For fermions, entries must be 0 or 1.
    coeff : ndarray, shape (n_configs,)
        Complex expansion coefficients C_alpha.
    statistics : {"boson", "fermion"}
        Particle statistics. For fermions, antisymmetry signs are included.

    Returns
    -------
    rho : ndarray, shape (M, M)
        One-body density matrix rho_{qk} = <a_q^† a_k>.
    """
    focks = np.asarray(focks, dtype=int)
    coeff = np.asarray(coeff, dtype=complex)

    n_configs, M = focks.shape
    if statistics not in ("BOS", "FER"):
        raise ValueError("statistics must be 'BOS' or 'FER'")

    # --- 1. Diagonal elements: rho_{kk} = sum_n |C_n|^2 n_k ---
    abs2 = np.abs(coeff)**2                     # (n_configs,)
    rho_diag = (abs2[:, None] * focks).sum(axis=0)  # (M,)

    rho = np.zeros((M, M), dtype=complex)
    np.fill_diagonal(rho, rho_diag)

    # --- 2. Build a lookup dict: Fock configuration -> index ---
    config_to_index = {
        tuple(focks[a]): a
        for a in range(n_configs)
    }

    # --- 3. Off-diagonal elements rho_{qk} for k != q ---
    # Using:
    #   Bosons:  rho_{qk} = sum_n C_n^* C_{n_k^q} sqrt(n_k (n_q + 1))
    #   Fermions: rho_{qk} = sum_n C_n^* C_{n_k^q} * sign(n, k->q)
    #   where n_k^q is the occupation vector with one particle moved k -> q.
    for a in range(n_configs):
        n = focks[a]
        Cn_star = np.conjugate(coeff[a])

        for k in range(M):
            nk = n[k]
            if nk == 0:
                # No particle in orbital k to annihilate -> contributes nothing
                continue

            if statistics == "FER" and nk not in (0, 1):
                raise ValueError("Fermionic occupations must be 0 or 1.")

            # Apply annihilation operator a_k on |n>
            n_after_annih = np.array(n, copy=True)
            n_after_annih[k] -= 1

            for q in range(M):
                if q == k:
                    continue

                if statistics == "BOS":
                    # Bosons: amplitude sqrt(n_k (n_q + 1)) on the original n
                    nq = n[q]
                    amp = np.sqrt(nk * (nq + 1))

                else:  # statistics == "fermion"
                    # Fermions:
                    # - Must have n_k = 1 (already ensured)
                    # - After annihilation, we can only create at q if n_after_annih[q] == 0
                    if n_after_annih[q] != 0:
                        # Pauli principle: target orbital already occupied
                        continue

                    # Magnitude is 1 (since n_k ∈ {0,1}, n_q ∈ {0,1})
                    # but we need the antisymmetry sign.
                    #
                    # c_k |n> = (-1)^{sum_{p<k} n_p} |... n_k-1 ...>
                    # c_q^† |n_after_annih> = (-1)^{sum_{p<q} n_after_annih[p]} |... n_q+1 ...>
                    # Overall sign = (-1)^{sum_{p<k} n_p + sum_{p<q} n_after_annih[p]}
                    parity1 = np.sum(n[:k]) & 1
                    parity2 = np.sum(n_after_annih[:q]) & 1
                    sign = -1.0 if (parity1 + parity2) % 2 else 1.0
                    amp = sign

                # Build the final occupation vector n_k^q
                n_after = np.array(n_after_annih, copy=True)
                n_after[q] += 1

                idx_target = config_to_index.get(tuple(n_after))
                if idx_target is None:
                    # This configuration does not appear in the basis expansion,
                    # effectively meaning its coefficient is zero.
                    continue

                C_target = coeff[idx_target]
                rho[q, k] += Cn_star * C_target * amp

    return rho


def compute_density_from_rho_and_orbitals(Wxs, rho):
    """
    Compute rho(x) from orbitals and the one-body density matrix.

    Parameters
    ----------
    Wxs : ndarray, shape (M, nx)
        Orbitals phi_i(x) on the spatial grid.
    rho : ndarray, shape (M, M)
        One-body density matrix rho_{qk} = <a_q^† a_k>.

    Returns
    -------
    density : ndarray, shape (nx,)
        Spatial one-body density rho(x).
    """
    # rho(x) = sum_{q,k} rho_{qk} phi_q(x) phi_k^*(x)
    # Wxs: (M, nx)
    density = np.einsum("qk,qx,kx->x", rho, Wxs, np.conjugate(Wxs))
    return density
