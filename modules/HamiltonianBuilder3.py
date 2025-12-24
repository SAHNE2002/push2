import numpy as np

def build_hamiltonian_generic(L,Nw,Mmax,Er,potential_func, **pot_params):
    """
    Build Hamiltonian for arbitrary potential V(x) in particle-in-a-box basis.
    
    Parameters:
    -----------
    potential_func : callable
        Function V(x) that takes position array and returns potential values
    **pot_params : dict
        Additional parameters to pass to potential_func
    
    Returns:
    --------
    H : ndarray
        Hamiltonian matrix (Mmax x Mmax)
    """
    
    # Kinetic energy (diagonal)
    H = np.zeros((Mmax, Mmax))
    for m in range(1, Mmax+1):
        H[m-1, m-1] = ((m/Nw)**2) * Er
    
    # Potential energy matrix elements: <m|V|m'> = ∫ sin(mπx/L) V(x) sin(m'πx/L) dx
    # Use numerical integration for generic potentials
    x_int = np.linspace(0, L, 2000)  # integration grid
    V_vals = potential_func(x_int, **pot_params)
    
    # Pre-compute all sine functions
    sin_funcs = np.zeros((Mmax, len(x_int)))
    for m in range(1, Mmax+1):
        sin_funcs[m-1] = np.sqrt(2/L) * np.sin(m * np.pi * x_int / L)
    
    # Calculate matrix elements
    for m in range(1, Mmax+1):
        for mp in range(m, Mmax+1):  # only upper triangle, then symmetrize
            integrand = sin_funcs[m-1] * V_vals * sin_funcs[mp-1]
            V_element = np.trapz(integrand, x_int)
            H[m-1, mp-1] += V_element
            if m != mp:
                H[mp-1, m-1] += V_element  # symmetrize
    
    return H

# ===================== Implemation using Phys Rev Lett 128 230401 (2022) =====================
def build_hamiltonian_PRL128230401(L,Nw,Mmax,Er,V0):
    H = np.zeros((Mmax, Mmax))
    for m in range(1, Mmax+1):
        for mp in range(1, Mmax+1):
            if mp == m:
                H[m-1, mp-1] += ((m/Nw)**2) * Er+ V0/2.0 # Kinetic + Constant potential part
            # Remaining terms: <m|V|m'> = (V0/4) * [ δ_{m', m±2Nw} - δ_{m', 2Nw-m} ]
            if mp == m + 2*Nw:
                H[m-1, mp-1] += V0/4.0
            if mp == m - 2*Nw:
                H[m-1, mp-1] += V0/4.0
            if mp== 2*Nw - m:
                H[m-1, mp-1] += -V0/4.0


def construct_Wannier_function(H,Nw,Mmax,L,nx_pot):
    # Diagonalize
    E, U = np.linalg.eigh(H)  # columns of U are eigenvectors in |alpha_m>

    # Lowest band: Nw states
    idx_band = np.argsort(E)[:Nw]
    E_band = E[idx_band]
    S_band = U[:, idx_band]   # (M_max x Nw)

    # =====================
    # Position operator in sine basis:
    # <m|X|m'> = L/2 δ_{m,m'} + [(-1)^{m+m'} - 1] 4L m m' / (pi^2 (m^2 - m'^2)^2)
    # =====================
    X = np.zeros((Mmax, Mmax))
    for m in range(1, Mmax+1):
        X[m-1, m-1] = L/2.0
    for m in range(1, Mmax+1):
        for mp in range(1, Mmax+1):
            if m != mp:
                factor = ((-1)**(m+mp) - 1)
                X[m-1,mp-1] = factor * (4*L*m*mp)/(np.pi**2 * (m**2-mp**2)**2)


    # Projected position operator in band subspace
    X_band = S_band.T @ X @ S_band

    # Diagonalize: eigenvectors give Wannier functions in band basis
    x_w, U_w = np.linalg.eigh(X_band)
    W_coeffs = S_band @ U_w  # (M_max x Nw) Wannier coefficients in |alpha_m>

    #Sort by centers
    order = np.argsort(x_w)
    x_w = x_w[order]
    W_coeffs = W_coeffs[:, order]

    # Reconstruct in real space
    x = np.linspace(0, L, nx_pot)
    alpha = np.zeros((Mmax, nx_pot))
    for m in range(1, Mmax+1):
        alpha[m-1, :] = np.sqrt(2.0/L) * np.sin(m*np.pi*x/L)
    Wxs = W_coeffs.T @ alpha  # shape (Nw, nx_pot)

    # Normalize & set consistent phase
    phase_factors = np.ones(Nw)
    for j in range(Nw):
        norm = np.trapz(Wxs[j]**2, x)
        if norm > 0:
            Wxs[j] /= np.sqrt(norm)
        center_idx = np.argmin(np.abs(x - x_w[j]))
        if Wxs[j, center_idx] < 0:
            Wxs[j] *= -1
            phase_factors[j] = -1
            
    # Apply phase factors to coefficients
    for j in range(Nw):
        W_coeffs[:, j] *= phase_factors[j]

    return Wxs, W_coeffs



def construct_tight_binding_states_fast(L, Nw,nx_pot,  Hp, W_coeffs, Wxs, ignore_onsite, sec_potential, **sec_params):
    # H_w = W^T H W
    H_w = W_coeffs.T @ Hp @ W_coeffs

    # NN hopping from primary lattice
    J_nn = -np.diag(H_w, k=1).copy()  # shape (Nw-1,)

    X = np.linspace(0.0, L, nx_pot)
    V2x = sec_potential(X, **sec_params)  # shape (nx_pot,)

    # Vectorized integrals:
    # trapz over x axis (axis=1), using broadcasting of V2x
    # Onsite: ∫ W_j^2 V2
    if not ignore_onsite:
        delta_eps = np.trapz((Wxs * Wxs) * V2x[None, :], X, axis=1)  # (Nw,)
        eps_new = np.diag(H_w) + delta_eps
    else:
        eps_new = np.zeros(Nw, dtype=H_w.dtype)

    # Hopping correction: ∫ W_j W_{j+1} V2
    prod_nn = Wxs[:-1, :] * Wxs[1:, :]  # (Nw-1, nx_pot)
    delta_J = -np.trapz(prod_nn * V2x[None, :], X, axis=1)          # (Nw-1,)

    J_new = J_nn + delta_J

    # Build TB Hamiltonian without Python loops
    H_tb = np.diag(eps_new)
    H_tb += np.diag(-J_new, k=1)
    H_tb += np.diag(-J_new, k=-1)

    E_tb, psi_tb = np.linalg.eigh(H_tb)
    return E_tb, psi_tb

    
def IPR(psi_tb):
    return np.sum(np.abs(psi_tb)**4, axis=0)   # Computes ipr


def weightedIPR(psi_tb, L_initial, L, weight):
    psi_tb = np.asarray(psi_tb)
    weight = int(weight)

    def weight_func(x, L_initial, L, weight):
        return (2*(x - L_initial)/L - 1)**weight

    # Nw = number of sites = length of the first axis
    Nw = psi_tb.shape[0]

    X = (L / Nw) * (0.5 + np.arange(Nw))
    w = weight_func(X, L_initial, L, weight)          # shape (Nw,)

    # Broadcasting:
    # - if psi_tb is (Nw,) then w * |psi|^4 is (Nw,) and sum -> scalar
    # - if psi_tb is (Nw, Ns) then w[:,None] * |psi|^4 is (Nw, Ns) and sum -> (Ns,)
    return np.sum(w[:, None] * np.abs(psi_tb)**4, axis=0) if psi_tb.ndim > 1 \
           else np.sum(w * np.abs(psi_tb)**4, axis=0)


   
    
    

    










