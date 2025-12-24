import numpy as np
from itertools import combinations, product, permutations
import math

from modules.GetMBdensity import (
    compute_rho_1,
    compute_density_from_rho_and_orbitals
)

def per(A): #permanent (determinante without sign(\sigma)
    A = np.asarray(A)
    n = A.shape[0]
    if n == 0:
        return 1.0 + 0.0j
    perm = 0.0 + 0.0j
    for sigma in permutations(range(n)):
        term = 1.0 + 0.0j
        for i in range(n):
            term *= A[i, sigma[i]]
        perm += term
    return perm

def bos_submatrix(psi_tb,n,m): #Gives the submatrix of psi_tb if n and m are bosonic Fock_states

    Nw = n.size
    n = np.asarray(n)
    m = np.asarray(m)
    psi_tb = np.asarray(psi_tb)

    # checks
    if psi_tb.shape[0] != psi_tb.shape[1]:
        raise ValueError("psi_tb has to be quadratic")

    if n.size != Nw or m.size != Nw:
        raise ValueError("Length of init_state has to be equal to Nw")

    if n.sum() != m.sum():
        raise ValueError("Sum of the entries of init_state have to be equal to N")

    row_idx = np.concatenate(
            [np.full(n[i], i, dtype=int) for i in range(Nw)]
        )
    col_idx = np.concatenate(
            [np.full(m[i], i, dtype=int) for i in range(Nw)]
        )
    return psi_tb[row_idx][:, col_idx]

def overlap_bos(psi_tb,n,m): #Overlap between the Wannier-Fock-State and the Eigen-Fock-State
    n = np.asarray(n, int)
    m = np.asarray(m, int)
    psi_tb = np.asarray(psi_tb)

    sub_psi_tb=bos_submatrix(psi_tb,n,m)
    perm=per(sub_psi_tb)
    N_n=np.sqrt(np.prod([math.factorial(nj) for nj in n]))
    N_m=np.sqrt(np.prod([math.factorial(mj) for mj in m]))

    return perm/(N_n*N_m)

def submatrix_det(psi_tb, n, m):
    """
    psi_tb : (Nw, Nw) np.ndarray
    n :      init_state vector in eigenfockbasis
    m:       Fockstate in wannierbasi
             
    Returns: the overlap between the vec(m)-wannierfock state and the vec(n)-eigenfock state for the fermionic case
    """

    Nw = n.size
    n = np.asarray(n, dtype=bool)
    m = np.asarray(m, dtype=bool)
    psi_tb = np.asarray(psi_tb)

    # checks
    if psi_tb.shape[0] != psi_tb.shape[1]:
        raise ValueError("psi_tb has to be quadratic")

    Nw = psi_tb.shape[0]
    
    if n.size != Nw or m.size != Nw:
        raise ValueError("Length of init_state has to be equal to Nw")

    if n.sum() != m.sum():
        raise ValueError("Sum of the entries of init_state have to be equal to N")

    # submatrix
    sub = psi_tb[n][:, m]

    # Determinante
    return np.linalg.det(sub)


def fock_states(N, M, PT):
    """
    Generate all Fock states for N particles in M orbitals.
    PT = "BOS" or "FER"
    Returns a list of lists with the Fock states
    """

    if PT not in ["BOS", "FER"]:
        raise ValueError("PT must be 'BOS' or 'FER'")

    states = []

    # ==== Fermionic case ==========================================
    if PT == "FER":
        if N > M:
            return []  # impossible
        for occ in combinations(range(M), N):
            state = [0]*M
            for i in occ:
                state[i] = 1
            states.append(np.flip(state))
        return np.flipud(states)#To make states in the right order

    # ==== Bosonic case =============================================
    if PT == "BOS":
        # We generate all integer partitions of N into M slots
        def boson_states_recursive(Nleft, Mleft, current):
            if Mleft == 1:
                states.append(current + [Nleft])
            else:
                for n in range(Nleft + 1):
                    boson_states_recursive(Nleft - n, Mleft - 1, current + [n])

        boson_states_recursive(N, M, [])
        return np.flipud(states) #To make states in the right order

def find_coeff(psi_tb,focks,init_state,Wxs_total,PT):
    """
    psi_tb: tight-binding eigenstates in Wannier-basis
    focks: fock states of the particle type
    init_state: inital state in tb-Fock-Basis
    Wxs_total: Wannierfunctions in postion space (with bpg)
    PT: Particle type ("FER" or "BOS")

    return: coeff: coefficients of the init_state in Wannier-Fock-Basis, rho_x: density in position space
    """

    #Coefficients of the chosen state in the Wannier-Fock-basi
    coeff = []#Coefficients of the initial state in the Wannier-Fock-basis
    npar=np.sum(init_state)

    if PT == 'FER':
        for vec in focks:
            overlap=submatrix_det(psi_tb,vec,init_state)  #Overlap between the wannierfockstate and the initial state fermions
            coeff.append(overlap)
        coeff=np.array(coeff)
        
    if PT == 'BOS':
        for vec in focks:
            overlap=overlap_bos(psi_tb,vec,init_state)   #Overlap between the wannierfockstate and the initial state bosons
            coeff.append(overlap)
        coeff=np.array(coeff)
            
    coeff=coeff/np.sqrt(npar)

    #Density
    rho_ij = compute_rho_1(focks, coeff, statistics=PT) #Density-matrix
    rho_x = compute_density_from_rho_and_orbitals(Wxs_total, rho_ij) #Density in real space
    rho_x = np.real(rho_x)

    return coeff, rho_x
















    
