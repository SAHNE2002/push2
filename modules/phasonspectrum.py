import numpy as np
import matplotlib.pyplot as plt
import math

from modules.HamiltonianBuilder3 import (
    construct_tight_binding_states_fast
)

def compute_phason_spectrum(H,L,Nw,nx_pot,W_coeffs,Wxs,phi_range_size,ignore_onsites,path_to_save, secondary_potential, V1,deltaphi="skipping"):
    """
    H: Hamilton-matrix in sine-basis
    L: Length of the system
    Nw: Number of potential wells
    nx_pot: Grid size of the system
    W_coeffs: coefficients of the Wannierfunctions in the sin-basis
    Wxs: Wannierfunctions in position basis
    phi_range_size: number of points on the phi-axis
    ignore-onsites: ignores the onsite energy if true
    path-to-save: saves the phason spectrum here
    secondary_potential: 
    V1: amplitude of secondary potential

    returns: the Energybands (phi_range_size*Nw), the angle where the winding states are closest, index of the lower winding state
    """

    phi_range=np.linspace(0,2*np.pi,phi_range_size)
    E_bands_phi=[]#The energy-bands will be stored here.
    
    E_bands_phi = np.empty((phi_range_size, Nw), dtype=np.float64)
    for i, phi in enumerate(phi_range):
        E_tb, psi_tb=construct_tight_binding_states_fast(L,Nw,nx_pot,H,W_coeffs,Wxs,ignore_onsites,secondary_potential,V1=V1,phi=phi)
        E_bands_phi[i, :] = E_tb
        

    E_bands_phi=np.array(E_bands_phi)#Size phi_range_size*Nw

    sort_axis = 1
    sorter_phi = np.argsort(np.real(E_bands_phi),axis=sort_axis)
    E_bands_phi_sorted = np.take_along_axis(np.real(E_bands_phi),sorter_phi, axis=sort_axis)#Sorts the energy bands

    
    max_gap=-1
    max_gap_phi_idx=0
    #Itterates through all angles of phi and all bands and detectes the winding states
    for phi_sweep_idx in range(len(phi_range)):
        for mode_sweep_idx in range(0,Nw-1):
            E_diff =np.abs(E_bands_phi_sorted[phi_sweep_idx,mode_sweep_idx + 1]- E_bands_phi_sorted[phi_sweep_idx,mode_sweep_idx])
            if E_diff> max_gap:
                max_gap =E_diff
                winding_state_lower_idx = mode_sweep_idx
                winding_state_upper_idx = mode_sweep_idx + 1
                max_gap_phi_idx = phi_sweep_idx
            
    if max_gap< 0:
        sys.exit("ERROR! Could not properly identify gaps.")

    # find the angle phi such that the two winding state are closest to each other.
    min_gap_phi_idx=0
    min_gap=max_gap
        
    for phi_sweep_idx in range(len(phi_range)):
        E_diff =np.abs(E_bands_phi_sorted[phi_sweep_idx,winding_state_upper_idx]- E_bands_phi_sorted[phi_sweep_idx,winding_state_lower_idx])
        if E_diff<min_gap:
            min_gap=E_diff
            min_gap_phi_idx=phi_sweep_idx

    phi_opt=phi_range[min_gap_phi_idx] #Where winding states are closest
    #print(min_gap)
    #Plotting
    
    psi_tb_phi_sorted=[]

    return E_bands_phi_sorted, phi_opt, min_gap, winding_state_lower_idx, psi_tb_phi_sorted

















                

    

