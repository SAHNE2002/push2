import numpy as np
import matplotlib.pyplot as plt
import yaml
import math

from modules.HamiltonianBuilder3 import (
    build_hamiltonian_generic,
    construct_Wannier_function,
    construct_tight_binding_states,
    IPR
)
from modules.MCTDHXconverter3 import(
    create_MCTDHX_files_MB
)
from modules.CreateMCTDHXinpfile import(
    modify_mctdhx_input
)

from modules.thestats import (
    overlap_bos,
    submatrix_det,
    fock_states
)

from modules.GetMBdensity import (
    compute_rho_1,
    compute_density_from_rho_and_orbitals
)

def make_MCTDHX_files_MB(inp_filename="inputMP.yaml",ana_filename="analysis.yaml",run_again=True,phi=0,init_state=[0]):#If run again true it will run again but increases the phase by pi.
    second_run= not run_again
    if second_run:
        print("second run started")
    #To Read the inputfile
    def load_yaml_as_variables(filename):
        """
        Reads a YAML file and returns an object whose attributes correspond to the YAML keys.
        Strings that look like math expressions are evaluated safely.
        """
        with open(filename, 'r') as f:
            data = yaml.safe_load(f)
    
        class Container:
            pass
    
        obj = Container()
    
        # allowed namespaces for safe eval
        safe_env = {"__builtins__": None, "sqrt": math.sqrt, "pi": math.pi}
    
        for key, value in data.items():
            # Try to evaluate string math expressions like "2.0/(1+sqrt(5))"
            if isinstance(value, str):
                try:
                    evaluated = eval(value, safe_env)
                    setattr(obj, key, evaluated)
                except Exception:
                    setattr(obj, key, value)
            else:
                setattr(obj, key, value)
    
        return obj

    #To Read the analysis file
    def load_analysis_flags(filename="analysis.yaml"):
        
        with open(filename, "r") as f:
            data = yaml.safe_load(f)
    
        return data
    

    #Read args in input file
    params = load_yaml_as_variables(inp_filename)
    Nw=params.Nw
    L=params.L
    S_over_Er=params.S_over_Er
    if not second_run:
        phi=params.phi
    delta_phi=params.delta_phi
    ipr_min=params.ipr_min
    rho=params.rho
    g=params.g
    omega=params.omega
    PT=params.PT
    if not second_run: #only in the first run the state gets set to the custom state
        init_state=params.init_state
    Mmax=params.Mmax
    nx=params.nx
    t_final=params.t_final
    ignore_onsite=params.ignore_onsite
    if not second_run:
        what_init_state=params.what_init_state# Only in the first run
    else:
        what_init_state="second_run"# In the second run it takes the init_state from the the first run
    overwrite_pot_params=params.overwrite_pot_params
    npar=params.npar
    correct_zeros= params.correct_zeros
    delta=params.delta
    epsilon=params.epsilon
    bpg=params.boundary_potential_gap
    xlambda_0=params.xlambda_0

    L_initial=0.0#Never change this
    if omega=="phi1_to_phi2":
        omega=2*delta_phi/t_final
        print("phi1_to_phi2: setting omega to: " + str(omega))
        
    if second_run:
        t_final=0.01
    
        
    phi_bak=phi

    
    
    Er = (Nw**2) * np.pi**2 / (2 * L**2)    #recoil energy           
    V0 = S_over_Er * Er     
    V1=V0*rho
          
    def cosine_squared_potential(x,V0):
         return V0/2 * np.cos(2*Nw * np.pi * x / L) 
     
    def secondary_potential(x,V1,phi): #seondary potential
        return V1/2 * np.cos(2*(g)*Nw*np.pi*x/L + phi)

    def total_potential(x, V0, V1,phi):
        return cosine_squared_potential(x,V0)+secondary_potential(x,V1,phi)

        

    X_total=np.linspace(L_initial-bpg, L_initial+L+bpg, nx)
    
    mask = (X_total >= L_initial) & (X_total <= L_initial + L)#All the x that lie between the potential walls
    X_pot = X_total[mask]
    nx_pot =np.size(X_pot) # number of grid points lying between the potential walls
  
    
    
    # Build Hamiltonian
    H = build_hamiltonian_generic(L,Nw,Mmax,Er,cosine_squared_potential,V0=V0)
        
    # Wannier functions
    Wxs, W_coeffs=construct_Wannier_function(H,Nw,Mmax,L,nx_pot=nx_pot)

    Wxs_total = np.zeros((Nw, nx))#Outside the potential walls the Wannierfunctions will be zero

    for i in range(Nw):
        Wxs_total[i, mask] = Wxs[i]#Inside the potential walls the Wannierfunctions will be the Wannier functions

    #################################
    if (not second_run and phi=='opt'): # Determine the angle phi_opt only in the first run
        
        print('phi=opt, starting to analysis the phason spectrum to find the winding state and the angle were the winding states are closest')
        
        phi_range=np.linspace(0,2*np.pi,100)
        E_bands_phi=[]#The energy-bands will be stored here.
        iprs=[]
        for phi_idx in phi_range:
            E_tb, psi_tb=construct_tight_binding_states(L,Nw,nx_pot,H,W_coeffs,Wxs,ignore_onsite,secondary_potential,V1=V1,phi=phi_idx)
            E_bands_phi.append(E_tb)
            iprs.append(IPR(psi_tb))

        E_bands_phi=np.array(E_bands_phi)#Size 100*Nw
        iprs=np.array(iprs) #size 100*Nw
        print(np.shape(iprs))
        

        sort_axis = 1

        sorter_phi = np.argsort(np.real(E_bands_phi),axis=sort_axis)

        E_bands_phi_sorted = np.take_along_axis(np.real(E_bands_phi),sorter_phi, axis=sort_axis)#Sorts the energy bands

        max_gap=-1
        #max_gap_phi_idx=0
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

        print('winding states are in the ' + str(int(winding_state_lower_idx+1)) + ' and ' + str(int(winding_state_upper_idx+1))+' tb state')

        # find the angle phi such that the two winding state are closest to each other.
        min_gap_phi_idx=0
        min_gap=max_gap
        
        for phi_sweep_idx in range(len(phi_range)):
            E_diff =np.abs(E_bands_phi_sorted[phi_sweep_idx,winding_state_upper_idx]- E_bands_phi_sorted[phi_sweep_idx,winding_state_lower_idx])
            if E_diff<min_gap:
                min_gap=E_diff
                min_gap_phi_idx=phi_sweep_idx
        
             
        phi=phi_range[min_gap_phi_idx]#Setting
        print('Winding states are closest for phi='+str(phi))   

        #Plot the results
        plt.figure(figsize=(10, 6))

        for n in range(Nw):
            if n==winding_state_lower_idx:
                color='black'
            elif n==winding_state_upper_idx:
                color='red'
            else:
                color='blue'
            plt.plot(phi_range, E_bands_phi_sorted[:, n], lw=1,color=color)
                
        
        plt.axvline(phi, linestyle="--", linewidth=1, label=r"$\phi_{opt}$",color='black')
        plt.axvline(phi+delta_phi, linestyle="--", linewidth=1, label=r"$\phi_{2}$",color='orange')
        plt.axvline(phi-delta_phi, linestyle="--", linewidth=1, label=r"$\phi_{1}$",color='green')
        plt.savefig("outputs/phasonspectrum")
        plt.close()
        print("phason_spectrum has been saved to outputs/phason_sectrum")
        print("Done with analysing phason spectrum")
        if delta_phi=="opt":
            delta_phi=0.3#Doesn'T work yet.
        phi=phi-delta_phi#Starting at the lower phi

    #################################

    
    #Tight binding energies and eigenfunctions
    E_tb, psi_tb=construct_tight_binding_states(L,Nw,nx_pot,H,W_coeffs,Wxs,ignore_onsite,secondary_potential,V1=V1,phi=phi)

    if what_init_state=="largest_ipr":
        ipr = IPR(psi_tb)
        init_state = np.zeros(Nw)
        J_sorted=np.argsort(ipr)
        for j in range(npar):
            init_state[J_sorted[Nw-j-1]]=1 #One particle in state with highest ipr, one in seconde highest...

    elif what_init_state=="largest_ipr_all_in_one":
        ipr = IPR(psi_tb)
        init_state = np.zeros(Nw)
        J_sorted=np.argsort(ipr)
        j_max = np.argmax(ipr)   #Finds eigenstate with largest ipr
        init_state[j_max]=npar   #Puts all Particles in this state
            
    elif what_init_state=="custom":
        init_state=np.array(init_state)
                
    elif what_init_state=="largest_gap_upper":
        init_state = np.zeros(Nw)
        init_state[winding_state_upper_idx]=npar

    elif what_init_state=="largest_gap_lower":
        init_state = np.zeros(Nw)
        init_state[winding_state_lower_idx]=npar

    else:
        init_state=np.array(init_state) 
        
     
    print("Inital state: "+ str(init_state))
    
    N=np.sum(init_state)#Particle number
    N=int(N)
    if run_again:
        print("Particle number: "+str(N))

    #Find coefficients in Wannier-fock-basis

    focks=np.array(fock_states(N,Nw,PT))#All the fock states for N paricles in M orbitals for bosons of Fermions


    coeff = []#Coefficients of the initial state in the Wannier-Fock-basis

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

    # Correct the zero terms in the coefficient file
    
    if correct_zeros:
        replaced_coeff=0 #Counts th replaced coefficients
        for i,cof in enumerate(coeff):
            if np.abs(cof)<delta:
                coeff[i]=epsilon
                replaced_coeff=replaced_coeff+1
        print(str(replaced_coeff)+' coefficients have beeen replaced by '+str(epsilon))
    
    coeff=coeff/np.sum(np.abs(coeff)**2)#Normalise
                
    #Compute the densities

    #if N==1:#Computes the density if the particle number is equal to 1 
        #psi_x=np.dot(coeff,Wxs)
        #rho_x=np.abs(psi_x)**2

    #else:
    rho_ij = compute_rho_1(focks, coeff, statistics=PT) #Compute the density if particle number is larger than 1
    rho_x = compute_density_from_rho_and_orbitals(Wxs_total, rho_ij)
    rho_x = np.real(rho_x)

    #Compute the potential
    Vx_pot=total_potential(X_pot,V0,V1,phi) #Potential evaluated at the position vectors

    Vx_total = np.full(nx, 50000.0)#Outside the potential boundaries, the potential is set to 50000 as in the MCTDH-X function
    
    Vx_total[mask] = Vx_pot#Inside the potential it has tis shape 
    
    Vx_total=np.real(Vx_total)
    
    
    #Get data in analysis file
    flags = load_analysis_flags(ana_filename)
    
    plot_wannierf=flags.get('plot_wannierfunctions')
    plot_tb_density=flags.get('plot_tb_density')
    plot_energy_spectrum=flags.get('plot_energy_spectrum')
    create_output_file=flags.get('create_output_file')
    create_MCTDHX_inpfile=flags.get('create_MCTDHX_inpfile')
    blankfile_name=flags.get('blankfile_name')
    inpfile_name=flags.get('inpfile_name')
    plot_init_density=flags.get('plot_init_density')
    plot_tb_density_discrete=flags.get('plot_tb_density_discrete')
    print_ipr=flags.get('print_ipr')
    plot_potential=flags.get('plot_potential')
    plot_init_density_discrete=flags.get('plot_init_density_discrete')

    if second_run:
        plot_wannierf=False
        plot_tb_density=False
        plot_tb_density_discrete=False
        print_ipr=False
        plot_init_density_discrete=False
    
    
    #Create output file
    if create_output_file:
        if second_run:
            create_MCTDHX_files_MB(X_total,nx,Wxs_total,PT,rho_x,coeff,focks,Vx_total,overwrite_pot_params,coeff_file="fina_outputs/fina-coef.dat",orb_file="fina_outputs/fina-orbs.dat")
        else:
            create_MCTDHX_files_MB(X_total,nx,Wxs_total,PT,rho_x,coeff,focks,Vx_total,overwrite_pot_params,coeff_file="outputs/init-coef.dat",orb_file="outputs/init-orbs.dat")
        

    if create_MCTDHX_inpfile:
        if second_run:
            modify_mctdhx_input(Nw, N, nx,L_initial,L,bpg,t_final,V0,V1,g,phi,omega,PT,overwrite_pot_params,xlambda_0,template_path="blankMCTDHXfina.inp", name="fina_outputs/MCTDHX.inp")
            print("MCTDHX-input file has been save to: fina_outputs/MCTDHX.inp")
        else:
            modify_mctdhx_input(Nw, N, nx,L_initial,L,bpg,t_final,V0,V1,g,phi,omega,PT,overwrite_pot_params,xlambda_0,template_path=blankfile_name, name="outputs/"+inpfile_name)
            print("MCTDHX-input file has been save to: outputs/"+inpfile_name)

    if plot_energy_spectrum:
        plt.figure(figsize=(10, 6))
        plt.plot(E_tb/Er, 's', label='Energy spectrum', ms=6, alpha=0.7)
        plt.xlabel('State index')
        plt.ylabel('Energy (E/E_r)')
        plt.title('Energy spectrum comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        if second_run:
            plt.savefig("fina_outputs/energy_spectrum")
            print("Energy spectrum has been saved to fina_outputs/energy_spectrum")
        else:
            plt.savefig("outputs/energy_spectrum")
            print("Energy spectrum has been saved to outputs/energy_spectrum")
        plt.close()
        

    if plot_wannierf:
        plt.figure(figsize=(10, 6))
        colors = plt.cm.viridis(np.linspace(0, 1, Nw))
    
        for j in range(Nw):
            plt.plot(X_total, np.real(Wxs_total[j]), color=colors[j], lw=1.8, label=f'Wannier {j+1}')
    
        plt.xlabel('x')
        plt.title('Real part of Wannierfunctions')
        #plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('outputs/Wannierfunctions')
        plt.close()
        print('Wannierfunctions have been saved to outputs/Wannierfunctions')

    if plot_tb_density:
        for j in range(Nw):
            plt.figure(figsize=(10,6))
            plt.plot(X_total,np.abs(np.dot(psi_tb[:,j],Wxs_total))**2)
            plt.xlabel('x')
            plt.title(f'Density of tight-binding eigenfunction {j+1}')
            plt.savefig(f'outputs/Density_{j+1}')
            plt.close()

        print('Densities have been saved to outputs')

    if plot_tb_density_discrete:
        for j in range(Nw):
            plt.figure(figsize=(8,6))
            plt.grid()
            plt.scatter(np.array(range(Nw)),np.abs(psi_tb[:,j])**2,marker="*",s=40,)
            plt.xlabel('j')
            plt.ylabel(r'$|\Psi_j|²$')
            plt.title(f'Discrete density of tight-binding eigenfunction {j+1}')
            plt.savefig(f'outputs/Density_{j+1}_discrete')
            plt.close()
            
        print('Discrete densities have been saved to outputs')

    if plot_init_density:
        plt.figure(figsize=(8,6))
        # resulting wave function
        plt.figure(figsize=(10,6))
        plt.plot(X_total,rho_x)
        plt.xlabel('x')
        plt.title('Initial density distribution')
        if second_run:
            plt.savefig('fina_outputs/fina_density')
            print('Final density has been saved to fina_outputs/fina_density')
        else:
            plt.savefig('outputs/init_density')
            print('Initial density has been saved to outputs/init_density')
        plt.close()
        
        
    if print_ipr:
        ipr=IPR(psi_tb)#Print IPR 
        string=''
        for j in range(Nw):
            string+=str(j)+": "+str(ipr[j])+"   "
        print(string)

    if plot_potential:
        plt.figure(figsize=(8,6))
        Vx_pot=np.real(Vx_pot)
        low_bound=np.min(Vx_pot)
        high_bound=np.max(Vx_pot)
        plt.ylim(low_bound*1.1-0.25,high_bound*1.1+0.25)
        plt.plot(X_total,Vx_total)
        plt.grid()
        plt.xlabel('x')
        plt.ylabel('V(x)')
        plt.title('Potential')
        if second_run:
            plt.savefig('outputs/fina_potential')
            print('Potential has been saved to outputs/fina_potential')
            
        else:
            plt.savefig('outputs/init_potential')
            print('Potential has been saved to outputs/init_potential')
            
        plt.close()
       

    if plot_init_density_discrete:
        plt.figure(figsize=(10,6))
        plt.grid()
        plt.scatter(np.array(range(Nw)),np.abs(coeff)**2,marker="*",s=50,)
        plt.xlabel('j')
        plt.ylabel(r'$|\Psi_j|²$')
        plt.title('Discrete density')
        plt.savefig('outputs/discrete_Density')
        plt.close()

    if run_again:
        if phi_bak=='opt':
            make_MCTDHX_files_MB(run_again=False,phi=phi+2*delta_phi,init_state=init_state)
        else:
            make_MCTDHX_files_MB(run_again=False,phi=phi+pi,init_state=init_state)
        
        
        
        

   







        