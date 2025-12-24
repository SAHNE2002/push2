import numpy as np

def create_MCTDHX_files_MB(X_total,nx,Wxs,PT,rho_x, coeff,focks, Vx,write_Vx,coeff_file="init-coef.dat",orb_file="init-orbs.dat"):
    """ Creates the coeff.dat and the orb.dat file that can be used for MCTDHX as the intial state (GUESS= 'Hand')
    TNT_data=.F. should be used in the in the input-file of MCTDHX
    
    X_total: Intervall of the whole potential
    nx: Dimension of position basis
    Wxs: Wannier functions (of the Primary lattice) in the positiopn basis  (shape Nw*nx)
    PT: Particle Type ("Fer" or "Bos")
    rho_x: Density of initial wave function
    coeff: Coefficients of the initial state in the Wannier-Fock-Basis (shape: Fermions: Nw choose N, Bosons: N+Nw-1 choose N)
    Vx: Potential in Position space
    write_Vx: Writes Vx into the init_orbs.file if True
    coeff_file: Where to save the coef_data
    orb_file: Where to save the orb_data
    """

    
    L_total=np.max(X_total)-np.min(X_total)# Will be equal to L+2*bpg
    

    # Number of orbitals = number of Wannier functions
    M = Wxs.shape[0]#=Nw

    #Write coeff.dat
    
    n_cols_coeff = 3 + M#Number of columns the coefficient file (not needed)

    
    
    with open(coeff_file, "w") as f:
        # Empty row
        f.write("\n")   
        # Header:
        header = "#"
        for col in range(2, n_cols_coeff + 1):
            header += f"{col:29d}"
              
        f.write(header + "\n")
        # Fock states; occupation basis of the Nw Wannierfunctions
        for i,vec in enumerate(focks):                
            overlap=coeff[i]
            parts = [
                f"{i+1:25d}",                    # Index
                f"{np.real(overlap):25.16f}",    # Re
                f"{np.imag(overlap):25.16f}",    # Im
                ]
            
            parts.extend(f"{int(n):25d}" for n in vec)
            f.write("".join(parts) + "\n")

    #print(f"[OK] {coeff_file}")

    
    
    
   

    n_cols_orb = 10 + 5 * M #In the manual it said it will be 11+4*M +2 columns but thats not what I see in the ouput file

    #Compute the density:
    

    
    dx = (L_total) / (nx - 1)
    weight = np.sqrt(dx)

    if not write_Vx:
        Vx=np.zeros(nx)#Sets potetential to zero if it should not be overwritten

    with open(orb_file, "w") as f:
        # Empty row
        f.write("\n")

        # Header
        header = "#"
        for col in range(2, n_cols_orb + 1):
            header += f"{col:29d}"
        f.write(header + "\n")

        for j in range(nx):
            x = X_total[j]

            vals = [
                f"{x:23.16f}",        # 1: x
                f"{0.0:23.16f}",      # 2: y
                f"{0.0:23.16f}",      # 3: z
                f"{weight:23.16f}",   # 4: weight
                f"{Vx[j]:23.16f}",      # 5: V(x) (hier 0)
                f"{np.real(rho_x[j]):23.16f}", # 6: rho_w Re
                f"{np.imag(rho_x[j]):23.16f}",      # 7: rho_w Im
                f"{np.real(rho_x[j]):23.16f}", # 8: rho_NO Re
                f"{np.imag(rho_x[j]):23.16f}",      # 9: rho_NO Im
            ]

            # working Orbitals
            for k in range(M):
                phi = Wxs[k, j]
                # real part and imaginary
                vals.append(f"{phi.real:23.16f}")
                vals.append(f"{phi.imag:23.16f}")
                
            # NaturalOrbitals for some reasons they are in reversed order
            for k in range(M):
                phi = Wxs[M-k-1, j]
                # real part and imaginary
                vals.append(f"{phi.real:23.16f}")
                vals.append(f"{phi.imag:23.16f}")
                
            # Make sure there is the right amount of columns
            #while len(vals) < n_cols_orb:
                #vals.append(f"{0.0:23.16f}")

            f.write("".join(vals) + "\n")

    #print(f"[OK] {orb_file}")