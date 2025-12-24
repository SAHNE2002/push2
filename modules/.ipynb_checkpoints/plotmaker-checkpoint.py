import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import tempfile
import os


def plot_all(X_total,rho_x,psi_tb,Wxs_total,Vx_total,Vx_pot,path_to_save,name=""):
    """
    Plots Intial_density, Wannierfunctions, All_tb_eigenstates,Potential,and saves under path_to_save

    X_total: Positon_space
    rho_x: Density in position space
    psi_tb: tight-binding states in Wannier-basis
    Wxs_total: Wannierfunctions in position space
    Vx_total: Potential in position space
    V_pot:  Potential between the potential boundaries
    name: Addtional information for the plot title and where to sace it.

    return: None
    """

    Nw=np.size(psi_tb[0])#Number of wells
    
    #plot Wannierfunctions
    save_name=path_to_save/("Wannierfunctions_"+name+".png")
    plt.figure(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, Nw))
    for j in range(Nw):
        plt.plot(X_total, np.real(Wxs_total[j]), color=colors[j], lw=1.8, label=f'Wannier {j+1}')
    plt.xlabel('x')
    plt.title('Real part of Wannierfunctions: '+name)
    #plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_name)
    plt.close()

    #plot density
    save_name=path_to_save/("density_"+name+".png")
    # resulting wave function
    plt.figure(figsize=(10,6))
    plt.plot(X_total,rho_x)
    plt.xlabel('x')
    plt.ylabel(r'\rho')
    plt.title('Density distribution: '+name)
    plt.savefig(save_name)
    plt.close()

    #plot all tb-eigenstates
    
    for j in range(Nw):
        save_name=save_name=path_to_save/(f"tb-density_{j+1}"+name+".png")
        plt.figure(figsize=(10,6))
        plt.plot(X_total,np.abs(np.dot(psi_tb[:,j],Wxs_total))**2)
        plt.xlabel('x')
        plt.title(f'Density of tight-binding eigenfunction {j+1} of: '+ name)
        plt.savefig(save_name)
        plt.close()

    #plot potential
    save_name=path_to_save/("potential: "+name)
    plt.figure(figsize=(8,6))
    low_bound=np.min(Vx_pot)
    high_bound=np.max(Vx_pot)
    plt.ylim(low_bound*1.1-0.25,high_bound*1.1+0.25)
    plt.plot(X_total,Vx_total)
    plt.grid()
    plt.xlabel('x')
    plt.ylabel('V(x)')
    plt.title('Potential'+name)
    plt.savefig(save_name)
    plt.close()




def make_phi_eigenstate_density_gif(phi_range, psi_tb_phi_sorted, idx, Wxs_total, X_total, phi_opt, out_gif_path="phi_density.gif",duration_s=5.0, dpi=120):
        
    """
    Create a GIF of |psi(x)|^2 for a chosen eigenstate index over all phi values.

    Parameters
    ----------
    phi_range : array-like
        List/array of phi values (length nphi).
    psi_tb_phi_sorted : np.ndarray
        Sorted eigenvectors for each phi, shape (nphi, dim, nstates) or (nphi, dim, dim).
        Assumes eigenstates are stored in columns (as in np.linalg.eigh).
    idx : int
        Eigenstate index to visualize (column index).
    Wxs_total : np.ndarray
        Wannier functions in real-space basis. Shape should be compatible with psi-vector.
        Common case: (dim, nX) so that psi_site @ Wxs_total -> (nX,).
    X_total : np.ndarray
        Real-space x-coordinates, shape (nX,).
    out_gif_path : str
        Output path for the GIF.
    duration_s : float
        Total duration of the GIF in seconds.
    dpi : int
        Resolution for saved frames.

    Returns
    -------
    out_gif_path : str
        Path to the written GIF.
    """
    
    phi_range = np.asarray(phi_range)
    X_total = np.asarray(X_total)

    nphi = len(phi_range)
    if nphi == 0:
        raise ValueError("phi_range is empty")

    # Compute frames per second from desired total duration
    fps = max(1.0, nphi / float(duration_s))

    # Basic shape checks
    if psi_tb_phi_sorted.shape[0] != nphi:
        raise ValueError("psi_tb_phi_sorted first dimension must match len(phi_range)")

    with tempfile.TemporaryDirectory() as tmpdir:
        frame_paths = []

        for k, phi in enumerate(phi_range):
            # Extract eigenvector for this phi (column idx)
            psi_site = psi_tb_phi_sorted[k, :, idx]  # shape (dim,)

            # Transform to real-space basis using Wannier functions
            # Typical: Wxs_total shape (dim, nX)
            psi_x = psi_site @ Wxs_total  # shape (nX,)

            density = np.abs(psi_x) ** 2

            # Plot one frame
            fig, ax = plt.subplots()
            ax.plot(X_total, density)
            ax.set_xlabel("x")
            ax.set_ylabel(r"$|\psi(x)|^2$")
            ax.set_title(f"phi index {k+1}/{nphi}, dphi = {phi-phi_opt:.6g}")
            ax.grid(True, alpha=0.3)

            frame_file = os.path.join(tmpdir, f"frame_{k:04d}.png")
            fig.savefig(frame_file, dpi=dpi, bbox_inches="tight")
            plt.close(fig)

            frame_paths.append(frame_file)

        # Write GIF
        frames = [imageio.imread(p) for p in frame_paths]
        imageio.mimsave(out_gif_path, frames, fps=fps)

    return out_gif_path


def plot_density_with_og_lines(Nw,phi_range_size,winding_state_lower_idx,E_bands_phi_sorted,phi_opt,delta_phi,plots_dir):
    plt.figure(figsize=(10, 6))
    phi_range=np.linspace(0,2*np.pi,phi_range_size)
    for n in range(Nw):
        if n==winding_state_lower_idx:
            color='black'
        elif n==(winding_state_lower_idx+1):
            color='red'
        else:
            color='blue'
        plt.plot(phi_range, E_bands_phi_sorted[:, n], lw=1,color=color)
    plt.axvline(phi_opt, linestyle="--", linewidth=1, label=r"$\phi_{opt}$",color='black')
    plt.axvline(phi_opt+delta_phi, linestyle="--", linewidth=1, label=r"$\phi_{2}$",color='orange')
    plt.axvline(phi_opt-delta_phi, linestyle="--", linewidth=1, label=r"$\phi_{1}$",color='green')
    plt.legend()
    plt.savefig(plots_dir/"phason_spectrum")
    plt.close()



    















    
    