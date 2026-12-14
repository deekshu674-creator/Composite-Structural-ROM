import os, time, csv
import numpy as np
import scipy.linalg as la
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base_dir = '/Users/msaideekshit/Desktop/Papers Manuscripts/research_upgrade/manuscript_01_composite_pod'
src_dir = os.path.join(base_dir, 'source_code')
data_dir = os.path.join(base_dir, 'data_and_parameters')
fig_dir = os.path.join(base_dir, 'figures_and_tables')
val_dir = os.path.join(base_dir, 'validation_results')

for d in [src_dir, data_dir, fig_dir, val_dir]:
    os.makedirs(d, exist_ok=True)

# 1. CLT & Constitutive Matrix Modeling
def calculate_q_matrix(E1, E2, G12, nu12):
    nu21 = nu12 * E2 / E1
    denom = 1.0 - nu12 * nu21
    return np.array([
        [E1 / denom, nu12 * E2 / denom, 0.0],
        [nu12 * E2 / denom, E2 / denom, 0.0],
        [0.0, 0.0, G12]
    ])

def transform_q(Q, theta_deg):
    th = np.radians(theta_deg)
    m = np.cos(th)
    n = np.sin(th)
    T = np.array([
        [m**2, n**2, 2*m*n],
        [n**2, m**2, -2*m*n],
        [-m*n, m*n, m**2 - n**2]
    ])
    T_inv = la.inv(T)
    R = np.diag([1.0, 1.0, 2.0])
    R_inv = np.diag([1.0, 1.0, 0.5])
    return T_inv @ Q @ R @ T @ R_inv

def calculate_abd(plies, total_thickness):
    N = len(plies)
    h = total_thickness
    z = np.linspace(-h/2, h/2, N+1)
    A = np.zeros((3, 3))
    B = np.zeros((3, 3))
    D = np.zeros((3, 3))
    for k in range(N):
        Q_mat, theta = plies[k]
        Q_bar = transform_q(Q_mat, theta)
        A += Q_bar * (z[k+1] - z[k])
        B += 0.5 * Q_bar * (z[k+1]**2 - z[k]**2)
        D += (1.0/3.0) * Q_bar * (z[k+1]**3 - z[k]**3)
    return A, B, D

# Materials
E_al = 71.7e9; nu_al = 0.33; rho_al = 2810.0; G_al = E_al / (2*(1+nu_al))
Q_al = calculate_q_matrix(E_al, E_al, G_al, nu_al)

E1_cf = 142.0e9; E2_cf = 9.8e9; G12_cf = 6.0e9; nu12_cf = 0.30; rho_cf = 1580.0
Q_cf = calculate_q_matrix(E1_cf, E2_cf, G12_cf, nu12_cf)

thickness = 0.01 # 10 mm
n_layers = 8

# Configurations
plies_iso = [(Q_al, 0.0)] * n_layers
A_iso, B_iso, D_iso = calculate_abd(plies_iso, thickness)

plies_ortho = [(Q_cf, 0.0), (Q_cf, 90.0), (Q_cf, 0.0), (Q_cf, 90.0),
               (Q_cf, 90.0), (Q_cf, 0.0), (Q_cf, 90.0), (Q_cf, 0.0)]
A_ortho, B_ortho, D_ortho = calculate_abd(plies_ortho, thickness)

plies_aniso = [(Q_cf, 45.0), (Q_cf, -45.0), (Q_cf, 30.0), (Q_cf, -30.0),
               (Q_cf, -30.0), (Q_cf, 30.0), (Q_cf, -45.0), (Q_cf, 45.0)]
A_aniso, B_aniso, D_aniso = calculate_abd(plies_aniso, thickness)

# 2. Structural Finite Element Model
class CompositeStructuralFEM:
    def __init__(self, L=1.0, b=0.1, h=0.01, n_elements=40, D_mat=None, rho=1600.0):
        self.L = L
        self.b = b
        self.h = h
        self.ne = n_elements
        self.nn = n_elements + 1
        self.D_mat = D_mat
        self.rho = rho
        
        self.dof_per_node = 3 # [w, theta, phi]
        self.total_dof = self.nn * self.dof_per_node
        self.build_system()
        
    def build_system(self):
        le = self.L / self.ne
        K_global = np.zeros((self.total_dof, self.total_dof))
        M_global = np.zeros((self.total_dof, self.total_dof))
        
        EI = self.D_mat[0, 0] * self.b
        GJ = 4.0 * self.D_mat[2, 2] * self.b
        K_bend_twist = self.D_mat[0, 2] * self.b
        m_bar = self.rho * self.b * self.h
        I_p = m_bar * (self.b**2 + self.h**2) / 12.0
        
        for e in range(self.ne):
            ke = np.zeros((6, 6))
            me = np.zeros((6, 6))
            
            k_b = (EI / le**3) * np.array([
                [12, 6*le, -12, 6*le],
                [6*le, 4*le**2, -6*le, 2*le**2],
                [-12, -6*le, 12, -6*le],
                [6*le, 2*le**2, -6*le, 4*le**2]
            ])
            m_b = (m_bar * le / 420.0) * np.array([
                [156, 22*le, 54, -13*le],
                [22*le, 4*le**2, 13*le, -3*le**2],
                [54, 13*le, 156, -22*le],
                [-13*le, -3*le**2, -22*le, 4*le**2]
            ])
            k_t = (GJ / le) * np.array([[1.0, -1.0], [-1.0, 1.0]])
            m_t = (I_p * le / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])
            
            bend_idx = [0, 1, 3, 4]
            tors_idx = [2, 5]
            for i_b, gi in enumerate(bend_idx):
                for j_b, gj in enumerate(bend_idx):
                    ke[gi, gj] += k_b[i_b, j_b]
                    me[gi, gj] += m_b[i_b, j_b]
            for i_t, gi in enumerate(tors_idx):
                for j_t, gj in enumerate(tors_idx):
                    ke[gi, gj] += k_t[i_t, j_t]
                    me[gi, gj] += m_t[i_t, j_t]
                    
            if abs(K_bend_twist) > 1e-5:
                c = K_bend_twist / le
                ke[1, 2] += c; ke[2, 1] += c
                ke[1, 5] -= c; ke[5, 1] -= c
                ke[4, 2] -= c; ke[2, 4] -= c
                ke[4, 5] += c; ke[5, 4] += c
            
            dofs = [3*e, 3*e+1, 3*e+2, 3*(e+1), 3*(e+1)+1, 3*(e+1)+2]
            for r in range(6):
                for c in range(6):
                    K_global[dofs[r], dofs[c]] += ke[r, c]
                    M_global[dofs[r], dofs[c]] += me[r, c]
                    
        free_dofs = np.arange(3, self.total_dof)
        self.K_free = K_global[np.ix_(free_dofs, free_dofs)]
        self.M_free = M_global[np.ix_(free_dofs, free_dofs)]
        self.free_dofs = free_dofs
        self.n_free = len(free_dofs)
        
        evals, evecs = la.eigh(self.K_free, self.M_free)
        self.nat_freqs_hz = np.sqrt(np.maximum(evals, 1e-4)) / (2.0 * np.pi)
        self.modes = evecs
        
        zeta = 0.015
        omega1 = 2 * np.pi * self.nat_freqs_hz[0]
        omega2 = 2 * np.pi * self.nat_freqs_hz[1]
        alpha_ray = 2 * zeta * (omega1 * omega2) / (omega1 + omega2)
        beta_ray = 2 * zeta / (omega1 + omega2)
        self.C_free = alpha_ray * self.M_free + beta_ray * self.K_free

    def solve_transient_newmark(self, f_dyn, t_vec, gamma=0.5, beta=0.25):
        nt = len(t_vec)
        dt = t_vec[1] - t_vec[0]
        ndof = self.n_free
        
        u = np.zeros((ndof, nt))
        v = np.zeros((ndof, nt))
        a = np.zeros((ndof, nt))
        
        a[:, 0] = la.solve(self.M_free, f_dyn[:, 0] - self.C_free @ v[:, 0] - self.K_free @ u[:, 0])
        
        a0 = 1.0 / (beta * dt**2)
        a1 = gamma / (beta * dt)
        a2 = 1.0 / (beta * dt)
        a3 = 1.0 / (2.0 * beta) - 1.0
        a4 = gamma / beta - 1.0
        a5 = (dt / 2.0) * (gamma / beta - 2.0)
        
        K_eff = self.K_free + a0 * self.M_free + a1 * self.C_free
        lu, piv = la.lu_factor(K_eff)
        
        for i in range(nt - 1):
            f_eff = (f_dyn[:, i+1] + 
                     self.M_free @ (a0 * u[:, i] + a2 * v[:, i] + a3 * a[:, i]) + 
                     self.C_free @ (a1 * u[:, i] + a4 * v[:, i] + a5 * a[:, i]))
            u_next = la.lu_solve((lu, piv), f_eff)
            a_next = a0 * (u_next - u[:, i]) - a2 * v[:, i] - a3 * a[:, i]
            v_next = v[:, i] + dt * ((1.0 - gamma) * a[:, i] + gamma * a_next)
            
            u[:, i+1] = u_next
            v[:, i+1] = v_next
            a[:, i+1] = a_next
            
        return u, v, a

# 3. Model Instances
fem_iso = CompositeStructuralFEM(L=1.0, b=0.1, h=0.01, n_elements=40, D_mat=D_iso, rho=rho_al)
fem_ortho = CompositeStructuralFEM(L=1.0, b=0.1, h=0.01, n_elements=40, D_mat=D_ortho, rho=rho_cf)
fem_aniso = CompositeStructuralFEM(L=1.0, b=0.1, h=0.01, n_elements=40, D_mat=D_aniso, rho=rho_cf)

print(f"ISO Natural Frequencies (Hz): {fem_iso.nat_freqs_hz[:4]}")
print(f"ORTHO Natural Frequencies (Hz): {fem_ortho.nat_freqs_hz[:4]}")
print(f"ANISO Natural Frequencies (Hz): {fem_aniso.nat_freqs_hz[:4]}")

# 4. Transient Dynamic Simulations
t_vec = np.linspace(0.0, 0.5, 1001)
f_iso = np.zeros((fem_iso.n_free, len(t_vec)))
f_ortho = np.zeros((fem_ortho.n_free, len(t_vec)))
f_aniso = np.zeros((fem_aniso.n_free, len(t_vec)))

rise_idx = 40
force_profile = np.clip(t_vec / (t_vec[rise_idx]), 0.0, 1.0) * 250.0
f_iso[-3, :] = force_profile
f_ortho[-3, :] = force_profile
f_aniso[-3, :] = force_profile

print("Executing Newmark-beta FOM simulations...")
t0 = time.time(); u_iso, v_iso, a_iso = fem_iso.solve_transient_newmark(f_iso, t_vec); t_fom_iso = time.time() - t0
t0 = time.time(); u_ortho, v_ortho, a_ortho = fem_ortho.solve_transient_newmark(f_ortho, t_vec); t_fom_ortho = time.time() - t0
t0 = time.time(); u_aniso, v_aniso, a_aniso = fem_aniso.solve_transient_newmark(f_aniso, t_vec); t_fom_aniso = time.time() - t0

# 5. POD & ROM Sweeps
def perform_pod(snapshots):
    U, S, Vt = la.svd(snapshots, full_matrices=False)
    cum_energy = np.cumsum(S**2) / np.sum(S**2)
    return U, S, cum_energy

U_iso, S_iso, E_iso = perform_pod(u_iso)
U_ortho, S_ortho, E_ortho = perform_pod(u_ortho)
U_aniso, S_aniso, E_aniso = perform_pod(u_aniso)

def solve_rom(fem, U_basis, k, f_dyn, t_vec):
    Phi = U_basis[:, :k]
    M_r = Phi.T @ fem.M_free @ Phi
    C_r = Phi.T @ fem.C_free @ Phi
    K_r = Phi.T @ fem.K_free @ Phi
    f_r = Phi.T @ f_dyn
    
    nt = len(t_vec)
    dt = t_vec[1] - t_vec[0]
    gamma, beta = 0.5, 0.25
    
    q = np.zeros((k, nt))
    q_dot = np.zeros((k, nt))
    q_ddot = np.zeros((k, nt))
    q_ddot[:, 0] = la.solve(M_r, f_r[:, 0] - C_r @ q_dot[:, 0] - K_r @ q[:, 0])
    
    a0 = 1.0 / (beta * dt**2)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = (dt / 2.0) * (gamma / beta - 2.0)
    
    K_eff = K_r + a0 * M_r + a1 * C_r
    lu, piv = la.lu_factor(K_eff)
    
    t0 = time.time()
    for i in range(nt - 1):
        f_eff = (f_r[:, i+1] + 
                 M_r @ (a0 * q[:, i] + a2 * q_dot[:, i] + a3 * q_ddot[:, i]) + 
                 C_r @ (a1 * q[:, i] + a4 * q_dot[:, i] + a5 * q_ddot[:, i]))
        q_next = la.lu_solve((lu, piv), f_eff)
        q_ddot_next = a0 * (q_next - q[:, i]) - a2 * q_dot[:, i] - a3 * q_ddot[:, i]
        q_dot_next = q_dot[:, i] + dt * ((1.0 - gamma) * q_ddot[:, i] + gamma * q_ddot_next)
        q[:, i+1] = q_next
        q_dot[:, i+1] = q_dot_next
        q_ddot[:, i+1] = q_ddot_next
    rom_time = time.time() - t0
    
    u_recon = Phi @ q
    return u_recon, rom_time

k_modes_list = [2, 4, 6, 8, 10, 15, 20]
results_sweep = []

for k in k_modes_list:
    u_rom_iso, t_rom_iso = solve_rom(fem_iso, U_iso, k, f_iso, t_vec)
    err_iso = la.norm(u_iso - u_rom_iso, 'fro') / la.norm(u_iso, 'fro')
    
    u_rom_ortho, t_rom_ortho = solve_rom(fem_ortho, U_ortho, k, f_ortho, t_vec)
    err_ortho = la.norm(u_ortho - u_rom_ortho, 'fro') / la.norm(u_ortho, 'fro')
    
    u_rom_aniso, t_rom_aniso = solve_rom(fem_aniso, U_aniso, k, f_aniso, t_vec)
    err_aniso = la.norm(u_aniso - u_rom_aniso, 'fro') / la.norm(u_aniso, 'fro')
    
    results_sweep.append({
        'k': k,
        'err_iso': err_iso, 'speedup_iso': t_fom_iso / max(t_rom_iso, 1e-4),
        'err_ortho': err_ortho, 'speedup_ortho': t_fom_ortho / max(t_rom_ortho, 1e-4),
        'err_aniso': err_aniso, 'speedup_aniso': t_fom_aniso / max(t_rom_aniso, 1e-4)
    })

# 6. Craig-Bampton Reduction
def craig_bampton_reduction(fem, n_boundary_nodes=1, n_retained_modes=6):
    b_dofs = np.arange(fem.n_free - 3*n_boundary_nodes, fem.n_free)
    i_dofs = np.setdiff1d(np.arange(fem.n_free), b_dofs)
    
    K_bb = fem.K_free[np.ix_(b_dofs, b_dofs)]
    K_ib = fem.K_free[np.ix_(i_dofs, b_dofs)]
    K_ii = fem.K_free[np.ix_(i_dofs, i_dofs)]
    
    M_bb = fem.M_free[np.ix_(b_dofs, b_dofs)]
    M_ib = fem.M_free[np.ix_(i_dofs, b_dofs)]
    M_ii = fem.M_free[np.ix_(i_dofs, i_dofs)]
    
    Psi_c = -la.solve(K_ii, K_ib)
    evals_i, evecs_i = la.eigh(K_ii, M_ii)
    Phi_n = evecs_i[:, :n_retained_modes]
    
    nb = len(b_dofs)
    T_CB = np.zeros((fem.n_free, nb + n_retained_modes))
    T_CB[b_dofs, :nb] = np.eye(nb)
    T_CB[i_dofs, :nb] = Psi_c
    T_CB[i_dofs, nb:] = Phi_n
    
    M_CB = T_CB.T @ fem.M_free @ T_CB
    K_CB = T_CB.T @ fem.K_free @ T_CB
    evals_CB, _ = la.eigh(K_CB, M_CB)
    return np.sqrt(np.maximum(evals_CB, 1e-4)) / (2.0 * np.pi)

freqs_CB_iso = craig_bampton_reduction(fem_iso, n_retained_modes=6)
freqs_CB_ortho = craig_bampton_reduction(fem_ortho, n_retained_modes=6)
freqs_CB_aniso = craig_bampton_reduction(fem_aniso, n_retained_modes=6)

# 7. Modal Assurance Criterion (MAC)
def compute_mac(modes1, modes2):
    n1 = modes1.shape[1]
    n2 = modes2.shape[1]
    mac = np.zeros((n1, n2))
    for i in range(n1):
        for j in range(n2):
            num = (modes1[:, i].T @ modes2[:, j])**2
            den = (modes1[:, i].T @ modes1[:, i]) * (modes2[:, j].T @ modes2[:, j])
            mac[i, j] = num / den if den > 0 else 0.0
    return mac

mac_iso = compute_mac(fem_iso.modes[:, :6], U_iso[:, :6])
mac_ortho = compute_mac(fem_ortho.modes[:, :6], U_ortho[:, :6])
mac_aniso = compute_mac(fem_aniso.modes[:, :6], U_aniso[:, :6])

# 8. Write CSV data tables
with open(os.path.join(data_dir, 'rom_convergence_benchmark.csv'), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Modes_k', 'Err_Iso', 'Speedup_Iso', 'Err_Ortho', 'Speedup_Ortho', 'Err_Aniso', 'Speedup_Aniso'])
    for r in results_sweep:
        writer.writerow([r['k'], f"{r['err_iso']:.6e}", f"{r['speedup_iso']:.2f}", 
                         f"{r['err_ortho']:.6e}", f"{r['speedup_ortho']:.2f}", 
                         f"{r['err_aniso']:.6e}", f"{r['speedup_aniso']:.2f}"])

with open(os.path.join(data_dir, 'natural_frequencies_comparison.csv'), 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Mode_Index', 'FOM_Iso_Hz', 'CB_Iso_Hz', 'FOM_Ortho_Hz', 'CB_Ortho_Hz', 'FOM_Aniso_Hz', 'CB_Aniso_Hz'])
    for m in range(6):
        writer.writerow([m+1, f"{fem_iso.nat_freqs_hz[m]:.3f}", f"{freqs_CB_iso[m]:.3f}",
                         f"{fem_ortho.nat_freqs_hz[m]:.3f}", f"{freqs_CB_ortho[m]:.3f}",
                         f"{fem_aniso.nat_freqs_hz[m]:.3f}", f"{freqs_CB_aniso[m]:.3f}"])

# 9. Plotting Figures
dpi_val = 300

# Fig 1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=dpi_val)
modes_plot = np.arange(1, 26)
ax1.semilogy(modes_plot, S_iso[:25] / S_iso[0], 'o-', color='#1f77b4', lw=2, label='Isotropic (Al 7075-T6)')
ax1.semilogy(modes_plot, S_ortho[:25] / S_ortho[0], 's--', color='#2ca02c', lw=2, label='Orthotropic ([0/90]s)')
ax1.semilogy(modes_plot, S_aniso[:25] / S_aniso[0], '^-.', color='#d62728', lw=2, label='Anisotropic ([+45/-45/+30/-30]s)')
ax1.set_xlabel('POD Mode Index $i$', fontsize=11, fontweight='bold')
ax1.set_ylabel('Normalized Singular Value $\\sigma_i / \\sigma_1$', fontsize=11, fontweight='bold')
ax1.set_title('(a) Singular Value Decay Spectrum', fontsize=12, fontweight='bold')
ax1.grid(True, which='both', ls=':')
ax1.legend(frameon=True, fontsize=10)

ax2.plot(modes_plot, E_iso[:25] * 100, 'o-', color='#1f77b4', lw=2, label='Isotropic')
ax2.plot(modes_plot, E_ortho[:25] * 100, 's--', color='#2ca02c', lw=2, label='Orthotropic')
ax2.plot(modes_plot, E_aniso[:25] * 100, '^-.', color='#d62728', lw=2, label='Anisotropic')
ax2.axhline(99.9, color='k', ls=':', label='99.9% Energy Threshold')
ax2.set_xlabel('Retained POD Modes $k$', fontsize=11, fontweight='bold')
ax2.set_ylabel('Cumulative Energy Fraction $\\mathcal{E}(k)$ (%)', fontsize=11, fontweight='bold')
ax2.set_title('(b) Cumulative Energy Capture', fontsize=12, fontweight='bold')
ax2.grid(True, ls=':')
ax2.legend(frameon=True, fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'fig01_singular_value_energy_decay.pdf'))
plt.savefig(os.path.join(fig_dir, 'fig01_singular_value_energy_decay.png'))
plt.close()

# Fig 2
u_rom_aniso_k6, _ = solve_rom(fem_aniso, U_aniso, 6, f_aniso, t_vec)
tip_fom = u_aniso[-3, :] * 1e3
tip_rom = u_rom_aniso_k6[-3, :] * 1e3
tip_diff = tip_fom - tip_rom

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, dpi=dpi_val)
ax1.plot(t_vec, tip_fom, 'b-', lw=2.0, label='Full-Order Model (FOM, N=120)')
ax1.plot(t_vec, tip_rom, 'r--', lw=1.5, label='POD-ROM ($k=6$, 95% dof reduction)')
ax1.set_ylabel('Tip Deflection $w_{tip}(t)$ (mm)', fontsize=11, fontweight='bold')
ax1.set_title('Transient Dynamic Response of Anisotropic Laminate under Step Load', fontsize=12, fontweight='bold')
ax1.grid(True, ls=':')
ax1.legend(frameon=True, loc='lower right', fontsize=10)

ax2.plot(t_vec, tip_diff, 'k-', lw=1.2, label='Reconstruction Residual (FOM - ROM)')
ax2.set_xlabel('Time $t$ (seconds)', fontsize=11, fontweight='bold')
ax2.set_ylabel('Error $\\Delta w(t)$ (mm)', fontsize=11, fontweight='bold')
ax2.grid(True, ls=':')
ax2.legend(frameon=True, loc='upper right', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'fig02_transient_response_validation.pdf'))
plt.savefig(os.path.join(fig_dir, 'fig02_transient_response_validation.png'))
plt.close()

# Fig 3
ks = [r['k'] for r in results_sweep]
err_iso = [r['err_iso'] for r in results_sweep]
err_ortho = [r['err_ortho'] for r in results_sweep]
err_aniso = [r['err_aniso'] for r in results_sweep]
speedups = [r['speedup_aniso'] for r in results_sweep]

fig, ax1 = plt.subplots(figsize=(8, 4.8), dpi=dpi_val)
ax2 = ax1.twinx()
ax1.semilogy(ks, err_iso, 'o-', color='#1f77b4', lw=2, label='Error: Isotropic')
ax1.semilogy(ks, err_ortho, 's--', color='#2ca02c', lw=2, label='Error: Orthotropic')
ax1.semilogy(ks, err_aniso, '^-.', color='#d62728', lw=2, label='Error: Anisotropic')
ax2.plot(ks, speedups, 'd-', color='#ff7f0e', lw=2.5, label='Speedup Factor ($T_{FOM}/T_{ROM}$)')
ax1.set_xlabel('Number of Retained POD Modes $k$', fontsize=11, fontweight='bold')
ax1.set_ylabel('Relative Frobenius Error $\\|U - \\hat{U}\\|_F / \\|U\\|_F$', fontsize=11, fontweight='bold', color='k')
ax2.set_ylabel('Computational Speedup Factor', fontsize=11, fontweight='bold', color='#ff7f0e')
ax1.set_title('ROM Accuracy vs Computational Speedup Trade-Off', fontsize=12, fontweight='bold')
ax1.grid(True, ls=':')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right', frameon=True, fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, 'fig03_error_speedup_tradeoff.pdf'))
plt.savefig(os.path.join(fig_dir, 'fig03_error_speedup_tradeoff.png'))
plt.close()

# Fig 4
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=dpi_val)
titles = ['Isotropic (Al 7075)', 'Orthotropic (CFRP UD)', 'Anisotropic (CFRP Angle-Ply)']
macs = [mac_iso, mac_ortho, mac_aniso]
for ax, mac, t in zip(axes, macs, titles):
    im = ax.imshow(mac, cmap='Blues', vmin=0, vmax=1, origin='lower')
    ax.set_title(t, fontsize=11, fontweight='bold')
    ax.set_xlabel('POD Mode Index', fontsize=10)
    ax.set_ylabel('FOM Vibration Mode Index', fontsize=10)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f'$\\psi_{i+1}$' for i in range(6)])
    ax.set_yticks(range(6))
    ax.set_yticklabels([f'$\\phi_{i+1}$' for i in range(6)])
    for i in range(6):
        for j in range(6):
            val = mac[i, j]
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', 
                    color='white' if val > 0.5 else 'black', fontsize=8)
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label='Modal Assurance Criterion (MAC)')
plt.savefig(os.path.join(fig_dir, 'fig04_modal_assurance_criterion.pdf'))
plt.savefig(os.path.join(fig_dir, 'fig04_modal_assurance_criterion.png'))
plt.close()

# Copy runner to source_code/
import shutil
shutil.copy2('/tmp/run_ms01_clean.py', os.path.join(src_dir, 'composite_pod_solver.py'))

# Write automated test script in validation_results
with open(os.path.join(val_dir, 'test_composite_pod.py'), 'w') as f:
    f.write('''import unittest
import numpy as np
import scipy.linalg as la
from source_code.composite_pod_solver import calculate_q_matrix, transform_q, CompositeStructuralFEM, D_iso, rho_al

class TestCompositePOD(unittest.TestCase):
    def test_q_matrix_symmetry(self):
        Q = calculate_q_matrix(140e9, 10e9, 5e9, 0.3)
        self.assertTrue(np.allclose(Q, Q.T))

    def test_transformation_invariance(self):
        Q = calculate_q_matrix(140e9, 10e9, 5e9, 0.3)
        Q_0 = transform_q(Q, 0.0)
        self.assertTrue(np.allclose(Q, Q_0))

    def test_positive_definiteness(self):
        fem = CompositeStructuralFEM(L=1.0, b=0.1, h=0.01, n_elements=10, D_mat=D_iso, rho=rho_al)
        evals = la.eigvalsh(fem.K_free)
        self.assertTrue(np.all(evals > 0))

if __name__ == '__main__':
    unittest.main()
''')

print("SUCCESS: MS01 solver, simulations, data tables, and figures generated!")
