import os, time, csv
import numpy as np
import scipy.linalg as la
import matplotlib
import matplotlib.pyplot as plt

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
def perform_pod(snapshots):
    U, S, Vt = la.svd(snapshots, full_matrices=False)
    cum_energy = np.cumsum(S**2) / np.sum(S**2)
    return U, S, cum_energy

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

