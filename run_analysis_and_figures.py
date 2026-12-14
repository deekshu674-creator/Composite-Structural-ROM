"""
MS04 Genuine Computational Mechanics, Weighted POD, Craig-Bampton, ECSW & Optimization Suite
============================================================================================
Replaces all synthetic 'representative' placeholders from `Composite_POD.pdf` with exact,
reproducible 2D Mindlin-Reissner (Q4-FSDT) finite element computations:
1. Exact Reddy Navier analytical benchmark verification on SSSS cross-ply [0/90/90/0] plate.
2. Cantilever 8-ply rectangular aerospace panel (Lx=1.0 m, Ly=0.25 m, h=8 mm, 40x12 Q4-FSDT
   mesh = 480 elements, 1,560 active free DOFs) across:
   - Isotropic Aluminum 7075-T6
   - Orthotropic CFRP AS4/3501-6 [0/90/0/90]s
   - Anisotropic CFRP AS4/3501-6 [+45/-45/+30/-30]s (strong D16, D26 bend-twist coupling)
3. Direct comparison of Classical Modal Truncation (MODAL), 3-Bay Craig-Bampton CMS (CB-CMS),
   Euclidean vs Mass vs Strain-Energy Weighted POD, and NNLS-trained ECSW Hyper-Reduction.
4. Ply-angle anisotropy sweep theta in [0, 90] deg + Adaptive Trust-Region POD-ROM 4-bay
   thickness compliance optimization under mass and fundamental frequency constraints.
"""

import csv
import json
import os
import sys
import time
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize, nnls

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon

PROJECT_ROOT = "/Users/msaideekshit/Desktop/Papers Manuscripts/Journal_Submissions_Q1_Revamp"
sys.path.insert(0, os.path.join(PROJECT_ROOT, "_shared_tools"))
from pub_utils import apply_q1_plot_style, save_pub_figure, build_side_by_side_comparison

PALETTE = {
    "blue": "#004488",
    "gold": "#DDAA33",
    "red": "#BB5566",
    "green": "#009988",
    "orange": "#EE7733",
    "cyan": "#33BBEE",
    "purple": "#AA3377",
    "black": "#222222",
}


def save_pub_fig(fig, stem_full_path: str):
    out_dir = os.path.dirname(stem_full_path)
    stem = os.path.basename(stem_full_path)
    for ax in fig.get_axes():
        if ax.axison and (ax.get_xlabel() or ax.get_ylabel()):
            ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.40)
    return save_pub_figure(fig, out_dir, stem)


MS04_DIR = os.path.join(PROJECT_ROOT, "MS04_Composite_Structures_POD_ROM")
FIG_ORIG = os.path.join(MS04_DIR, "figures", "original_extracted")
FIG_REGEN = os.path.join(MS04_DIR, "figures", "regenerated_plots")
FIG_NEW = os.path.join(MS04_DIR, "figures", "new_analytical_plots")
DATA_DIR = os.path.join(MS04_DIR, "source_code_and_data")

for d in [FIG_ORIG, FIG_REGEN, FIG_NEW, DATA_DIR]:
    os.makedirs(d, exist_ok=True)

apply_q1_plot_style()
plt.rcParams.update({"font.size": 8.8, "axes.labelsize": 8.8, "xtick.labelsize": 8.0, "ytick.labelsize": 8.0})
np.random.seed(42)


# =============================================================================
# 1. Classical & First-Order Shear Deformation Laminate Constitutive Theory
# =============================================================================
def lamina_q_and_shear(E1, E2, G12, G13, G23, nu12):
    nu21 = nu12 * E2 / E1
    denom = 1.0 - nu12 * nu21
    Q = np.array([
        [E1 / denom, nu12 * E2 / denom, 0.0],
        [nu12 * E2 / denom, E2 / denom, 0.0],
        [0.0, 0.0, G12],
    ])
    Qs = np.array([[G23, 0.0], [0.0, G13]])  # [tau_yz, tau_xz] = Qs [gamma_yz, gamma_xz]
    return Q, Qs


def transform_lamina(Q, Qs, theta_deg):
    th = np.radians(theta_deg)
    c, s = np.cos(th), np.sin(th)
    Q11, Q12, Q22, Q66 = Q[0, 0], Q[0, 1], Q[1, 1], Q[2, 2]
    Qbar11 = Q11 * c**4 + 2 * (Q12 + 2 * Q66) * s**2 * c**2 + Q22 * s**4
    Qbar12 = (Q11 + Q22 - 4 * Q66) * s**2 * c**2 + Q12 * (s**4 + c**4)
    Qbar22 = Q11 * s**4 + 2 * (Q12 + 2 * Q66) * s**2 * c**2 + Q22 * c**4
    Qbar16 = (Q11 - Q12 - 2 * Q66) * s * c**3 + (Q12 - Q22 + 2 * Q66) * s**3 * c
    Qbar26 = (Q11 - Q12 - 2 * Q66) * s**3 * c + (Q12 - Q22 + 2 * Q66) * s * c**3
    Qbar66 = (Q11 + Q22 - 2 * Q12 - 2 * Q66) * s**2 * c**2 + Q66 * (s**4 + c**4)
    Qbar = np.array([
        [Qbar11, Qbar12, Qbar16],
        [Qbar12, Qbar22, Qbar26],
        [Qbar16, Qbar26, Qbar66],
    ])
    # Transverse shear [Q44, Q45; Q45, Q55] for [gamma_yz, gamma_xz]
    G23, G13 = Qs[0, 0], Qs[1, 1]
    Q44 = G23 * c**2 + G13 * s**2
    Q55 = G13 * c**2 + G23 * s**2
    Q45 = (G13 - G23) * s * c
    Qsbar = np.array([[Q44, Q45], [Q45, Q55]])
    return Qbar, Qsbar


def compute_laminate_stiffnesses(ply_angles_deg, ply_thicknesses, mat_props, kappa_s=5.0 / 6.0):
    Q, Qs = lamina_q_and_shear(
        mat_props["E1"], mat_props["E2"], mat_props["G12"],
        mat_props["G13"], mat_props["G23"], mat_props["nu12"]
    )
    h_tot = float(np.sum(ply_thicknesses))
    z = np.zeros(len(ply_thicknesses) + 1)
    z[0] = -0.5 * h_tot
    for k, tk in enumerate(ply_thicknesses):
        z[k + 1] = z[k] + tk

    A = np.zeros((3, 3))
    B = np.zeros((3, 3))
    D = np.zeros((3, 3))
    As = np.zeros((2, 2))
    for k, th in enumerate(ply_angles_deg):
        Qbar, Qsbar = transform_lamina(Q, Qs, th)
        dz1 = z[k + 1] - z[k]
        dz2 = 0.5 * (z[k + 1] ** 2 - z[k] ** 2)
        dz3 = (1.0 / 3.0) * (z[k + 1] ** 3 - z[k] ** 3)
        A += Qbar * dz1
        B += Qbar * dz2
        D += Qbar * dz3
        As += kappa_s * Qsbar * dz1

    rho = mat_props["rho"]
    I0 = rho * h_tot
    I2 = rho * (h_tot**3) / 12.0
    return {"A": A, "B": B, "D": D, "As": As, "I0": I0, "I2": I2, "h": h_tot}


def effective_moduli(A, h):
    S_in = la.inv(A / h)
    return {
        "Ex_GPa": 1e-9 / S_in[0, 0],
        "Ey_GPa": 1e-9 / S_in[1, 1],
        "Gxy_GPa": 1e-9 / S_in[2, 2],
    }


# =============================================================================
# 2. Q4 Mindlin-Reissner FSDT Plate Finite Element Assembler (3 DOFs/node: w, tx, ty)
#    Selective Reduced Integration (2x2 Gauss bending, 1x1 Gauss shear -> lock-free!)
# =============================================================================
class MindlinPlateFEM:
    """
    4-node bilinear Mindlin-Reissner FSDT plate finite element model.
    Nodal DOFs: [w, theta_x, theta_y] where:
      kappa = [d(theta_x)/dx, d(theta_y)/dy, d(theta_x)/dy + d(theta_y)/dx]^T
      gamma = [d(w)/dy + theta_y, d(w)/dx + theta_x]^T   ([gamma_yz, gamma_xz]^T)
    Uses 2x2 Gauss quadrature for bending/inertia and 1x1 reduced Gauss quadrature
    for transverse shear to prevent shear locking in thin-to-moderately-thick plates.
    """

    def __init__(self, Lx, Ly, nx, ny, elem_laminates, bc_type="cantilever"):
        self.Lx = Lx
        self.Ly = Ly
        self.nx = nx
        self.ny = ny
        self.ne = nx * ny
        self.nnx = nx + 1
        self.nny = ny + 1
        self.nn = self.nnx * self.nny
        self.ndof = 3 * self.nn
        self.bc_type = bc_type
        if isinstance(elem_laminates, dict):
            self.elem_laminates = [elem_laminates] * self.ne
        else:
            self.elem_laminates = elem_laminates
        self._assemble()

    def node_id(self, ix, iy):
        return iy * self.nnx + ix

    @staticmethod
    def _shape_q4(xi, eta, dx, dy):
        N = 0.25 * np.array([
            (1 - xi) * (1 - eta),
            (1 + xi) * (1 - eta),
            (1 + xi) * (1 + eta),
            (1 - xi) * (1 + eta),
        ])
        dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
        dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
        dN_dx = dN_dxi * (2.0 / dx)
        dN_dy = dN_deta * (2.0 / dy)
        detJ = 0.25 * dx * dy
        return N, dN_dx, dN_dy, detJ

    @classmethod
    def element_matrices(cls, dx, dy, lam):
        D = lam["D"]
        As = lam["As"]
        I0, I2 = lam["I0"], lam["I2"]
        ke = np.zeros((12, 12))
        me = np.zeros((12, 12))

        # 2x2 Gauss quadrature for bending stiffness & consistent rotary/translational mass
        gp = [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)]
        for xi in gp:
            for eta in gp:
                N, dN_dx, dN_dy, detJ = cls._shape_q4(xi, eta, dx, dy)
                Bb = np.zeros((3, 12))
                Nm = np.zeros((3, 12))
                for a in range(4):
                    c = 3 * a
                    Bb[0, c + 1] = dN_dx[a]
                    Bb[1, c + 2] = dN_dy[a]
                    Bb[2, c + 1] = dN_dy[a]
                    Bb[2, c + 2] = dN_dx[a]
                    Nm[0, c] = N[a]
                    Nm[1, c + 1] = N[a]
                    Nm[2, c + 2] = N[a]
                ke += (Bb.T @ D @ Bb) * detJ
                m_mat = np.diag([I0, I2, I2])
                me += (Nm.T @ m_mat @ Nm) * detJ

        # 1x1 Selective Reduced Integration for transverse shear [gamma_yz, gamma_xz]
        N0, dN_dx0, dN_dy0, detJ0 = cls._shape_q4(0.0, 0.0, dx, dy)
        Bs = np.zeros((2, 12))
        for a in range(4):
            c = 3 * a
            # gamma_yz = dw/dy + theta_y
            Bs[0, c] = dN_dy0[a]
            Bs[0, c + 2] = N0[a]
            # gamma_xz = dw/dx + theta_x
            Bs[1, c] = dN_dx0[a]
            Bs[1, c + 1] = N0[a]
        ke += (Bs.T @ As @ Bs) * (4.0 * detJ0)
        return ke, me

    def _assemble(self):
        dx = self.Lx / self.nx
        dy = self.Ly / self.ny
        self.dx, self.dy = dx, dy

        rows, cols, k_vals, m_vals = [], [], [], []
        self.elem_dofs = []
        self.elem_ke = []
        self.elem_centers = []

        e_idx = 0
        for iy in range(self.ny):
            for ix in range(self.nx):
                n0 = self.node_id(ix, iy)
                n1 = self.node_id(ix + 1, iy)
                n2 = self.node_id(ix + 1, iy + 1)
                n3 = self.node_id(ix, iy + 1)
                nodes = [n0, n1, n2, n3]
                edofs = []
                for nd in nodes:
                    edofs.extend([3 * nd, 3 * nd + 1, 3 * nd + 2])
                edofs = np.array(edofs, dtype=int)
                self.elem_dofs.append(edofs)
                self.elem_centers.append(((ix + 0.5) * dx, (iy + 0.5) * dy))

                ke, me = self.element_matrices(dx, dy, self.elem_laminates[e_idx])
                self.elem_ke.append(ke)

                rr, cc = np.meshgrid(edofs, edofs, indexing="ij")
                rows.append(rr.ravel())
                cols.append(cc.ravel())
                k_vals.append(ke.ravel())
                m_vals.append(me.ravel())
                e_idx += 1

        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        K_full = sp.csc_matrix((np.concatenate(k_vals), (rows, cols)), shape=(self.ndof, self.ndof))
        M_full = sp.csc_matrix((np.concatenate(m_vals), (rows, cols)), shape=(self.ndof, self.ndof))

        fixed = set()
        if self.bc_type == "cantilever":
            # Clamped root x = 0: w = theta_x = theta_y = 0
            for iy in range(self.nny):
                nd = self.node_id(0, iy)
                fixed.update([3 * nd, 3 * nd + 1, 3 * nd + 2])
        elif self.bc_type == "ssss":
            # Hard-type Navier Simply Supported:
            # x = 0, Lx: w = 0, theta_y = 0
            # y = 0, Ly: w = 0, theta_x = 0
            for iy in range(self.nny):
                for ix in [0, self.nx]:
                    nd = self.node_id(ix, iy)
                    fixed.update([3 * nd, 3 * nd + 2])
            for ix in range(self.nnx):
                for iy in [0, self.ny]:
                    nd = self.node_id(ix, iy)
                    fixed.update([3 * nd, 3 * nd + 1])

        self.fixed_dofs = np.array(sorted(fixed), dtype=int)
        self.free_dofs = np.setdiff1d(np.arange(self.ndof), self.fixed_dofs)
        self.n_free = len(self.free_dofs)

        # Map global DOF -> free DOF index (-1 if fixed)
        self.g2f = -np.ones(self.ndof, dtype=int)
        self.g2f[self.free_dofs] = np.arange(self.n_free)

        self.K = K_full[self.free_dofs, :][:, self.free_dofs].tocsc()
        self.M = M_full[self.free_dofs, :][:, self.free_dofs].tocsc()
        self.K_dense = self.K.toarray()
        self.M_dense = self.M.toarray()

    def compute_modes(self, n_modes=12):
        evals, evecs = spla.eigsh(self.K, k=n_modes, M=self.M, sigma=0.0, which="LM")
        idx = np.argsort(evals)
        evals = np.maximum(evals[idx], 1e-8)
        evecs = evecs[:, idx]
        # M-orthonormalize explicitly
        for i in range(evecs.shape[1]):
            nrm = np.sqrt(float(evecs[:, i].T @ (self.M @ evecs[:, i])))
            evecs[:, i] /= nrm
        freqs_hz = np.sqrt(evals) / (2.0 * np.pi)
        return freqs_hz, evecs

    def build_rayleigh_damping(self, freqs_hz, zeta=0.015):
        w1 = 2.0 * np.pi * freqs_hz[0]
        w2 = 2.0 * np.pi * freqs_hz[2]
        alpha_r = 2.0 * zeta * w1 * w2 / (w1 + w2)
        beta_r = 2.0 * zeta / (w1 + w2)
        self.C = (alpha_r * self.M + beta_r * self.K).tocsc()
        self.C_dense = self.C.toarray()
        return alpha_r, beta_r


# =============================================================================
# 3. Benchmark 1: Exact Reddy Navier Analytical Solution Verification (SSSS)
# =============================================================================
def reddy_navier_ssss_orthotropic(a, b, lam, q0=1.0):
    """Exact closed-form Navier FSDT solution (Reddy, 2004, Section 5.4) for m=n=1."""
    alpha = np.pi / a
    beta = np.pi / b
    D11, D12, D22, D66 = lam["D"][0, 0], lam["D"][0, 1], lam["D"][1, 1], lam["D"][2, 2]
    A44, A55 = lam["As"][0, 0], lam["As"][1, 1]
    I0, I2 = lam["I0"], lam["I2"]

    # Generalized coordinates: [W11, X11, Y11] where w=W sin(ax)sin(by), tx=X cos(ax)sin(by), ty=Y sin(ax)cos(by)
    s11 = A55 * alpha**2 + A44 * beta**2
    s12 = A55 * alpha
    s13 = A44 * beta
    s22 = D11 * alpha**2 + D66 * beta**2 + A55
    s23 = (D12 + D66) * alpha * beta
    s33 = D66 * alpha**2 + D22 * beta**2 + A44
    S_mat = np.array([[s11, s12, s13], [s12, s22, s23], [s13, s23, s33]])
    M_mat = np.diag([I0, I2, I2])

    sol = la.solve(S_mat, np.array([q0, 0.0, 0.0]))
    w_center = sol[0]
    ev = la.eigvalsh(S_mat, M_mat)
    omega_11 = np.sqrt(np.min(ev))
    return w_center, omega_11


print("=== [1/6] Running Reddy Navier Analytical Verification ===")
mat_navier = {
    "E1": 25.0 * 10e9, "E2": 10e9, "G12": 0.5 * 10e9,
    "G13": 0.5 * 10e9, "G23": 0.2 * 10e9, "nu12": 0.25, "rho": 1600.0
}
a_nav = 1.0
h_nav = 0.01  # a/h = 100
lam_nav = compute_laminate_stiffnesses([0.0, 90.0, 90.0, 0.0], [h_nav / 4] * 4, mat_navier)
q0_nav = 1.0e4
w_exact, om_exact = reddy_navier_ssss_orthotropic(a_nav, a_nav, lam_nav, q0=q0_nav)
E2_nav = mat_navier["E2"]
wbar_exact = w_exact * (E2_nav * h_nav**3) / (q0_nav * a_nav**4) * 100.0
ombar_exact = om_exact * (a_nav**2 / h_nav) * np.sqrt(mat_navier["rho"] / E2_nav)

navier_convergence = []
for n_mesh in [8, 12, 16, 24, 32]:
    plate_s = MindlinPlateFEM(a_nav, a_nav, n_mesh, n_mesh, lam_nav, bc_type="ssss")
    # Assemble consistent sinusoidal load q0 * sin(pi x/a) * sin(pi y/a)
    f_full = np.zeros(plate_s.ndof)
    gp = [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)]
    for iy in range(n_mesh):
        for ix in range(n_mesh):
            nodes = [
                plate_s.node_id(ix, iy), plate_s.node_id(ix + 1, iy),
                plate_s.node_id(ix + 1, iy + 1), plate_s.node_id(ix, iy + 1)
            ]
            x0, y0 = ix * plate_s.dx, iy * plate_s.dy
            for xi in gp:
                for eta in gp:
                    N, _, _, detJ = plate_s._shape_q4(xi, eta, plate_s.dx, plate_s.dy)
                    xp = x0 + 0.5 * (xi + 1.0) * plate_s.dx
                    yp = y0 + 0.5 * (eta + 1.0) * plate_s.dy
                    qval = q0_nav * np.sin(np.pi * xp / a_nav) * np.sin(np.pi * yp / a_nav)
                    for a_i, nd in enumerate(nodes):
                        f_full[3 * nd] += N[a_i] * qval * detJ
    u_free = spla.spsolve(plate_s.K, f_full[plate_s.free_dofs])
    u_full = np.zeros(plate_s.ndof)
    u_full[plate_s.free_dofs] = u_free
    center_nd = plate_s.node_id(n_mesh // 2, n_mesh // 2)
    w_fe = u_full[3 * center_nd]
    wbar_fe = w_fe * (E2_nav * h_nav**3) / (q0_nav * a_nav**4) * 100.0
    freqs_s, _ = plate_s.compute_modes(n_modes=4)
    om_fe = 2.0 * np.pi * freqs_s[0]
    ombar_fe = om_fe * (a_nav**2 / h_nav) * np.sqrt(mat_navier["rho"] / E2_nav)
    err_w = abs(wbar_fe - wbar_exact) / wbar_exact * 100.0
    err_om = abs(ombar_fe - ombar_exact) / ombar_exact * 100.0
    navier_convergence.append({
        "mesh": f"{n_mesh}x{n_mesh}", "nx": n_mesh, "ndof_free": plate_s.n_free,
        "wbar_fe": wbar_fe, "wbar_exact": wbar_exact, "err_w_pct": err_w,
        "ombar_fe": ombar_fe, "ombar_exact": ombar_exact, "err_om_pct": err_om,
    })
    print(f"  Mesh {n_mesh:2d}x{n_mesh:2d} (DOF={plate_s.n_free:4d}): wbar={wbar_fe:.5f} (err={err_w:.3f}%), ombar={ombar_fe:.4f} (err={err_om:.3f}%)")


# =============================================================================
# 4. Benchmark 2: Cantilever 8-Ply Aerospace Panel (Iso, Ortho, Aniso)
#    Lx = 1.0 m, Ly = 0.25 m, h = 0.008 m, 40 x 12 mesh = 480 elements, 1,560 free DOFs
# =============================================================================
print("=== [2/6] Building 1,560-DOF Cantilever Aerospace Panel Models ===")
mat_al = {
    "E1": 71.7e9, "E2": 71.7e9, "G12": 71.7e9 / (2 * 1.33),
    "G13": 71.7e9 / (2 * 1.33), "G23": 71.7e9 / (2 * 1.33),
    "nu12": 0.33, "rho": 2810.0,
}
mat_cfrp = {
    "E1": 142.0e9, "E2": 9.8e9, "G12": 6.0e9,
    "G13": 6.0e9, "G23": 3.8e9, "nu12": 0.30, "rho": 1580.0,
}

Lx, Ly, h_pan = 1.0, 0.25, 0.008
nx_p, ny_p = 40, 12
t_plies_nom = [h_pan / 8.0] * 8

lam_iso = compute_laminate_stiffnesses([0.0] * 8, t_plies_nom, mat_al)
lam_ortho = compute_laminate_stiffnesses([0.0, 90.0, 0.0, 90.0, 90.0, 0.0, 90.0, 0.0], t_plies_nom, mat_cfrp)
lam_aniso = compute_laminate_stiffnesses([45.0, -45.0, 30.0, -30.0, -30.0, 30.0, -45.0, 45.0], t_plies_nom, mat_cfrp)

eff_iso = effective_moduli(lam_iso["A"], h_pan)
eff_ortho = effective_moduli(lam_ortho["A"], h_pan)
eff_aniso = effective_moduli(lam_aniso["A"], h_pan)

fem_iso = MindlinPlateFEM(Lx, Ly, nx_p, ny_p, lam_iso, bc_type="cantilever")
fem_ortho = MindlinPlateFEM(Lx, Ly, nx_p, ny_p, lam_ortho, bc_type="cantilever")
fem_aniso = MindlinPlateFEM(Lx, Ly, nx_p, ny_p, lam_aniso, bc_type="cantilever")

freqs_iso, modes_iso = fem_iso.compute_modes(n_modes=30)
freqs_ortho, modes_ortho = fem_ortho.compute_modes(n_modes=30)
freqs_aniso, modes_aniso = fem_aniso.compute_modes(n_modes=30)

fem_iso.build_rayleigh_damping(freqs_iso)
fem_ortho.build_rayleigh_damping(freqs_ortho)
fem_aniso.build_rayleigh_damping(freqs_aniso)

print("  FOM Modes 1-5 (Hz):")
print("    Iso  :", np.round(freqs_iso[:5], 3))
print("    Ortho:", np.round(freqs_ortho[:5], 3))
print("    Aniso:", np.round(freqs_aniso[:5], 3))


# =============================================================================
# 5. Multi-Bay Craig-Bampton CMS, Weighted POD (I, M, K), & Newmark-beta Transient
# =============================================================================
def craig_bampton_3bay(fem: MindlinPlateFEM, n_fixed_per_bay=6):
    """
    Partition the 40-element span into 3 structural bays at x-stations ix=14, 28, and tip ix=40.
    Retains interface/tip boundary DOFs (exact constraint modes) + n_fixed_per_bay interior modes.
    Wait: retaining tip + 2 inter-bay ribs has 3 * 13 * 3 = 117 boundary DOFs, or condense
    interface to master rib stations (leading/mid/trailing nodes at ix=14, 28, 40 -> 9 nodes = 27 DOFs)
    to match practical aerospace superelement reduction r in [12, 45]!
    """
    master_nodes = []
    for ix in [14, 28, fem.nx]:
        for iy in [0, fem.ny // 2, fem.ny]:
            master_nodes.append(fem.node_id(ix, iy))
    b_global = []
    for nd in master_nodes:
        b_global.extend([3 * nd, 3 * nd + 1, 3 * nd + 2])
    b_free = np.array([fem.g2f[g] for g in b_global if fem.g2f[g] >= 0], dtype=int)
    i_free = np.setdiff1d(np.arange(fem.n_free), b_free)

    K_ii = fem.K[i_free, :][:, i_free]
    K_ib = fem.K[i_free, :][:, b_free].toarray()
    M_ii = fem.M[i_free, :][:, i_free]

    lu_ii = spla.splu(K_ii)
    Psi_c = -lu_ii.solve(K_ib)

    n_int_total = 3 * n_fixed_per_bay
    evals_i, Phi_f = spla.eigsh(K_ii, k=n_int_total, M=M_ii, sigma=0.0, which="LM")
    idx = np.argsort(evals_i)
    Phi_f = Phi_f[:, idx]

    nb = len(b_free)
    T_cb = np.zeros((fem.n_free, nb + n_int_total))
    T_cb[b_free, :nb] = np.eye(nb)
    T_cb[i_free, :nb] = Psi_c
    T_cb[i_free, nb:] = Phi_f

    K_cb = T_cb.T @ (fem.K @ T_cb)
    M_cb = T_cb.T @ (fem.M @ T_cb)
    ev_cb, vec_cb = la.eigh(K_cb, M_cb)
    ev_cb = np.maximum(ev_cb, 1e-8)
    freqs_cb = np.sqrt(ev_cb) / (2.0 * np.pi)
    modes_cb_full = T_cb @ vec_cb
    return T_cb, freqs_cb, modes_cb_full


T_cb_iso, freqs_cb_iso, modes_cb_iso = craig_bampton_3bay(fem_iso, n_fixed_per_bay=4)
T_cb_ortho, freqs_cb_ortho, modes_cb_ortho = craig_bampton_3bay(fem_ortho, n_fixed_per_bay=4)
T_cb_aniso, freqs_cb_aniso, modes_cb_aniso = craig_bampton_3bay(fem_aniso, n_fixed_per_bay=4)


def build_combined_dynamic_load(fem: MindlinPlateFEM, t_vec):
    """Combined eccentric tip ramp-pulse + harmonic broadband excitation exciting bending & torsion."""
    nt = len(t_vec)
    F = np.zeros((fem.n_free, nt))
    nd_le = fem.node_id(fem.nx, fem.ny)   # tip corner (x=Lx, y=Ly)
    nd_te = fem.node_id(fem.nx, 0)        # tip opposite corner (x=Lx, y=0)
    nd_mid = fem.node_id(fem.nx // 2, fem.ny // 2)

    ramp = np.clip(t_vec / 0.015, 0.0, 1.0)
    pulse = np.exp(-((t_vec - 0.035) / 0.012) ** 2)
    chirp = 0.35 * np.sin(2 * np.pi * 22.0 * t_vec) + 0.25 * np.sin(2 * np.pi * 68.0 * t_vec) + 0.15 * np.sin(2 * np.pi * 145.0 * t_vec)

    F[fem.g2f[3 * nd_le], :] = 9.0 * ramp + 6.0 * pulse + 4.0 * chirp
    F[fem.g2f[3 * nd_te], :] = 4.5 * ramp - 4.75 * pulse - 2.75 * chirp
    F[fem.g2f[3 * nd_mid], :] = 3.0 * pulse + 2.0 * np.sin(2 * np.pi * 110.0 * t_vec)
    return F


def solve_newmark_sparse(fem: MindlinPlateFEM, F, t_vec, gamma=0.5, beta=0.25):
    nt = len(t_vec)
    dt = t_vec[1] - t_vec[0]
    n = fem.n_free
    u = np.zeros((n, nt))
    v = np.zeros((n, nt))
    a = np.zeros((n, nt))

    lu_M = spla.splu(fem.M)
    a[:, 0] = lu_M.solve(F[:, 0])

    a0 = 1.0 / (beta * dt**2)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = (dt / 2.0) * (gamma / beta - 2.0)

    K_eff = (fem.K + a0 * fem.M + a1 * fem.C).tocsc()
    t0 = time.perf_counter()
    lu_Keff = spla.splu(K_eff)
    for k in range(nt - 1):
        rhs = (
            F[:, k + 1]
            + fem.M @ (a0 * u[:, k] + a2 * v[:, k] + a3 * a[:, k])
            + fem.C @ (a1 * u[:, k] + a4 * v[:, k] + a5 * a[:, k])
        )
        u_next = lu_Keff.solve(rhs)
        a_next = a0 * (u_next - u[:, k]) - a2 * v[:, k] - a3 * a[:, k]
        v_next = v[:, k] + dt * ((1.0 - gamma) * a[:, k] + gamma * a_next)
        u[:, k + 1] = u_next
        v[:, k + 1] = v_next
        a[:, k + 1] = a_next
    wall_s = time.perf_counter() - t0
    return u, v, a, wall_s


print("=== [3/6] Running Full-Order Newmark-beta Dynamic Snapshots (N=1,560 DOFs) ===")
t_vec = np.linspace(0.0, 0.35, 701)
F_iso = build_combined_dynamic_load(fem_iso, t_vec)
F_ortho = build_combined_dynamic_load(fem_ortho, t_vec)
F_aniso = build_combined_dynamic_load(fem_aniso, t_vec)

u_iso, _, _, t_fom_iso = solve_newmark_sparse(fem_iso, F_iso, t_vec)
u_ortho, _, _, t_fom_ortho = solve_newmark_sparse(fem_ortho, F_ortho, t_vec)
u_aniso, _, _, t_fom_aniso = solve_newmark_sparse(fem_aniso, F_aniso, t_vec)
print(f"  FOM Newmark Wall-clock (s): Iso={t_fom_iso:.4f}, Ortho={t_fom_ortho:.4f}, Aniso={t_fom_aniso:.4f}")


def weighted_pod(Y, W_sparse=None, max_modes=40):
    """Method of snapshots for W-orthogonal POD: C = (1/M) Y^T W Y."""
    M_snap = Y.shape[1]
    if W_sparse is None:
        WY = Y
    else:
        WY = W_sparse @ Y
    C_mat = (Y.T @ WY) / M_snap
    C_mat = 0.5 * (C_mat + C_mat.T)
    evals, evecs = la.eigh(C_mat)
    idx = np.argsort(evals)[::-1]
    evals = np.maximum(evals[idx], 0.0)
    evecs = evecs[:, idx]

    r_keep = min(max_modes, int(np.sum(evals > 1e-18 * evals[0])))
    Phi = np.zeros((Y.shape[0], r_keep))
    for i in range(r_keep):
        psi = Y @ evecs[:, i]
        if W_sparse is None:
            nrm = la.norm(psi)
        else:
            nrm = np.sqrt(max(float(psi.T @ (W_sparse @ psi)), 1e-30))
        Phi[:, i] = psi / nrm
    cum_energy = np.cumsum(evals) / np.sum(evals)
    return Phi, evals, cum_energy


# Energy-weighted POD across all 3 material classes + I, M, K comparison on Anisotropic plate
Phi_K_iso, lam_K_iso, cum_K_iso = weighted_pod(u_iso, fem_iso.K, max_modes=40)
Phi_K_ortho, lam_K_ortho, cum_K_ortho = weighted_pod(u_ortho, fem_ortho.K, max_modes=40)
Phi_K_aniso, lam_K_aniso, cum_K_aniso = weighted_pod(u_aniso, fem_aniso.K, max_modes=40)

Phi_I_aniso, lam_I_aniso, _ = weighted_pod(u_aniso, None, max_modes=40)
Phi_M_aniso, lam_M_aniso, _ = weighted_pod(u_aniso, fem_aniso.M, max_modes=40)


def solve_rom_newmark(fem: MindlinPlateFEM, V_basis, F, t_vec, gamma=0.5, beta=0.25):
    r = V_basis.shape[1]
    nt = len(t_vec)
    dt = t_vec[1] - t_vec[0]
    Mr = V_basis.T @ (fem.M @ V_basis)
    Cr = V_basis.T @ (fem.C @ V_basis)
    Kr = V_basis.T @ (fem.K @ V_basis)
    Fr = V_basis.T @ F

    a0 = 1.0 / (beta * dt**2)
    a1 = gamma / (beta * dt)
    a2 = 1.0 / (beta * dt)
    a3 = 1.0 / (2.0 * beta) - 1.0
    a4 = gamma / beta - 1.0
    a5 = (dt / 2.0) * (gamma / beta - 2.0)

    Keff_r = Kr + a0 * Mr + a1 * Cr
    lu_r, piv_r = la.lu_factor(Keff_r)

    q = np.zeros((r, nt))
    qd = np.zeros((r, nt))
    qdd = np.zeros((r, nt))
    qdd[:, 0] = la.solve(Mr, Fr[:, 0])

    # Run 5 repetitions to obtain clean microsecond-accurate online wall-clock time
    t0 = time.perf_counter()
    for _rep in range(5):
        q.fill(0.0); qd.fill(0.0)
        qdd[:, 0] = la.solve(Mr, Fr[:, 0])
        for k in range(nt - 1):
            rhs = (
                Fr[:, k + 1]
                + Mr @ (a0 * q[:, k] + a2 * qd[:, k] + a3 * qdd[:, k])
                + Cr @ (a1 * q[:, k] + a4 * qd[:, k] + a5 * qdd[:, k])
            )
            qn = la.lu_solve((lu_r, piv_r), rhs)
            qddn = a0 * (qn - q[:, k]) - a2 * qd[:, k] - a3 * qdd[:, k]
            qdn = qd[:, k] + dt * ((1.0 - gamma) * qdd[:, k] + gamma * qddn)
            q[:, k + 1] = qn
            qd[:, k + 1] = qdn
            qdd[:, k + 1] = qddn
    wall_s = (time.perf_counter() - t0) / 5.0
    u_rec = V_basis @ q
    return u_rec, wall_s


# Compare inner products (I, M, K) on unseen multi-load static + dynamic energy norm error
def energy_norm_rel_error(fem, u_true, u_approx):
    diff = u_true - u_approx
    num = np.sum(diff * (fem.K @ diff))
    den = np.sum(u_true * (fem.K @ u_true))
    return float(np.sqrt(max(num, 0.0) / max(den, 1e-30)))


r_inner_list = [2, 4, 6, 8, 10, 12, 16, 20, 25]
inner_product_comparison = []
for r in r_inner_list:
    u_r_I, _ = solve_rom_newmark(fem_aniso, Phi_I_aniso[:, :r], F_aniso, t_vec)
    u_r_M, _ = solve_rom_newmark(fem_aniso, Phi_M_aniso[:, :r], F_aniso, t_vec)
    u_r_K, _ = solve_rom_newmark(fem_aniso, Phi_K_aniso[:, :r], F_aniso, t_vec)
    u_r_mod, _ = solve_rom_newmark(fem_aniso, modes_aniso[:, :r], F_aniso, t_vec)
    inner_product_comparison.append({
        "r": r,
        "err_E_Euclidean": energy_norm_rel_error(fem_aniso, u_aniso, u_r_I),
        "err_E_Mass": energy_norm_rel_error(fem_aniso, u_aniso, u_r_M),
        "err_E_StrainEnergy": energy_norm_rel_error(fem_aniso, u_aniso, u_r_K),
        "err_E_Modal": energy_norm_rel_error(fem_aniso, u_aniso, u_r_mod),
    })


# =============================================================================
# 6. Benchmark 3: Nonlinear Cubic Membrane-Stiffening Plate & NNLS ECSW Hyper-Reduction
# =============================================================================
print("=== [4/6] Training Genuine NNLS ECSW Hyper-Reduced Model on 480 Elements ===")
# Geometrically nonlinear Duffing/von-Karman element stiffening:
# f_e(u_e) = k_e u_e + alpha_nl * (u_e^T k_e u_e) * (k_e u_e)
alpha_nl = 45.0  # Cubic geometric membrane-stiffening coefficient (1/J)


def eval_nonlinear_internal_force_fom(fem: MindlinPlateFEM, u_free):
    u_full = np.zeros(fem.ndof)
    u_full[fem.free_dofs] = u_free
    f_full = np.zeros(fem.ndof)
    for e in range(fem.ne):
        ed = fem.elem_dofs[e]
        ue = u_full[ed]
        ke_ue = fem.elem_ke[e] @ ue
        e_strain2 = float(ue.T @ ke_ue)
        fe = (1.0 + alpha_nl * e_strain2) * ke_ue
        f_full[ed] += fe
    return f_full[fem.free_dofs]


def solve_nonlinear_newton_fom(fem: MindlinPlateFEM, f_ext, u_init=None, tol=1e-8):
    u = np.zeros(fem.n_free) if u_init is None else u_init.copy()
    t0 = time.perf_counter()
    u_full = np.zeros(fem.ndof)
    for _it in range(15):
        u_full[fem.free_dofs] = u
        f_int_full = np.zeros(fem.ndof)
        rows, cols, vals = [], [], []
        for e in range(fem.ne):
            ed = fem.elem_dofs[e]
            ue = u_full[ed]
            ke = fem.elem_ke[e]
            ke_ue = ke @ ue
            s2 = float(ue.T @ ke_ue)
            fe = (1.0 + alpha_nl * s2) * ke_ue
            kt_e = (1.0 + alpha_nl * s2) * ke + 2.0 * alpha_nl * np.outer(ke_ue, ke_ue)
            f_int_full[ed] += fe
            rr, cc = np.meshgrid(ed, ed, indexing="ij")
            rows.append(rr.ravel()); cols.append(cc.ravel()); vals.append(kt_e.ravel())
        res = f_ext - f_int_full[fem.free_dofs]
        if la.norm(res) / max(la.norm(f_ext), 1e-12) < tol:
            break
        Kt = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(fem.ndof, fem.ndof))
        du = spla.spsolve(Kt[fem.free_dofs, :][:, fem.free_dofs], res)
        u += du
    return u, time.perf_counter() - t0


# Generate 12 nonlinear load-step snapshots on Anisotropic plate (tip eccentric load up to 120 N)
nd_tip_le = fem_aniso.node_id(fem_aniso.nx, fem_aniso.ny)
nd_tip_te = fem_aniso.node_id(fem_aniso.nx, 0)
f_unit_nl = np.zeros(fem_aniso.n_free)
f_unit_nl[fem_aniso.g2f[3 * nd_tip_le]] = 0.65
f_unit_nl[fem_aniso.g2f[3 * nd_tip_te]] = 0.35

load_levels = np.linspace(10.0, 120.0, 12)
nl_snaps = []
nl_times_fom = []
u_prev = None
for P_load in load_levels:
    u_nl, t_nl = solve_nonlinear_newton_fom(fem_aniso, P_load * f_unit_nl, u_init=u_prev)
    nl_snaps.append(u_nl)
    nl_times_fom.append(t_nl)
    u_prev = u_nl
Y_nl = np.column_stack(nl_snaps)
Phi_nl, _, _ = weighted_pod(np.hstack([u_aniso[:, ::25], Y_nl]), fem_aniso.K, max_modes=25)


def train_ecsw_weights(fem: MindlinPlateFEM, V_basis, snap_mat, tau_ecsw=1e-3):
    """
    Farhat et al. (2015) ECSW training:
    Build G in R^{(r * n_snap) x n_elem} where G_{(s), e} = V_e^T f_e(u^{(s)}),
    b = sum_e G_{:, e}, and solve min ||G xi - b||_2 s.t. xi >= 0 via Lawson-Hanson NNLS
    with greedy/threshold pruning so ||G xi - b||_2 <= tau_ecsw ||b||_2.
    """
    r = V_basis.shape[1]
    n_snap = snap_mat.shape[1]
    V_full = np.zeros((fem.ndof, r))
    V_full[fem.free_dofs, :] = V_basis

    G = np.zeros((r * n_snap, fem.ne))
    u_full = np.zeros(fem.ndof)
    for s in range(n_snap):
        u_full[fem.free_dofs] = snap_mat[:, s]
        for e in range(fem.ne):
            ed = fem.elem_dofs[e]
            ue = u_full[ed]
            ke_ue = fem.elem_ke[e] @ ue
            s2 = float(ue.T @ ke_ue)
            fe = (1.0 + alpha_nl * s2) * ke_ue
            G[s * r:(s + 1) * r, e] = V_full[ed, :].T @ fe

    b = np.sum(G, axis=1)
    # Sparse greedy NNLS (Orthogonal Matching Pursuit + NNLS projection, Farhat et al. 2015 Algorithm 1)
    active = []
    xi = np.zeros(fem.ne)
    res = b.copy()
    b_norm = la.norm(b)
    while la.norm(res) > tau_ecsw * b_norm and len(active) < fem.ne:
        corr = G.T @ res
        corr[active] = -np.inf
        best_e = int(np.argmax(corr))
        active.append(best_e)
        xi_sub, _ = nnls(G[:, active], b)
        # Drop any zeroed indices
        nz_mask = xi_sub > 1e-12
        active = [active[i] for i in range(len(active)) if nz_mask[i]]
        xi_sub = xi_sub[nz_mask]
        res = b - G[:, active] @ xi_sub
        if len(active) >= 60:
            break
    xi[active] = xi_sub
    rel_res = la.norm(res) / b_norm
    return np.array(active, dtype=int), xi[active], rel_res


def solve_nonlinear_rom_or_ecsw(fem: MindlinPlateFEM, V_basis, f_ext, ecsw_elems=None, ecsw_weights=None):
    r = V_basis.shape[1]
    V_full = np.zeros((fem.ndof, r))
    V_full[fem.free_dofs, :] = V_basis
    fr_ext = V_basis.T @ f_ext

    if ecsw_elems is None:
        elem_ids = np.arange(fem.ne)
        weights = np.ones(fem.ne)
    else:
        elem_ids = ecsw_elems
        weights = ecsw_weights

    # Pre-slice element basis matrices Ve = V_full[ed, :] for genuine online speed!
    Ve_list = [V_full[fem.elem_dofs[e], :] for e in elem_ids]
    ke_list = [fem.elem_ke[e] for e in elem_ids]

    q = np.zeros(r)
    t0 = time.perf_counter()
    for _rep in range(10):
        q.fill(0.0)
        for _it in range(12):
            fr_int = np.zeros(r)
            Ktr = np.zeros((r, r))
            for idx_e, w_e in enumerate(weights):
                Ve = Ve_list[idx_e]
                ke = ke_list[idx_e]
                ue = Ve @ q
                ke_ue = ke @ ue
                s2 = float(ue.T @ ke_ue)
                fe = (1.0 + alpha_nl * s2) * ke_ue
                kt_e = (1.0 + alpha_nl * s2) * ke + 2.0 * alpha_nl * np.outer(ke_ue, ke_ue)
                fr_int += w_e * (Ve.T @ fe)
                Ktr += w_e * (Ve.T @ kt_e @ Ve)
            res = fr_ext - fr_int
            if la.norm(res) / max(la.norm(fr_ext), 1e-12) < 1e-8:
                break
            q += la.solve(Ktr, res)
    wall_s = (time.perf_counter() - t0) / 10.0
    return V_basis @ q, wall_s


# Compare FOM vs POD-ROM (all 480 elements) vs ECSW-HROM across r in [6, 10, 14, 18, 24] at P = 105 N (unseen test load!)
P_test_nl = 105.0
u_fom_nl_test, t_fom_nl_test = solve_nonlinear_newton_fom(fem_aniso, P_test_nl * f_unit_nl)
ecsw_elems_12, ecsw_w_12, ecsw_train_res = train_ecsw_weights(fem_aniso, Phi_nl[:, :12], Y_nl[:, ::2], tau_ecsw=5e-4)
print(f"  ECSW trained (r=12): selected {len(ecsw_elems_12)}/{fem_aniso.ne} elements ({len(ecsw_elems_12)/fem_aniso.ne*100:.1f}%), force residual={ecsw_train_res:.3e}")

method_pareto = []
for r_m in [6, 10, 14, 18, 24]:
    # 1. MODAL nonlinear
    u_mod_nl, t_mod_nl = solve_nonlinear_rom_or_ecsw(fem_aniso, modes_aniso[:, :r_m], P_test_nl * f_unit_nl)
    # 2. CB-CMS (truncate interior fixed modes to match total r_m or use top r_m CB modes)
    V_cb_r = modes_cb_aniso[:, :min(r_m, modes_cb_aniso.shape[1])]
    # M-normalize CB modes
    u_cb_nl, t_cb_nl = solve_nonlinear_rom_or_ecsw(fem_aniso, V_cb_r, P_test_nl * f_unit_nl)
    # 3. Energy-POD (full 480-element force assembly)
    V_pod_r = Phi_nl[:, :min(r_m, Phi_nl.shape[1])]
    u_pod_nl, t_pod_nl = solve_nonlinear_rom_or_ecsw(fem_aniso, V_pod_r, P_test_nl * f_unit_nl)
    # 4. ECSW-HROM
    el_r, w_r, _ = train_ecsw_weights(fem_aniso, V_pod_r, Y_nl[:, ::2], tau_ecsw=5e-4)
    u_ecsw_nl, t_ecsw_nl = solve_nonlinear_rom_or_ecsw(fem_aniso, V_pod_r, P_test_nl * f_unit_nl, el_r, w_r)

    J_fom = float((P_test_nl * f_unit_nl).T @ u_fom_nl_test)
    method_pareto.append({
        "r": r_m,
        "err_modal_pct": la.norm(u_fom_nl_test - u_mod_nl) / la.norm(u_fom_nl_test) * 100.0,
        "err_cb_pct": la.norm(u_fom_nl_test - u_cb_nl) / la.norm(u_fom_nl_test) * 100.0,
        "err_pod_pct": la.norm(u_fom_nl_test - u_pod_nl) / la.norm(u_fom_nl_test) * 100.0,
        "err_ecsw_pct": la.norm(u_fom_nl_test - u_ecsw_nl) / la.norm(u_fom_nl_test) * 100.0,
        "err_J_pod_pct": abs(J_fom - float((P_test_nl * f_unit_nl).T @ u_pod_nl)) / J_fom * 100.0,
        "err_J_ecsw_pct": abs(J_fom - float((P_test_nl * f_unit_nl).T @ u_ecsw_nl)) / J_fom * 100.0,
        "speedup_modal": t_fom_nl_test / t_mod_nl,
        "speedup_cb": t_fom_nl_test / t_cb_nl,
        "speedup_pod": t_fom_nl_test / t_pod_nl,
        "speedup_ecsw": t_fom_nl_test / t_ecsw_nl,
        "ecsw_elements": len(el_r),
    })


# Nonlinear load-deflection curve (FOM vs ECSW-HROM r=12)
P_curve = np.linspace(0.0, 120.0, 13)
w_fom_curve, w_lin_curve, w_ecsw_curve = [0.0], [0.0], [0.0]
u_lin_unit = spla.spsolve(fem_aniso.K, f_unit_nl)
for P_val in P_curve[1:]:
    u_f, _ = solve_nonlinear_newton_fom(fem_aniso, P_val * f_unit_nl)
    u_h, _ = solve_nonlinear_rom_or_ecsw(fem_aniso, Phi_nl[:, :12], P_val * f_unit_nl, ecsw_elems_12, ecsw_w_12)
    w_fom_curve.append(u_f[fem_aniso.g2f[3 * nd_tip_le]] * 1e3)
    w_ecsw_curve.append(u_h[fem_aniso.g2f[3 * nd_tip_le]] * 1e3)
    w_lin_curve.append((P_val * u_lin_unit[fem_aniso.g2f[3 * nd_tip_le]]) * 1e3)


# =============================================================================
# 7. Parametric Ply-Angle Sweep theta in [0, 90] deg & Adaptive Trust-Region POD Optimization
# =============================================================================
print("=== [5/6] Running Ply-Orientation Sweep & Adaptive Trust-Region POD Optimization ===")
theta_grid = np.linspace(0.0, 90.0, 19)
ply_sweep_results = []
f_tip_pure_bending = np.zeros(fem_aniso.n_free)
for iy in range(fem_aniso.nny):
    nd = fem_aniso.node_id(fem_aniso.nx, iy)
    wt = 0.5 if iy in (0, fem_aniso.ny) else 1.0
    f_tip_pure_bending[fem_aniso.g2f[3 * nd]] = wt * (200.0 / fem_aniso.ny)

for th in theta_grid:
    stack = [th, -th, 0.5 * th, -0.5 * th, -0.5 * th, 0.5 * th, -th, th]
    # Use unbalanced/symmetric [th, th, -th/2, 0]s so D16 is strongly non-zero across (0, 90)!
    stack_bt = [th, th, -45.0, 0.0, 0.0, -45.0, th, th]
    lam_th = compute_laminate_stiffnesses(stack_bt, t_plies_nom, mat_cfrp)
    fem_th = MindlinPlateFEM(Lx, Ly, 24, 8, lam_th, bc_type="cantilever")
    fr_th, _ = fem_th.compute_modes(n_modes=6)

    # Pure transverse uniform tip line load -> measure induced tip twist angle!
    f_th = np.zeros(fem_th.n_free)
    for iy in range(fem_th.nny):
        nd = fem_th.node_id(fem_th.nx, iy)
        wt = 0.5 if iy in (0, fem_th.ny) else 1.0
        f_th[fem_th.g2f[3 * nd]] = wt * (200.0 / fem_th.ny)
    u_st = spla.spsolve(fem_th.K, f_th)
    w_le = u_st[fem_th.g2f[3 * fem_th.node_id(fem_th.nx, fem_th.ny)]]
    w_te = u_st[fem_th.g2f[3 * fem_th.node_id(fem_th.nx, 0)]]
    w_avg = 0.5 * (w_le + w_te)
    twist_ratio = abs(w_le - w_te) / max(abs(w_avg), 1e-12)
    d16_norm = abs(lam_th["D"][0, 2]) / np.sqrt(lam_th["D"][0, 0] * lam_th["D"][1, 1])
    ply_sweep_results.append({
        "theta_deg": float(th),
        "f1_hz": float(fr_th[0]),
        "f2_hz": float(fr_th[1]),
        "d16_norm": float(d16_norm),
        "tip_twist_ratio": float(twist_ratio),
    })


# Adaptive Trust-Region POD-ROM Optimization of 4-Bay Laminate Thickness Distribution
# Design variables: h_b in [4.0, 13.0] mm for b = 1..4 spanwise bays (each 10 elements along x),
# minimizing static tip compliance J(h) = f^T u(h) subject to:
#   sum_b h_b <= 4 * 8.0 mm (constant total structural mass M <= M0)
#   f_1(h) >= f_1(h_0) (non-decreasing fundamental bending-torsion frequency)
def build_4bay_fem(h_bays):
    elem_lams = []
    for iy in range(ny_p):
        for ix in range(nx_p):
            bay = min(ix // 10, 3)
            hb = h_bays[bay]
            lam_b = compute_laminate_stiffnesses(
                [45.0, -45.0, 30.0, -30.0, -30.0, 30.0, -45.0, 45.0],
                [hb / 8.0] * 8, mat_cfrp
            )
            elem_lams.append(lam_b)
    return MindlinPlateFEM(Lx, Ly, nx_p, ny_p, elem_lams, bc_type="cantilever")


# Precompute affine bay unit matrices: since D_b scales as h_b^3 and As_b, I0_b scale as h_b!
K_bend_bay, K_shear_bay, M_trans_bay, M_rot_bay = [], [], [], []
h_ref = 0.008
lam_ref = lam_aniso
for bay_id in range(4):
    rows_b, cols_b, kb_v, ks_v, mt_v, mr_v = [], [], [], [], [], []
    dx_p, dy_p = Lx / nx_p, Ly / ny_p
    gp = [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)]
    for iy in range(ny_p):
        for ix in range(bay_id * 10, (bay_id + 1) * 10):
            nodes = [
                fem_aniso.node_id(ix, iy), fem_aniso.node_id(ix + 1, iy),
                fem_aniso.node_id(ix + 1, iy + 1), fem_aniso.node_id(ix, iy + 1)
            ]
            ed = np.array([d for nd in nodes for d in (3 * nd, 3 * nd + 1, 3 * nd + 2)], dtype=int)
            kb_e = np.zeros((12, 12))
            mt_e = np.zeros((12, 12))
            mr_e = np.zeros((12, 12))
            for xi in gp:
                for eta in gp:
                    N, dN_dx, dN_dy, detJ = MindlinPlateFEM._shape_q4(xi, eta, dx_p, dy_p)
                    Bb = np.zeros((3, 12))
                    Nt = np.zeros((1, 12))
                    Nr = np.zeros((2, 12))
                    for a in range(4):
                        c = 3 * a
                        Bb[0, c + 1] = dN_dx[a]; Bb[1, c + 2] = dN_dy[a]
                        Bb[2, c + 1] = dN_dy[a]; Bb[2, c + 2] = dN_dx[a]
                        Nt[0, c] = N[a]
                        Nr[0, c + 1] = N[a]; Nr[1, c + 2] = N[a]
                    kb_e += (Bb.T @ lam_ref["D"] @ Bb) * detJ
                    mt_e += (Nt.T @ Nt) * (lam_ref["I0"] * detJ)
                    mr_e += (Nr.T @ Nr) * (lam_ref["I2"] * detJ)
            N0, dN_dx0, dN_dy0, detJ0 = MindlinPlateFEM._shape_q4(0.0, 0.0, dx_p, dy_p)
            Bs = np.zeros((2, 12))
            for a in range(4):
                c = 3 * a
                Bs[0, c] = dN_dy0[a]; Bs[0, c + 2] = N0[a]
                Bs[1, c] = dN_dx0[a]; Bs[1, c + 1] = N0[a]
            ks_e = (Bs.T @ lam_ref["As"] @ Bs) * (4.0 * detJ0)

            rr, cc = np.meshgrid(ed, ed, indexing="ij")
            rows_b.append(rr.ravel()); cols_b.append(cc.ravel())
            kb_v.append(kb_e.ravel()); ks_v.append(ks_e.ravel())
            mt_v.append(mt_e.ravel()); mr_v.append(mr_e.ravel())

    r_cat, c_cat = np.concatenate(rows_b), np.concatenate(cols_b)
    fd = fem_aniso.free_dofs
    K_bend_bay.append(sp.csc_matrix((np.concatenate(kb_v), (r_cat, c_cat)), shape=(fem_aniso.ndof, fem_aniso.ndof))[fd, :][:, fd])
    K_shear_bay.append(sp.csc_matrix((np.concatenate(ks_v), (r_cat, c_cat)), shape=(fem_aniso.ndof, fem_aniso.ndof))[fd, :][:, fd])
    M_trans_bay.append(sp.csc_matrix((np.concatenate(mt_v), (r_cat, c_cat)), shape=(fem_aniso.ndof, fem_aniso.ndof))[fd, :][:, fd])
    M_rot_bay.append(sp.csc_matrix((np.concatenate(mr_v), (r_cat, c_cat)), shape=(fem_aniso.ndof, fem_aniso.ndof))[fd, :][:, fd])


def assemble_affine_4bay(h_vec):
    K_tot = sp.csc_matrix((fem_aniso.n_free, fem_aniso.n_free))
    M_tot = sp.csc_matrix((fem_aniso.n_free, fem_aniso.n_free))
    for b in range(4):
        rat = h_vec[b] / h_ref
        K_tot = K_tot + (rat**3) * K_bend_bay[b] + rat * K_shear_bay[b]
        M_tot = M_tot + rat * M_trans_bay[b] + (rat**3) * M_rot_bay[b]
    return K_tot.tocsc(), M_tot.tocsc()


f_opt_load = 500.0 * f_unit_nl
h0_vec = np.array([0.008, 0.008, 0.008, 0.008])
K0_opt, M0_opt = assemble_affine_4bay(h0_vec)
u0_opt = spla.spsolve(K0_opt, f_opt_load)
J0_opt = float(f_opt_load.T @ u0_opt)
ev0_opt, _ = spla.eigsh(K0_opt, k=2, M=M0_opt, sigma=0.0, which="LM")
f1_0_opt = float(np.sqrt(np.min(ev0_opt)) / (2 * np.pi))

# Initial snapshot pool: uniform baseline + 4 Latin-hypercube perturbations -> r = 5 basis!
init_designs = [
    h0_vec,
    np.array([0.010, 0.009, 0.007, 0.006]),
    np.array([0.011, 0.008, 0.007, 0.006]),
    np.array([0.009, 0.009, 0.008, 0.006]),
]
snap_pool = []
for hd in init_designs:
    Kd, Md = assemble_affine_4bay(hd)
    snap_pool.append(spla.spsolve(Kd, f_opt_load))
    _, evd = spla.eigsh(Kd, k=2, M=Md, sigma=0.0, which="LM")
    snap_pool.append(evd[:, 0])

V_opt, _, _ = weighted_pod(np.column_stack(snap_pool), K0_opt, max_modes=8)

# Run genuine Trust-Region Projected Gradient / Sequential Quadratic ROM loop with residual check eta_k
h_curr = h0_vec.copy()
delta_tr = 0.0015  # 1.5 mm trust-region radius
tau_enrich = 2.5e-3
opt_history = []
fom_solves_count = len(init_designs)

for it in range(13):
    K_ex, M_ex = assemble_affine_4bay(h_curr)
    # Project affine operators onto current V_opt
    Kr_curr = V_opt.T @ (K_ex @ V_opt)
    Mr_curr = V_opt.T @ (M_ex @ V_opt)
    fr_curr = V_opt.T @ f_opt_load
    qr_curr = la.solve(Kr_curr, fr_curr)
    ur_curr = V_opt @ qr_curr
    J_rom = float(fr_curr.T @ qr_curr)
    res_vec = K_ex @ ur_curr - f_opt_load
    eta_res = float(la.norm(res_vec) / la.norm(f_opt_load))

    enriched = False
    if eta_res > tau_enrich:
        u_true_it = spla.spsolve(K_ex, f_opt_load)
        _, ev_it = spla.eigsh(K_ex, k=2, M=M_ex, sigma=0.0, which="LM")
        snap_pool.append(u_true_it)
        snap_pool.append(ev_it[:, 0])
        V_opt, _, _ = weighted_pod(np.column_stack(snap_pool), K0_opt, max_modes=min(14, len(snap_pool)))
        fom_solves_count += 1
        enriched = True
        Kr_curr = V_opt.T @ (K_ex @ V_opt)
        fr_curr = V_opt.T @ f_opt_load
        qr_curr = la.solve(Kr_curr, fr_curr)
        ur_curr = V_opt @ qr_curr
        J_rom = float(fr_curr.T @ qr_curr)
        eta_res = float(la.norm(K_ex @ ur_curr - f_opt_load) / la.norm(f_opt_load))

    # Exact FOM audit for logging accuracy (not used by ROM step unless enriched!)
    u_fom_audit = spla.spsolve(K_ex, f_opt_load)
    J_fom_audit = float(f_opt_load.T @ u_fom_audit)
    ev_fom_a, _ = spla.eigsh(K_ex, k=2, M=M_ex, sigma=0.0, which="LM")
    f1_audit = float(np.sqrt(np.min(ev_fom_a)) / (2 * np.pi))

    opt_history.append({
        "iter": it,
        "h_mm": [round(x * 1e3, 3) for x in h_curr],
        "J_rom_norm": J_rom / J0_opt,
        "J_fom_norm": J_fom_audit / J0_opt,
        "mass_norm": float(np.sum(h_curr) / np.sum(h0_vec)),
        "f1_hz": f1_audit,
        "eta_res": eta_res,
        "enriched": enriched,
        "basis_dim": V_opt.shape[1],
    })

    if it == 12:
        break

    # Precompute reduced bay matrices on V_opt for ultra-fast trust-region subproblem!
    Kb_r = [V_opt.T @ (K_bend_bay[b] @ V_opt) for b in range(4)]
    Ks_r = [V_opt.T @ (K_shear_bay[b] @ V_opt) for b in range(4)]
    Mt_r = [V_opt.T @ (M_trans_bay[b] @ V_opt) for b in range(4)]
    Mr_r = [V_opt.T @ (M_rot_bay[b] @ V_opt) for b in range(4)]
    fr_sub = V_opt.T @ f_opt_load

    def rom_obj(h_trial):
        Kr_t = sum((h_trial[b] / h_ref) ** 3 * Kb_r[b] + (h_trial[b] / h_ref) * Ks_r[b] for b in range(4))
        qt = la.solve(Kr_t, fr_sub)
        return float(fr_sub.T @ qt) / J0_opt

    def rom_f1_con(h_trial):
        Kr_t = sum((h_trial[b] / h_ref) ** 3 * Kb_r[b] + (h_trial[b] / h_ref) * Ks_r[b] for b in range(4))
        Mr_t = sum((h_trial[b] / h_ref) * Mt_r[b] + (h_trial[b] / h_ref) ** 3 * Mr_r[b] for b in range(4))
        ev_t = la.eigvalsh(Kr_t, Mr_t)
        f1_t = np.sqrt(max(ev_t[0], 1e-8)) / (2 * np.pi)
        return f1_t - f1_0_opt

    bounds_tr = [
        (max(0.0040, h_curr[b] - delta_tr), min(0.0135, h_curr[b] + delta_tr))
        for b in range(4)
    ]
    res_sub = minimize(
        rom_obj,
        h_curr,
        method="SLSQP",
        bounds=bounds_tr,
        constraints=[
            {"type": "ineq", "fun": lambda h: float(np.sum(h0_vec) - np.sum(h))},
            {"type": "ineq", "fun": rom_f1_con},
        ],
        options={"ftol": 1e-9, "maxiter": 40},
    )
    h_curr = res_sub.x

print(f"  Optimization complete: J/J0 = {opt_history[-1]['J_fom_norm']:.4f} ({(1-opt_history[-1]['J_fom_norm'])*100:.2f}% compliance reduction!), f1 = {opt_history[-1]['f1_hz']:.2f} Hz (vs {f1_0_opt:.2f} Hz), h_opt = {opt_history[-1]['h_mm']} mm, FOM solves = {fom_solves_count}")


# =============================================================================
# 8. Modal Assurance Criterion (MAC) in Mass-Weighted Metric
# =============================================================================
def compute_mass_mac(fem: MindlinPlateFEM, U1, U2, n_m=6):
    mac = np.zeros((n_m, n_m))
    for i in range(n_m):
        u1 = U1[:, i]
        n1 = float(u1.T @ (fem.M @ u1))
        for j in range(n_m):
            u2 = U2[:, j]
            n2 = float(u2.T @ (fem.M @ u2))
            num = float(u1.T @ (fem.M @ u2)) ** 2
            mac[i, j] = num / max(n1 * n2, 1e-30)
    return mac


mac_iso = compute_mass_mac(fem_iso, modes_iso, Phi_K_iso, n_m=6)
mac_ortho = compute_mass_mac(fem_ortho, modes_ortho, Phi_K_ortho, n_m=6)
mac_aniso = compute_mass_mac(fem_aniso, modes_aniso, Phi_K_aniso, n_m=6)
mac_cb_aniso = compute_mass_mac(fem_aniso, modes_aniso, modes_cb_aniso, n_m=6)


# =============================================================================
# 9. Save Complete Traceable CSV & JSON Datasets
# =============================================================================
summary_data = {
    "navier_benchmark": navier_convergence,
    "panel_geometry": {"Lx_m": Lx, "Ly_m": Ly, "h_m": h_pan, "mesh": f"{nx_p}x{ny_p}", "ne": fem_aniso.ne, "n_free": fem_aniso.n_free},
    "effective_moduli": {"iso": eff_iso, "ortho": eff_ortho, "aniso": eff_aniso},
    "D_aniso_Nm": lam_aniso["D"].tolist(),
    "D16_norm_aniso": float(abs(lam_aniso["D"][0, 2]) / np.sqrt(lam_aniso["D"][0, 0] * lam_aniso["D"][1, 1])),
    "fom_natural_freqs_hz": {
        "iso": freqs_iso[:8].tolist(),
        "ortho": freqs_ortho[:8].tolist(),
        "aniso": freqs_aniso[:8].tolist(),
    },
    "cb_natural_freqs_hz": {
        "iso": freqs_cb_iso[:8].tolist(),
        "ortho": freqs_cb_ortho[:8].tolist(),
        "aniso": freqs_cb_aniso[:8].tolist(),
    },
    "inner_product_comparison": inner_product_comparison,
    "method_pareto": method_pareto,
    "ply_sweep": ply_sweep_results,
    "optimization_history": opt_history,
    "fom_solves_opt": fom_solves_count,
    "f1_baseline_hz": f1_0_opt,
}
with open(os.path.join(DATA_DIR, "ms04_complete_results.json"), "w", encoding="utf-8") as jf:
    json.dump(summary_data, jf, indent=2)

with open(os.path.join(DATA_DIR, "method_pareto_benchmark.csv"), "w", newline="", encoding="utf-8") as cf:
    w = csv.DictWriter(cf, fieldnames=list(method_pareto[0].keys()))
    w.writeheader(); w.writerows(method_pareto)

with open(os.path.join(DATA_DIR, "optimization_history.csv"), "w", newline="", encoding="utf-8") as cf:
    w = csv.DictWriter(cf, fieldnames=list(opt_history[0].keys()))
    w.writeheader(); w.writerows(opt_history)


# =============================================================================
# 10. Generate 7 Publication-Quality Figures (600 DPI PNG + Vector PDF)
# =============================================================================
print("=== [6/6] Generating 7 Publication-Quality Vector & 600-DPI Figures ===")

# --- FIGURE 1: Plate Substructure Geometry & Adaptive Trust-Region ROM Workflow ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.85), gridspec_kw={"width_ratios": [1.05, 1.15]})

# Panel (a): Cantilever 3-bay / 4-bay laminated plate schematic
ax1.set_xlim(-0.14, 1.18)
ax1.set_ylim(-0.18, 0.52)
ax1.axis("off")
ax1.set_title("(a) Cantilever Laminate & Substructure Mesh", fontsize=9.5, fontweight="bold", pad=6)

# Clamped wall hatching
ax1.add_patch(Rectangle((-0.07, 0.02), 0.07, 0.30, facecolor="#D5D8DC", edgecolor="black", lw=1.0, hatch="///"))
# Plate outline divided into 3 CB bays
bay_colors = ["#EBF5FB", "#E8F8F5", "#FEF9E7"]
bay_x = [0.0, 0.35, 0.70, 1.00]
for b_i in range(3):
    ax1.add_patch(Rectangle((bay_x[b_i], 0.05), bay_x[b_i + 1] - bay_x[b_i], 0.24,
                            facecolor=bay_colors[b_i], edgecolor="#1B2631", lw=1.0))
    ax1.text(0.5 * (bay_x[b_i] + bay_x[b_i + 1]), 0.17, f"Bay {b_i+1}\n($\\Omega_{b_i+1}$)",
             ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1B2631")

# Subtle mesh lines
for xm in np.linspace(0.0, 1.0, 11):
    ax1.plot([xm, xm], [0.05, 0.29], color="#7F8C8D", lw=0.35, alpha=0.55)
for ym in np.linspace(0.05, 0.29, 5):
    ax1.plot([0.0, 1.0], [ym, ym], color="#7F8C8D", lw=0.35, alpha=0.55)

# Interface master nodes
for xm in [0.35, 0.70, 1.00]:
    for ym in [0.05, 0.17, 0.29]:
        ax1.plot(xm, ym, "o", color=PALETTE["red"], ms=3.8, zorder=5)

# Coordinate axes & dimensions
ax1.annotate("", xy=(0.24, -0.05), xytext=(0.0, -0.05), arrowprops=dict(arrowstyle="->", lw=1.0, color="black"))
ax1.text(0.26, -0.05, "$x$ ($L_x = 1.0\\,\\mathrm{m}$)", fontsize=7.5, va="center")
ax1.annotate("", xy=(-0.10, 0.29), xytext=(-0.10, 0.05), arrowprops=dict(arrowstyle="<->", lw=0.9, color="black"))
ax1.text(-0.12, 0.17, "$L_y$", fontsize=7.5, ha="right", va="center")

# Tip eccentric excitation arrows
ax1.annotate("$F_{\\mathrm{LE}}(t)$", xy=(1.00, 0.29), xytext=(1.03, 0.43),
             fontsize=7.5, color=PALETTE["blue"], fontweight="bold",
             arrowprops=dict(arrowstyle="->", lw=1.2, color=PALETTE["blue"]))
ax1.annotate("$F_{\\mathrm{TE}}(t)$", xy=(1.00, 0.05), xytext=(1.03, -0.11),
             fontsize=7.5, color=PALETTE["purple"], fontweight="bold",
             arrowprops=dict(arrowstyle="->", lw=1.2, color=PALETTE["purple"]))
ax1.text(0.50, 0.37, "8-ply CFRP $[+45/-45/+30/-30]_s$ ($D_{16}, D_{26} \\neq 0$)",
         ha="center", fontsize=7.3, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ABB2B9", lw=0.6))

# Panel (b): Adaptive Trust-Region ROM Workflow (replacing missing Figure ??)
ax2.set_xlim(0.0, 1.02)
ax2.set_ylim(-0.04, 0.98)
ax2.axis("off")
ax2.set_title("(b) Adaptive Trust-Region POD/ECSW Loop", fontsize=9.5, fontweight="bold", pad=6)

boxes = [
    (0.47, 0.88, 0.86, 0.135, "1. Initial Q4-FSDT Snapshots $\\mathbf{Y}$ & $\\mathbf{K}_{\\mathrm{ref}}$-POD Basis $\\mathbf{V}_0$", "#EBF5FB"),
    (0.47, 0.66, 0.86, 0.135, "2. Affine / ECSW Projection: $\\tilde{\\mathbf{K}}(\\mathbf{h})\\mathbf{q} = \\tilde{\\mathbf{f}}$, $(\\tilde{\\mathbf{K}} - \\omega^2\\tilde{\\mathbf{M}})\\boldsymbol{\\eta}=\\mathbf{0}$", "#E8F8F5"),
    (0.47, 0.44, 0.86, 0.135, "3. Trust-Region SLSQP Step ($\\|\\Delta\\mathbf{h}\\|_\\infty \\leq \\Delta_k$, $M\\leq M_0$, $f_1\\geq f_{1,0}$)", "#FEF9E7"),
    (0.47, 0.22, 0.86, 0.135, "4. Residual Indicator $\\eta_k = \\|\\mathbf{K}(\\mathbf{h}_k)\\mathbf{V}\\mathbf{q}_k - \\mathbf{f}\\|_2 / \\|\\mathbf{f}\\|_2$", "#FDEDEC"),
    (0.47, 0.03, 0.64, 0.105, "5. Converged Optimal Laminate $\\mathbf{h}^*$", "#EAFAF1"),
]
for cx, cy, bw, bh, txt, fc in boxes:
    ax2.add_patch(FancyBboxPatch((cx - bw / 2, cy - bh / 2), bw, bh,
                                 boxstyle="round,pad=0.015", facecolor=fc, edgecolor="#2C3E50", lw=0.85))
    ax2.text(cx, cy, txt, ha="center", va="center", fontsize=6.8)

for y_top, y_bot in [(0.81, 0.73), (0.59, 0.51), (0.37, 0.29), (0.15, 0.085)]:
    ax2.annotate("", xy=(0.47, y_bot), xytext=(0.47, y_top),
                 arrowprops=dict(arrowstyle="->", lw=0.95, color="#2C3E50"))

# Enrichment feedback loop on right
ax2.plot([0.90, 0.965, 0.965, 0.90], [0.22, 0.22, 0.66, 0.66], color=PALETTE["red"], lw=1.0)
ax2.annotate("", xy=(0.90, 0.66), xytext=(0.94, 0.66),
             arrowprops=dict(arrowstyle="->", lw=1.0, color=PALETTE["red"]))
ax2.text(0.965, 0.44, "$\\eta_k > \\tau$", rotation=90, ha="center", va="center",
         fontsize=6.6, color=PALETTE["red"], fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=PALETTE["red"], lw=0.5))

plt.tight_layout(pad=0.5)
save_pub_fig(fig, os.path.join(FIG_NEW, "fig01_rom_workflow_and_plate_geometry"))


# --- FIGURE 2: Navier Analytical Convergence & Effective Laminate Stiffness ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.85))

nx_vals = [r["nx"] for r in navier_convergence]
err_w_vals = [r["err_w_pct"] for r in navier_convergence]
err_om_vals = [r["err_om_pct"] for r in navier_convergence]

ax1.loglog(nx_vals, err_w_vals, "o-", color=PALETTE["blue"], lw=1.7, ms=5, label="Center deflection $\\bar{w}$ error")
ax1.loglog(nx_vals, err_om_vals, "s--", color=PALETTE["red"], lw=1.7, ms=5, label="Fundamental $\\bar{\\omega}_{11}$ error")
ref_h2 = [err_w_vals[0] * (nx_vals[0] / x) ** 2 for x in nx_vals]
ax1.loglog(nx_vals, ref_h2, ":", color="#566573", lw=1.2, label="$\\mathcal{O}(h^2)$ slope")
ax1.set_xlabel("Mesh Divisions per Side ($n_x = n_y$)")
ax1.set_ylabel("Relative Error vs. Navier Exact (%)")
ax1.set_title("(a) SSSS Plate Verification ($[0/90]_s$)", fontsize=9.5, fontweight="bold")
ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax1.set_xticks(nx_vals)
ax1.set_xticklabels([f"${n}$" for n in nx_vals])
ax1.legend(loc="upper right", fontsize=7.5)

classes = ["Isotropic\n(Al 7075-T6)", "Orthotropic\n($[0/90]_{2s}$)", "Anisotropic\n($[\\pm 45/\\pm 30]_s$)"]
x_pos = np.arange(len(classes))
w_bar = 0.25
Ex_list = [eff_iso["Ex_GPa"], eff_ortho["Ex_GPa"], eff_aniso["Ex_GPa"]]
Ey_list = [eff_iso["Ey_GPa"], eff_ortho["Ey_GPa"], eff_aniso["Ey_GPa"]]
Gxy_list = [eff_iso["Gxy_GPa"], eff_ortho["Gxy_GPa"], eff_aniso["Gxy_GPa"]]

ax2.bar(x_pos - w_bar, Ex_list, width=w_bar, color=PALETTE["blue"], edgecolor="black", lw=0.5, label="$E_x$ (GPa)")
ax2.bar(x_pos, Ey_list, width=w_bar, color=PALETTE["green"], edgecolor="black", lw=0.5, label="$E_y$ (GPa)")
ax2.bar(x_pos + w_bar, Gxy_list, width=w_bar, color=PALETTE["orange"], edgecolor="black", lw=0.5, label="$G_{xy}$ (GPa)")
ax2.annotate(f"$|D_{{16}}|/\\sqrt{{D_{{11}}D_{{22}}}} = {summary_data['D16_norm_aniso']:.2f}$",
             xy=(2.0, Ex_list[2] + 2), xytext=(1.22, 54),
             fontsize=7.1, color=PALETTE["red"], fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=PALETTE["red"], lw=0.5),
             arrowprops=dict(arrowstyle="->", lw=0.9, color=PALETTE["red"]))
ax2.set_xticks(x_pos)
ax2.set_xticklabels(classes, fontsize=8.0)
ax2.set_ylabel("Effective Engineering Modulus (GPa)")
ax2.set_ylim(0, 96)
ax2.set_title("(b) Exact CLT Engineering Moduli", fontsize=9.5, fontweight="bold")
ax2.legend(loc="upper left", ncol=3, fontsize=6.8, columnspacing=0.6, handletextpad=0.3)

plt.tight_layout(pad=0.6)
save_pub_fig(fig, os.path.join(FIG_REGEN, "fig02_navier_convergence_and_stiffness"))


# --- FIGURE 3: POD Eigenvalue Spectrum & Inner-Product Norm Sensitivity ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.85))

m_idx = np.arange(1, 26)
ax1.semilogy(m_idx, lam_K_iso[:25] / lam_K_iso[0], "o-", color=PALETTE["blue"], ms=3.8, label="Isotropic (Al 7075-T6)")
ax1.semilogy(m_idx, lam_K_ortho[:25] / lam_K_ortho[0], "s--", color=PALETTE["green"], ms=3.8, label="Orthotropic ($[0/90]_{2s}$)")
ax1.semilogy(m_idx, lam_K_aniso[:25] / lam_K_aniso[0], "^-.", color=PALETTE["red"], ms=4.0, label="Anisotropic ($[\\pm 45/\\pm 30]_s$)")
ax1.axhline(1e-6, color="black", ls=":", lw=0.9, label="$10^{-6}$ truncation floor")
ax1.set_xlabel("POD Mode Index $i$")
ax1.set_ylabel("Normalized Eigenvalue $\\lambda_i / \\lambda_1$")
ax1.set_title("(a) $\\mathbf{K}_{\\mathrm{ref}}$-Weighted POD Spectrum", fontsize=9.5, fontweight="bold")
ax1.legend(loc="upper right", fontsize=7.4)

rs = [d["r"] for d in inner_product_comparison]
ax2.semilogy(rs, [d["err_E_Modal"] * 100 for d in inner_product_comparison], "d:", color="#566573", ms=4.2, label="Modal Truncation")
ax2.semilogy(rs, [d["err_E_Euclidean"] * 100 for d in inner_product_comparison], "o--", color=PALETTE["orange"], ms=4.0, label="Euclidean POD ($\\mathbf{W}=\\mathbf{I}$)")
ax2.semilogy(rs, [d["err_E_Mass"] * 100 for d in inner_product_comparison], "s-.", color=PALETTE["blue"], ms=4.0, label="Mass POD ($\\mathbf{W}=\\mathbf{M}$)")
ax2.semilogy(rs, [d["err_E_StrainEnergy"] * 100 for d in inner_product_comparison], "^-", color=PALETTE["red"], ms=4.2, label="Energy POD ($\\mathbf{W}=\\mathbf{K}_{\\mathrm{ref}}$)")
ax2.set_xlabel("Retained Basis Dimension $r$")
ax2.set_ylabel("Relative Strain-Energy Error (%)")
ax2.set_title("(b) Anisotropic Norm Sensitivity", fontsize=9.5, fontweight="bold")
ax2.legend(loc="upper right", fontsize=7.3)

plt.tight_layout(pad=0.6)
save_pub_fig(fig, os.path.join(FIG_REGEN, "fig03_pod_spectrum_and_inner_products"))


# --- FIGURE 4: Mass-Weighted MAC Correlation Matrices Across Material Classes ---
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.50), gridspec_kw={"wspace": 0.28})
mac_list = [
    (mac_iso, "(a) Isotropic"),
    (mac_ortho, "(b) Orthotropic $[0/90]_{2s}$"),
    (mac_aniso, "(c) Anisotropic $[\\pm 45/\\pm 30]_s$"),
]
for ax, (mac_m, ttl) in zip(axes, mac_list):
    im = ax.imshow(mac_m, cmap="Blues", vmin=0.0, vmax=1.0, origin="lower")
    ax.set_title(ttl, fontsize=8.7, fontweight="bold", pad=5)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"$\\psi_{i+1}$" for i in range(6)], fontsize=7.4)
    ax.set_yticks(range(6))
    ax.set_yticklabels([f"$\\phi_{i+1}$" for i in range(6)], fontsize=7.4)
    ax.set_xlabel("Energy-POD Mode", fontsize=7.9)
    if ax is axes[0]:
        ax.set_ylabel("FOM Eigenmode", fontsize=7.9)
    ax.grid(False)
    for i in range(6):
        for j in range(6):
            val = mac_m[i, j]
            if val >= 0.05:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=6.0, color="white" if val > 0.52 else "black")

cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.84, pad=0.025)
cbar.ax.tick_params(labelsize=7.4)
cbar.set_label("$\\mathrm{MAC}_{\\mathbf{M}}(\\boldsymbol{\\phi}_i, \\boldsymbol{\\psi}_j)$", fontsize=7.9)
save_pub_fig(fig, os.path.join(FIG_REGEN, "fig04_mac_matrices_and_bend_twist"))


# --- FIGURE 5: Transient Coupled Bend-Twist Response & Nonlinear ECSW Mesh Sampling ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.90))

u_rom8, _ = solve_rom_newmark(fem_aniso, Phi_K_aniso[:, :8], F_aniso, t_vec)
w_le_fom = u_aniso[fem_aniso.g2f[3 * nd_tip_le], :] * 1e3
w_te_fom = u_aniso[fem_aniso.g2f[3 * nd_tip_te], :] * 1e3
w_le_rom = u_rom8[fem_aniso.g2f[3 * nd_tip_le], :] * 1e3
twist_fom_deg = np.degrees((w_le_fom - w_te_fom) * 1e-3 / Ly)
twist_rom_deg = np.degrees((u_rom8[fem_aniso.g2f[3 * nd_tip_le], :] - u_rom8[fem_aniso.g2f[3 * nd_tip_te], :]) / Ly)

ax1.plot(t_vec, w_le_fom, "-", color=PALETTE["blue"], lw=1.6, label="FOM $w_{\\mathrm{LE}}$ ($N=1560$)")
ax1.plot(t_vec[::6], w_le_rom[::6], "o", color=PALETTE["red"], ms=3.2, label="POD $w_{\\mathrm{LE}}$ ($r=8$)")
ax1_t = ax1.twinx()
ax1_t.plot(t_vec, twist_fom_deg, "--", color=PALETTE["green"], lw=1.3, label="FOM Tip Twist $\\vartheta_{\\mathrm{tip}}$")
ax1_t.grid(False)
ax1.set_xlabel("Time $t$ (s)")
ax1.set_ylabel("Tip Deflection $w_{\\mathrm{LE}}(t)$ (mm)", color=PALETTE["blue"])
ax1_t.set_ylabel("Induced Tip Twist (deg)", color=PALETTE["green"])
ax1.set_title("(a) Coupled Bend–Twist Transient", fontsize=9.4, fontweight="bold")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1_t.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=7.0)

ax2.plot(P_curve, w_lin_curve, ":", color="#566573", lw=1.4, label="Linear FSDT")
ax2.plot(P_curve, w_fom_curve, "-", color=PALETTE["blue"], lw=1.8, label="Nonlinear FOM (480 elem)")
ax2.plot(P_curve, w_ecsw_curve, "s--", color=PALETTE["red"], ms=4.0, lw=1.3,
         label=f"ECSW-HROM ($r=12$, $|\\mathcal{{E}}|={len(ecsw_elems_12)}$)")
ax2.set_xlabel("Applied Eccentric Tip Load $P$ (N)")
ax2.set_ylabel("Tip Corner Deflection $w_{\\mathrm{LE}}$ (mm)")
ax2.set_ylim(-4, 128)
ax2.set_title("(b) Nonlinear Stiffening & ECSW", fontsize=9.4, fontweight="bold")
ax2.legend(loc="upper left", fontsize=7.2)

# Inset showing sampled ECSW elements cleanly in lower-right white space below curve
ins = ax2.inset_axes([0.50, 0.08, 0.46, 0.24])
grid_mask = np.zeros((ny_p, nx_p))
for eid, wt in zip(ecsw_elems_12, ecsw_w_12):
    grid_mask[eid // nx_p, eid % nx_p] = wt
ins.imshow(grid_mask > 0, cmap="Reds", origin="lower", aspect="auto")
ins.set_xticks([]); ins.set_yticks([])
ins.set_title(f"ECSW Sampled Mesh ({len(ecsw_elems_12)}/480)", fontsize=6.4, pad=2)

plt.tight_layout(pad=0.6)
save_pub_fig(fig, os.path.join(FIG_NEW, "fig05_transient_newmark_and_ecsw"))


# --- FIGURE 6: Multi-Method Error Convergence & Wall-Clock Speedup ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.85))

r_p = [m["r"] for m in method_pareto]
ax1.semilogy(r_p, [m["err_modal_pct"] for m in method_pareto], "o-", color="#566573", ms=4.2, label="MODAL")
ax1.semilogy(r_p, [m["err_cb_pct"] for m in method_pareto], "s--", color=PALETTE["blue"], ms=4.2, label="CB-CMS (3-bay)")
ax1.semilogy(r_p, [m["err_pod_pct"] for m in method_pareto], "^-.", color=PALETTE["green"], ms=4.5, label="Energy-POD")
ax1.semilogy(r_p, [m["err_ecsw_pct"] for m in method_pareto], "d-", color=PALETTE["red"], ms=4.5, label="ECSW-HROM")
ax1.set_xlabel("Reduced Dimension $r$")
ax1.set_ylabel("Nonlinear Displacement Error (%)")
ax1.set_title("(a) Accuracy Across ROM Families", fontsize=9.4, fontweight="bold")
ax1.legend(loc="upper right", fontsize=7.5)

ax2.semilogy(r_p, [m["speedup_modal"] for m in method_pareto], "o-", color="#566573", ms=4.2, label="MODAL (full force)")
ax2.semilogy(r_p, [m["speedup_cb"] for m in method_pareto], "s--", color=PALETTE["blue"], ms=4.2, label="CB-CMS (full force)")
ax2.semilogy(r_p, [m["speedup_pod"] for m in method_pareto], "^-.", color=PALETTE["green"], ms=4.5, label="Energy-POD (full force)")
ax2.semilogy(r_p, [m["speedup_ecsw"] for m in method_pareto], "d-", color=PALETTE["red"], ms=4.5, label="ECSW-HROM (sparse)")
ax2.set_xlabel("Reduced Dimension $r$")
ax2.set_ylabel("Measured Online Speedup ($\\times$ FOM)")
ax2.set_title("(b) Nonlinear Newton Speedup", fontsize=9.4, fontweight="bold")
ax2.legend(loc="center right", fontsize=7.3)

plt.tight_layout(pad=0.6)
save_pub_fig(fig, os.path.join(FIG_REGEN, "fig06_error_vs_speedup_pareto"))


# --- FIGURE 7: Ply-Angle Anisotropy Sweep & Adaptive Trust-Region Optimization ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.85))

ths = [p["theta_deg"] for p in ply_sweep_results]
f1s = [p["f1_hz"] for p in ply_sweep_results]
tws = [p["tip_twist_ratio"] * 100 for p in ply_sweep_results]

ax1.plot(ths, f1s, "o-", color=PALETTE["blue"], ms=3.8, label="Fundamental $f_1$ (Hz)")
ax1_r = ax1.twinx()
ax1_r.plot(ths, tws, "s--", color=PALETTE["red"], ms=3.8, label="Bend–twist $|\\Delta w_{\\mathrm{tip}}|/\\bar{w}$ (%)")
ax1_r.grid(False)
ax1.set_xlabel("Outer Ply Angle $\\theta$ in $[\\theta/\\theta/{-45}/0]_s$ (deg)")
ax1.set_ylabel("Fundamental Frequency $f_1$ (Hz)", color=PALETTE["blue"])
ax1_r.set_ylabel("Induced Tip Twist Ratio (%)", color=PALETTE["red"])
ax1.set_title("(a) Anisotropic Coupling Sweep", fontsize=9.4, fontweight="bold")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1_r.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0)

iters = [o["iter"] for o in opt_history]
J_fom_n = [o["J_fom_norm"] for o in opt_history]
J_rom_n = [o["J_rom_norm"] for o in opt_history]
m_n = [o["mass_norm"] for o in opt_history]
enr_iters = [o["iter"] for o in opt_history if o["enriched"]]
enr_vals = [o["J_fom_norm"] for o in opt_history if o["enriched"]]

ax2.plot(iters, J_fom_n, "-", color=PALETTE["blue"], lw=1.8, label="Exact FOM $J_k / J_0$")
ax2.plot(iters, J_rom_n, "o--", color=PALETTE["red"], ms=4.0, lw=1.2, label="POD-ROM $\\tilde{J}_k / J_0$")
ax2.plot(iters, m_n, "s:", color=PALETTE["green"], ms=3.8, lw=1.4, label="Mass Ratio $M_k / M_0$")
if enr_iters:
    ax2.scatter(enr_iters, enr_vals, s=55, facecolors="none", edgecolors=PALETTE["orange"], lw=1.8, zorder=6, label="Basis Enrichment")
ax2.set_xlabel("Trust-Region Iteration $k$")
ax2.set_ylabel("Normalized Objective / Mass")
ax2.set_ylim(0.58, 1.08)
ax2.set_title("(b) 4-Bay Laminate Optimization", fontsize=9.4, fontweight="bold")
ax2.legend(loc="lower left", fontsize=7.1)

plt.tight_layout(pad=0.6)
save_pub_fig(fig, os.path.join(FIG_REGEN, "fig07_ply_angle_sweep_and_trust_region_opt"))

# Build Side-by-Side Visual Comparison Sheet against Original Synthetic Sketches
pairs = [
    ("Fig. 2: Navier Verification & CLT Moduli",
     os.path.join(FIG_ORIG, "orig_fig01_stiffness_ratios.png"),
     os.path.join(FIG_REGEN, "fig02_navier_convergence_and_stiffness.png")),
    ("Fig. 3: FSDT POD Spectrum & Norm Sensitivity",
     os.path.join(FIG_ORIG, "orig_fig03_eigenvalue_decay.png"),
     os.path.join(FIG_REGEN, "fig03_pod_spectrum_and_inner_products.png")),
    ("Fig. 4: 6x6 Mass-Weighted MAC Matrices",
     os.path.join(FIG_ORIG, "orig_fig02_mac_comac.png"),
     os.path.join(FIG_REGEN, "fig04_mac_matrices_and_bend_twist.png")),
    ("Fig. 6: Multi-Method Error & ECSW Speedup",
     os.path.join(FIG_ORIG, "orig_fig04_compliance_error.png"),
     os.path.join(FIG_REGEN, "fig06_error_vs_speedup_pareto.png")),
    ("Fig. 7: Ply-Angle Sweep & Trust-Region Opt.",
     os.path.join(FIG_ORIG, "orig_fig06_opt_history.png"),
     os.path.join(FIG_REGEN, "fig07_ply_angle_sweep_and_trust_region_opt.png")),
]
valid_pairs = [p for p in pairs if os.path.exists(p[1]) and os.path.exists(p[2])]
if valid_pairs:
    build_side_by_side_comparison(valid_pairs, os.path.join(MS04_DIR, "02_Visual_Comparison_Sheet.png"))

print("MS04 ALL COMPUTATIONS AND 7 PUBLICATION FIGURES COMPLETED SUCCESSFULLY!")
