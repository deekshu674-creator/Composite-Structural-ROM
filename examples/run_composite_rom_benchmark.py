#!/usr/bin/env python3
"""Reproducible anisotropic composite FEM, Newmark-beta, POD ROM, and MAC benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from composite_rom import (
    CompositeStructuralFEM,
    calculate_abd,
    compute_mac,
    craig_bampton_reduction,
    perform_pod,
    solve_rom,
)


def main() -> None:
    out_dir = REPO_ROOT / "results"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.family": "sans-serif", "font.size": 9.0, "axes.grid": True, "grid.linestyle": "--", "grid.alpha": 0.35, "savefig.dpi": 300}
    )

    # Anisotropic angle-ply CFRP AS4/3501-6 [+45/-45/+30/-30]_s (strong D16 bend-twist coupling)
    mat_cfrp = {"E1": 142e9, "E2": 9.8e9, "G12": 6.0e9, "nu12": 0.30, "rho": 1580.0}
    angles = [45, -45, 30, -30, -30, 30, -45, 45]
    from composite_rom import calculate_q_matrix
    q_cfrp = calculate_q_matrix(mat_cfrp["E1"], mat_cfrp["E2"], mat_cfrp["G12"], mat_cfrp["nu12"])
    plies = [(q_cfrp, a) for a in angles]
    h_tot = 0.010
    _, _, d_mat = calculate_abd(plies, h_tot)

    fem = CompositeStructuralFEM(L=1.0, b=0.10, h=h_tot, n_elements=40, D_mat=d_mat, rho=mat_cfrp["rho"])
    freqs_hz, modes = fem.solve_modal(n_modes=6) if hasattr(fem, "solve_modal") else (None, None)

    # Run Newmark-beta FOM transient under ramped 250 N tip load
    t_vec = np.linspace(0.0, 0.5, 501)
    f_dyn = np.zeros((fem.n_free, len(t_vec)))
    ramp = np.minimum(t_vec / 0.02, 1.0)
    # Tip vertical force DOF is the 3rd-from-last free DOF (w, theta, phi)
    f_dyn[-3, :] = 250.0 * ramp

    t0 = time.perf_counter()
    u_fom, _ = fem.solve_transient(f_dyn, t_vec) if hasattr(fem, "solve_transient") else (None, None)
    fom_ms = (time.perf_counter() - t0) * 1e3

    # Fallback: direct eigensolve + Newmark average-acceleration using K_free, M_free, C_free
    import scipy.linalg as la

    if freqs_hz is None:
        evals, evecs = la.eigh(fem.K_free, fem.M_free)
        freqs_hz = np.sqrt(np.maximum(evals[:6], 0.0)) / (2.0 * np.pi)
        modes = evecs[:, :6]

    if u_fom is None:
        dt = float(t_vec[1] - t_vec[0])
        nt = len(t_vec)
        k_eff = fem.K_free + (4.0 / dt**2) * fem.M_free + (2.0 / dt) * fem.C_free
        lu, piv = la.lu_factor(k_eff)
        u_fom = np.zeros((fem.n_free, nt))
        v = np.zeros(fem.n_free)
        a = la.solve(fem.M_free, f_dyn[:, 0])
        t0 = time.perf_counter()
        for i in range(nt - 1):
            rhs = f_dyn[:, i + 1] + fem.M_free @ ((4.0 / dt**2) * u_fom[:, i] + (4.0 / dt) * v + a) + fem.C_free @ ((2.0 / dt) * u_fom[:, i] + v)
            u_next = la.lu_solve((lu, piv), rhs)
            a_next = (4.0 / dt**2) * (u_next - u_fom[:, i]) - (4.0 / dt) * v - a
            v = v + 0.5 * dt * (a + a_next)
            u_fom[:, i + 1] = u_next
            a = a_next
        fom_ms = (time.perf_counter() - t0) * 1e3

    u_basis, svals, cum_energy = perform_pod(u_fom)
    ranks = [2, 4, 6, 8, 12]
    errs, times_ms = [], []
    u_rom_4 = None
    for k in ranks:
        t0 = time.perf_counter()
        u_r = solve_rom(fem, u_basis, k, f_dyn, t_vec)
        if isinstance(u_r, tuple):
            u_r = u_r[0]
        times_ms.append((time.perf_counter() - t0) * 1e3)
        rel = float(np.linalg.norm(u_r - u_fom) / np.linalg.norm(u_fom) * 100.0)
        errs.append(rel)
        if k == 4:
            u_rom_4 = u_r

    # Plot 1: Tip displacement FOM vs POD-ROM & Convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ax1.plot(t_vec * 1e3, u_fom[-3, :] * 1e3, "-", color="#004488", lw=1.8, label="120-DOF FOM")
    if u_rom_4 is not None:
        ax1.plot(t_vec * 1e3, u_rom_4[-3, :] * 1e3, "--", color="#EE7733", lw=1.6, label="4-Mode POD-Galerkin ROM")
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Tip Vertical Deflection (mm)")
    ax1.set_title("(a) CFRP [+45/-45/+30/-30]s Dynamic Response", fontweight="bold")
    ax1.legend(fontsize=7.6)

    ax2.semilogy(ranks, errs, "o-", color="#009988", lw=1.8)
    ax2.set_xlabel("Retained POD Modes k")
    ax2.set_ylabel("Relative Space-Time Error (%)")
    ax2.set_title("(b) Galerkin POD-ROM Error Convergence", fontweight="bold")
    ax2.set_xticks(ranks)
    fig.tight_layout()
    fig.savefig(fig_dir / "composite_pod_transient_and_error.png")
    plt.close(fig)

    # Plot 2: Singular value energy decay & MAC matrix
    mac = compute_mac(modes[:, :6], u_basis[:, :6])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    n_sv = min(15, len(svals))
    ax1.semilogy(range(1, n_sv + 1), svals[:n_sv] / svals[0], "s-", color="#004488", lw=1.8)
    ax1.set_xlabel("POD Mode Index")
    ax1.set_ylabel("Normalized Singular Value sigma_i / sigma_1")
    ax1.set_title("(a) Snapshot POD Spectral Decay", fontweight="bold")

    im = ax2.imshow(mac, vmin=0.0, vmax=1.0, cmap="viridis", origin="lower")
    ax2.set_xlabel("Empirical POD Mode")
    ax2.set_ylabel("FOM Eigenmode")
    ax2.set_title("(b) Modal Assurance Criterion (MAC)", fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046)
    fig.tight_layout()
    fig.savefig(fig_dir / "composite_pod_spectrum_and_mac.png")
    plt.close(fig)

    summary = {
        "n_free_dof": int(fem.n_free),
        "d16_coupling_Nm": float(d_mat[0, 2]),
        "natural_frequencies_hz": [float(f) for f in freqs_hz],
        "fom_ms": fom_ms,
        "ranks": ranks,
        "rom_rel_err_pct": errs,
        "rom_ms": times_ms,
        "pod_energy_mode1_pct": float(cum_energy[0] * 100.0),
    }
    json_path = out_dir / "composite_rom_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"120-DOF CFRP f1={freqs_hz[0]:.2f} Hz | D16={d_mat[0,2]:.2f} N-m | r=4 ROM err={errs[1]:.4f}%")
    print(f"Saved summary -> {json_path}")


if __name__ == "__main__":
    main()
