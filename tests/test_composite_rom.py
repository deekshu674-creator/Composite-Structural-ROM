"""Automated pytest verification suite for Composite-Structural-ROM."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from composite_rom import (
    CompositeStructuralFEM,
    Laminate,
    calculate_abd,
    calculate_q_matrix,
    craig_bampton_reduction,
    get_material,
    perform_pod,
    transform_q,
)


def test_q_matrix_symmetry_and_zero_angle_invariance() -> None:
    q = calculate_q_matrix(142e9, 9.8e9, 6.0e9, 0.30)
    assert np.allclose(q, q.T, atol=1e-6)
    assert np.allclose(transform_q(q, 0.0), q, atol=1e-6)


def test_angle_ply_d16_bend_twist_coupling_and_fsdt_symmetry() -> None:
    q_cfrp = calculate_q_matrix(142e9, 9.8e9, 6.0e9, 0.30)
    plies = [(q_cfrp, a) for a in (45, -45, 30, -30, -30, 30, -45, 45)]
    _, b_m, d_m = calculate_abd(plies, 0.010)
    assert np.allclose(b_m, 0.0, atol=1e-6)
    assert abs(d_m[0, 2]) > 0.1

    mat_as4 = get_material("AS4/3501-6")
    lam = Laminate(
        ply_angles_deg=(45.0, -45.0, 30.0, -30.0, -30.0, 30.0, -45.0, 45.0),
        ply_thicknesses=(0.00125,) * 8,
        materials=(mat_as4,) * 8,
    )
    assert np.allclose(lam.D, lam.D.T, atol=1e-6)
    assert np.allclose(lam.As, lam.As.T, atol=1e-6)


def test_fem_positive_definiteness_and_craig_bampton() -> None:
    q_cfrp = calculate_q_matrix(142e9, 9.8e9, 6.0e9, 0.30)
    plies = [(q_cfrp, a) for a in (0, 90, 0, 90, 90, 0, 90, 0)]
    _, _, d_m = calculate_abd(plies, 0.010)
    fem = CompositeStructuralFEM(L=1.0, b=0.10, h=0.010, n_elements=20, D_mat=d_m, rho=1580.0)
    assert np.allclose(fem.K_free, fem.K_free.T, atol=1e-6)
    assert np.all(np.linalg.eigvalsh(fem.K_free) > 0.0)

    cb_freqs_hz = craig_bampton_reduction(fem, n_boundary_nodes=1, n_retained_modes=4)
    assert len(cb_freqs_hz) == 7
    assert np.all(cb_freqs_hz > 0.0)
    assert cb_freqs_hz[0] > 5.0


def test_pod_basis_orthonormality() -> None:
    rng = np.random.default_rng(7)
    snaps = rng.standard_normal((50, 10))
    u, s, cum = perform_pod(snaps)
    assert np.allclose(u.T @ u, np.eye(u.shape[1]), atol=1e-10)
    assert np.all(np.diff(s) <= 1e-12)
    assert cum[-1] == pytest.approx(1.0, rel=1e-10)
