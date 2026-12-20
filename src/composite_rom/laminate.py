"""
Classical Laminate Theory (CLT) and First-Order Shear Deformation Theory (FSDT)
constitutive modeling, orthotropic aerospace ply database, ply-level stress recovery,
and Tsai-Wu quadratic failure index evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
import scipy.linalg as la


@dataclass(frozen=True)
class OrthotropicMaterial:
    """Orthotropic unidirectional lamina elastic and strength properties (SI units: Pa, kg/m^3)."""

    name: str
    E1: float
    E2: float
    G12: float
    G13: float
    G23: float
    nu12: float
    rho: float
    Xt: float = 2.10e9
    Xc: float = 1.45e9
    Yt: float = 65.0e6
    Yc: float = 220.0e6
    S12: float = 95.0e6

    @property
    def nu21(self) -> float:
        return self.nu12 * self.E2 / self.E1


MATERIAL_DATABASE: Dict[str, OrthotropicMaterial] = {
    "AS4/3501-6": OrthotropicMaterial(
        name="AS4/3501-6 Carbon/Epoxy",
        E1=142.0e9,
        E2=9.8e9,
        G12=6.0e9,
        G13=6.0e9,
        G23=3.8e9,
        nu12=0.30,
        rho=1580.0,
        Xt=2.15e9,
        Xc=1.48e9,
        Yt=54.0e6,
        Yc=206.0e6,
        S12=93.0e6,
    ),
    "IM7/8552": OrthotropicMaterial(
        name="IM7/8552 Carbon/Epoxy",
        E1=164.0e9,
        E2=11.4e9,
        G12=5.17e9,
        G13=5.17e9,
        G23=3.98e9,
        nu12=0.32,
        rho=1590.0,
        Xt=2.72e9,
        Xc=1.69e9,
        Yt=64.0e6,
        Yc=285.0e6,
        S12=120.0e6,
    ),
    "T300/5208": OrthotropicMaterial(
        name="T300/5208 Carbon/Epoxy",
        E1=132.5e9,
        E2=10.8e9,
        G12=5.65e9,
        G13=5.65e9,
        G23=3.38e9,
        nu12=0.24,
        rho=1540.0,
        Xt=1.50e9,
        Xc=1.50e9,
        Yt=40.0e6,
        Yc=246.0e6,
        S12=68.0e6,
    ),
    "AL-7075-T6": OrthotropicMaterial(
        name="Aluminum 7075-T6",
        E1=71.7e9,
        E2=71.7e9,
        G12=71.7e9 / (2.0 * 1.33),
        G13=71.7e9 / (2.0 * 1.33),
        G23=71.7e9 / (2.0 * 1.33),
        nu12=0.33,
        rho=2810.0,
        Xt=503.0e6,
        Xc=503.0e6,
        Yt=503.0e6,
        Yc=503.0e6,
        S12=290.0e6,
    ),
    "REDDY-ORTHO": OrthotropicMaterial(
        name="Reddy (2004) Benchmark Orthotropic Lamina (E1/E2=25)",
        E1=250.0e9,
        E2=10.0e9,
        G12=5.0e9,
        G13=5.0e9,
        G23=2.0e9,
        nu12=0.25,
        rho=1600.0,
        Xt=2.0e9,
        Xc=1.5e9,
        Yt=50.0e6,
        Yc=200.0e6,
        S12=80.0e6,
    ),
}


def get_material(material: str | OrthotropicMaterial) -> OrthotropicMaterial:
    """Resolve an OrthotropicMaterial by key or return the passed instance."""
    if isinstance(material, OrthotropicMaterial):
        return material
    if material not in MATERIAL_DATABASE:
        raise KeyError(
            f"Unknown material '{material}'. Available: {list(MATERIAL_DATABASE.keys())}"
        )
    return MATERIAL_DATABASE[material]


def lamina_reduced_stiffnesses(mat: OrthotropicMaterial) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute plane-stress reduced stiffness Q (3x3) and transverse shear stiffness Qs (2x2)
    in principal material coordinates (1, 2, 3), ordered as:
      in-plane: [sigma_1, sigma_2, tau_12]^T = Q [eps_1, eps_2, gamma_12]^T
      shear:    [tau_23, tau_13]^T           = Qs [gamma_23, gamma_13]^T
    """
    nu21 = mat.nu21
    denom = 1.0 - mat.nu12 * nu21
    Q = np.array(
        [
            [mat.E1 / denom, mat.nu12 * mat.E2 / denom, 0.0],
            [mat.nu12 * mat.E2 / denom, mat.E2 / denom, 0.0],
            [0.0, 0.0, mat.G12],
        ],
        dtype=float,
    )
    Qs = np.array([[mat.G23, 0.0], [0.0, mat.G13]], dtype=float)
    return Q, Qs


def transform_lamina_stiffnesses(
    Q: np.ndarray, Qs: np.ndarray, theta_deg: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transform lamina plane-stress Q and transverse shear Qs from principal material axes
    to laminate structural coordinates (x, y, z) rotated by angle theta_deg (CCW from +x).
    """
    th = np.radians(theta_deg)
    c = float(np.cos(th))
    s = float(np.sin(th))
    Q11, Q12, Q22, Q66 = Q[0, 0], Q[0, 1], Q[1, 1], Q[2, 2]

    Qbar11 = Q11 * c**4 + 2.0 * (Q12 + 2.0 * Q66) * (s**2) * (c**2) + Q22 * s**4
    Qbar12 = (Q11 + Q22 - 4.0 * Q66) * (s**2) * (c**2) + Q12 * (s**4 + c**4)
    Qbar22 = Q11 * s**4 + 2.0 * (Q12 + 2.0 * Q66) * (s**2) * (c**2) + Q22 * c**4
    Qbar16 = (Q11 - Q12 - 2.0 * Q66) * s * (c**3) + (Q12 - Q22 + 2.0 * Q66) * (s**3) * c
    Qbar26 = (Q11 - Q12 - 2.0 * Q66) * (s**3) * c + (Q12 - Q22 + 2.0 * Q66) * s * (c**3)
    Qbar66 = (Q11 + Q22 - 2.0 * Q12 - 2.0 * Q66) * (s**2) * (c**2) + Q66 * (s**4 + c**4)

    Qbar = np.array(
        [
            [Qbar11, Qbar12, Qbar16],
            [Qbar12, Qbar22, Qbar26],
            [Qbar16, Qbar26, Qbar66],
        ],
        dtype=float,
    )

    G23, G13 = Qs[0, 0], Qs[1, 1]
    Q44 = G23 * c**2 + G13 * s**2
    Q55 = G13 * c**2 + G23 * s**2
    Q45 = (G13 - G23) * s * c
    Qsbar = np.array([[Q44, Q45], [Q45, Q55]], dtype=float)
    return Qbar, Qsbar


@dataclass
class Laminate:
    """
    First-Order Shear Deformation Theory (FSDT) & Classical Laminate Theory (CLT)
    constitutive representation of a multi-ply composite laminate.
    """

    ply_angles_deg: Tuple[float, ...]
    ply_thicknesses: Tuple[float, ...]
    materials: Tuple[OrthotropicMaterial, ...]
    kappa_s: float = 5.0 / 6.0

    def __post_init__(self) -> None:
        if not (len(self.ply_angles_deg) == len(self.ply_thicknesses) == len(self.materials)):
            raise ValueError("ply_angles_deg, ply_thicknesses, and materials must have equal length.")
        if len(self.ply_angles_deg) == 0:
            raise ValueError("Laminate must contain at least one ply.")
        if any(t <= 0.0 for t in self.ply_thicknesses):
            raise ValueError("All ply thicknesses must be strictly positive.")

        self.n_plies = len(self.ply_angles_deg)
        self.total_thickness = float(np.sum(self.ply_thicknesses))
        z = np.zeros(self.n_plies + 1, dtype=float)
        z[0] = -0.5 * self.total_thickness
        for k, tk in enumerate(self.ply_thicknesses):
            z[k + 1] = z[k] + tk
        self.z_coords = z

        A = np.zeros((3, 3), dtype=float)
        B = np.zeros((3, 3), dtype=float)
        D = np.zeros((3, 3), dtype=float)
        As = np.zeros((2, 2), dtype=float)
        I0 = 0.0
        I1 = 0.0
        I2 = 0.0

        self.Q_list: List[np.ndarray] = []
        self.Qbar_list: List[np.ndarray] = []
        self.Qsbar_list: List[np.ndarray] = []

        for k in range(self.n_plies):
            mat_k = self.materials[k]
            Q_k, Qs_k = lamina_reduced_stiffnesses(mat_k)
            Qbar_k, Qsbar_k = transform_lamina_stiffnesses(Q_k, Qs_k, self.ply_angles_deg[k])
            self.Q_list.append(Q_k)
            self.Qbar_list.append(Qbar_k)
            self.Qsbar_list.append(Qsbar_k)

            dz1 = z[k + 1] - z[k]
            dz2 = 0.5 * (z[k + 1] ** 2 - z[k] ** 2)
            dz3 = (1.0 / 3.0) * (z[k + 1] ** 3 - z[k] ** 3)

            A += Qbar_k * dz1
            B += Qbar_k * dz2
            D += Qbar_k * dz3
            As += self.kappa_s * Qsbar_k * dz1

            I0 += mat_k.rho * dz1
            I1 += mat_k.rho * dz2
            I2 += mat_k.rho * dz3

        self.A = A
        self.B = B
        self.D = D
        self.As = As
        self.I0 = float(I0)
        self.I1 = float(I1)
        self.I2 = float(I2)

    @classmethod
    def from_layup(
        cls,
        ply_angles_deg: Sequence[float],
        ply_thicknesses: float | Sequence[float],
        material: str | OrthotropicMaterial | Sequence[str | OrthotropicMaterial] = "AS4/3501-6",
        kappa_s: float = 5.0 / 6.0,
    ) -> "Laminate":
        """Construct a Laminate from ply angles, scalar/per-ply thickness, and material(s)."""
        angles = tuple(float(a) for a in ply_angles_deg)
        n = len(angles)
        if isinstance(ply_thicknesses, (int, float)):
            thicks = tuple([float(ply_thicknesses)] * n)
        else:
            thicks = tuple(float(t) for t in ply_thicknesses)

        if isinstance(material, (str, OrthotropicMaterial)):
            mat_obj = get_material(material)
            mats = tuple([mat_obj] * n)
        else:
            mats = tuple(get_material(m) for m in material)
        return cls(angles, thicks, mats, kappa_s=kappa_s)

    @property
    def ABD(self) -> np.ndarray:
        """Full 6x6 membrane-bending constitutive matrix [[A, B], [B, D]]."""
        return np.block([[self.A, self.B], [self.B, self.D]])

    def effective_engineering_moduli(self) -> Dict[str, float]:
        """Compute effective in-plane laminate engineering moduli (Pa and dimensionless)."""
        S_eff = la.inv(self.A / self.total_thickness)
        Ex = 1.0 / S_eff[0, 0]
        Ey = 1.0 / S_eff[1, 1]
        Gxy = 1.0 / S_eff[2, 2]
        nuxy = -S_eff[0, 1] * Ex
        return {"Ex": float(Ex), "Ey": float(Ey), "Gxy": float(Gxy), "nuxy": float(nuxy)}

    def bend_twist_coupling_ratio(self) -> float:
        """Dimensionless bend-twist anisotropy index |D16| / sqrt(D11 * D22)."""
        return float(abs(self.D[0, 2]) / np.sqrt(self.D[0, 0] * self.D[1, 1]))

    def recover_ply_stresses(
        self,
        eps0: np.ndarray,
        kappa: np.ndarray,
        sample_points: str = "top_bottom",
    ) -> List[Dict[str, object]]:
        """
        Recover in-plane stresses in both structural (x, y) and principal material (1, 2)
        coordinates across all plies given mid-surface strain eps0 (3,) and curvature kappa (3,).
        """
        eps0 = np.asarray(eps0, dtype=float).reshape(3)
        kappa = np.asarray(kappa, dtype=float).reshape(3)
        results: List[Dict[str, object]] = []

        for k in range(self.n_plies):
            th = np.radians(self.ply_angles_deg[k])
            c, s = float(np.cos(th)), float(np.sin(th))
            # Engineering strain transformation from (x, y) -> (1, 2):
            # [eps_1, eps_2, gamma_12]^T = T_eps [eps_x, eps_y, gamma_xy]^T
            T_eps = np.array(
                [
                    [c**2, s**2, c * s],
                    [s**2, c**2, -c * s],
                    [-2.0 * c * s, 2.0 * c * s, c**2 - s**2],
                ],
                dtype=float,
            )

            if sample_points == "mid":
                z_eval = [0.5 * (self.z_coords[k] + self.z_coords[k + 1])]
            else:
                z_eval = [self.z_coords[k], self.z_coords[k + 1]]

            for z_val in z_eval:
                eps_xy = eps0 + z_val * kappa
                sig_xy = self.Qbar_list[k] @ eps_xy
                eps_12 = T_eps @ eps_xy
                sig_12 = self.Q_list[k] @ eps_12
                fi = tsai_wu_failure_index(sig_12, self.materials[k])
                results.append(
                    {
                        "ply_index": k,
                        "angle_deg": self.ply_angles_deg[k],
                        "z": float(z_val),
                        "sigma_xy": sig_xy,
                        "sigma_12": sig_12,
                        "tsai_wu_index": fi,
                    }
                )
        return results

    def max_tsai_wu_index(self, eps0: np.ndarray, kappa: np.ndarray) -> float:
        """Return the maximum Tsai-Wu failure index across all ply top/bottom interfaces."""
        ply_data = self.recover_ply_stresses(eps0, kappa, sample_points="top_bottom")
        return float(max(float(item["tsai_wu_index"]) for item in ply_data))


def tsai_wu_failure_index(sigma_12: Sequence[float], mat: OrthotropicMaterial) -> float:
    """
    Evaluate the quadratic Tsai-Wu failure index FI for plane-stress lamina state
    sigma_12 = [sigma_1, sigma_2, tau_12]^T. Failure is predicted when FI >= 1.0.

      FI = F1*s1 + F2*s2 + F11*s1^2 + F22*s2^2 + F66*tau12^2 + 2*F12*s1*s2
    with standard Tsai-Hahn interaction F12 = -0.5 * sqrt(F11 * F22).
    """
    s1, s2, t12 = float(sigma_12[0]), float(sigma_12[1]), float(sigma_12[2])
    F1 = 1.0 / mat.Xt - 1.0 / mat.Xc
    F2 = 1.0 / mat.Yt - 1.0 / mat.Yc
    F11 = 1.0 / (mat.Xt * mat.Xc)
    F22 = 1.0 / (mat.Yt * mat.Yc)
    F66 = 1.0 / (mat.S12**2)
    F12 = -0.5 * np.sqrt(F11 * F22)

    fi = F1 * s1 + F2 * s2 + F11 * (s1**2) + F22 * (s2**2) + F66 * (t12**2) + 2.0 * F12 * s1 * s2
    return float(fi)
