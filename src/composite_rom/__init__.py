"""Composite-Structural-ROM: CLT/FSDT Laminate Mechanics, Coupled FEM, POD, and Craig-Bampton CMS."""

from .beam_pod import (
    CompositeStructuralFEM,
    calculate_abd,
    calculate_q_matrix,
    compute_mac,
    craig_bampton_reduction,
    perform_pod,
    solve_rom,
    transform_q,
)
from .laminate import (
    Laminate,
    OrthotropicMaterial,
    get_material,
    lamina_reduced_stiffnesses,
    transform_lamina_stiffnesses,
    tsai_wu_failure_index,
)

__version__ = "1.0.0"
__author__ = "M Sai Deekshit"

__all__ = [
    "calculate_q_matrix",
    "transform_q",
    "calculate_abd",
    "CompositeStructuralFEM",
    "perform_pod",
    "solve_rom",
    "craig_bampton_reduction",
    "compute_mac",
    "OrthotropicMaterial",
    "get_material",
    "lamina_reduced_stiffnesses",
    "transform_lamina_stiffnesses",
    "Laminate",
    "tsai_wu_failure_index",
]
