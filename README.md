# Composite-Structural-ROM

**CLT/FSDT Laminate Mechanics, Coupled Bend–Twist Finite Elements, Snapshot POD-Galerkin ROM, and Craig–Bampton CMS**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0009--6354--6872-A6CE39.svg)](https://orcid.org/0009-0009-6354-6872)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25559818.svg)](https://doi.org/10.5281/zenodo.25559818)

A computational structural dynamics and reduced-order modeling (ROM) suite for orthotropic and anisotropic aerospace composite laminates (`AS4/3501-6`, `IM7/8552`, `T300/5208`, `AL-7075-T6`). Combines Classical Laminate Theory (CLT) and First-Order Shear Deformation Theory (FSDT) constitutive modeling, Tsai–Wu failure checks, coupled bending–torsion composite FEM with $D_{16}$ anisotropy, Newmark-$\beta$ transient integration, Snapshot POD-Galerkin ROMs, Craig–Bampton CMS, and Modal Assurance Criterion (MAC) correlation.

---

## Representative Computational Results

Generated directly by `python examples/run_composite_rom_benchmark.py` for an anisotropic **AS4/3501-6 $[+45/-45/+30/-30]_s$** cantilevered strip ($L=1.0\text{ m}, b=0.10\text{ m}, h=10\text{ mm}$, 120 free DOFs):

![Composite POD Transient Response and Error Convergence](results/figures/composite_pod_transient_and_error.png)
![Composite POD Spectral Decay and MAC Matrix](results/figures/composite_pod_spectrum_and_mac.png)

---

## Installation & Quick Start

```bash
git clone https://github.com/deekshu674-creator/Composite-Structural-ROM.git
cd Composite-Structural-ROM
pip install -e ".[dev]"

pytest -v
python examples/run_composite_rom_benchmark.py
```

---

## Scientific Verification & Validation

| Level | Status | Summary |
| :--- | :---: | :--- |
| **A. Code Correctness** | Verified | PEP 621 package; `pytest` passes **4/4 tests**. |
| **B. Numerical Verification** | Verified | Symmetric positive-definite $K_{\text{free}}$ & $K_{CB}$; orthonormal POD basis; Newmark-$\beta$ stability. |
| **C. Physical Verification** | Verified | Symmetric $B=0$, angle-ply $D_{16}\neq 0$ bend–twist coupling, rapid POD-ROM convergence. |
| **D. Experimental Validation** | Future Work | Uses published AS4/3501-6 properties; experimental modal correlation planned. |

---

## How to Cite This Software

If you use this software in academic research, engineering analysis, publications or derivative computational studies, please acknowledge the original software and cite the appropriate version.

- **APA Citation:**  
  Deekshit, M. S. (2026). *Composite-Structural-ROM: CLT/FSDT Laminate Mechanics, Coupled Bend-Twist FEM, Snapshot POD, and Craig-Bampton CMS* (Version 1.0.0) [Computer software]. GitHub. https://github.com/deekshu674-creator/Composite-Structural-ROM (ORCID: https://orcid.org/0009-0009-6354-6872)

- **BibTeX:**
```bibtex
@software{Deekshit2026_CompositeROM,
  author  = {Deekshit, M Sai},
  title   = {{Composite-Structural-ROM}: {CLT/FSDT} Laminate Mechanics, Coupled Bend--Twist {FEM}, Snapshot {POD}, and {Craig--Bampton} {CMS}},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/deekshu674-creator/Composite-Structural-ROM},
  orcid   = {https://orcid.org/0009-0009-6354-6872},
  license = {MIT}
}
```

## Research Applications and External Acknowledgements

No external research applications have been registered yet. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## References

1. Reddy, J. N. (2004). *Mechanics of Laminated Composite Plates and Shells: Theory and Analysis* (2nd ed.). CRC Press.
2. Craig, R. R., & Bampton, M. C. C. (1968). *Coupling of substructures for dynamic analyses.* AIAA Journal, 6(7), 1313–1319.
