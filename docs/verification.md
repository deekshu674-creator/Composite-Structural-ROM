# Verification and Validation Matrix

| Level | Status | Evidence |
| :--- | :---: | :--- |
| **A. Code Correctness** | **Verified** | Installable `composite_rom` package; `pytest` passes **4/4 tests** (`tests/test_composite_rom.py`). |
| **B. Numerical Verification** | **Verified** | Matrix symmetry & positive-definiteness of $K_{\text{free}}$ and Craig–Bampton $K_{CB}$; POD basis orthonormality $U^T U = I$ to $<10^{-10}$; Newmark-$\beta$ transient stability. |
| **C. Physical Verification** | **Verified** | Zero $B$-matrix for symmetric layup; non-zero $D_{16}$ bend–twist coupling for angle-ply CFRP $[+45/-45/+30/-30]_s$; monotonic Galerkin POD-ROM error decay with retained mode count $k$. |
| **D. Experimental Validation** | **Not Yet Performed** | Modal/transient benchmarks use published AS4/3501-6 material constants; comparison against physical composite plate shaker/modal-hammer test data is future work. |
