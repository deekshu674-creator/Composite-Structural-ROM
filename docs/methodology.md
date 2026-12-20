# Mathematical Methodology — Composite Structural FEM & ROM

## 1. CLT / FSDT Constitutive Mechanics

Through-thickness integration of transformed orthotropic ply stiffness matrices $\bar{Q}(\theta)$ yields the $[A, B, D]$ extensional, coupling, and bending stiffness matrices (plus transverse shear stiffness $A_s = \kappa_s \int \bar{Q}_s\,dz$, $\kappa_s = 5/6$, in FSDT):

$$[A, B, D] = \int_{-h/2}^{h/2} \bar{Q}(\theta)\,[1, z, z^2]\,dz$$

Symmetric angle-ply laminates such as $[+45/-45/+30/-30]_s$ have $B = 0$ but non-zero $D_{16}, D_{26}$ bend–twist coupling.

## 2. Coupled Bending–Torsion FEM & Newmark-$\beta$ Dynamics

Each node carries 3 DOFs $[w, \theta, \phi]$. Hermite cubic bending elements are coupled with linear Saint-Venant torsion elements via $c = D_{16} b / l_e$. Transient integration uses unconditionally stable average-acceleration Newmark-$\beta$ ($\gamma = 1/2, \beta = 1/4$).

## 3. Snapshot POD-Galerkin ROM & Craig–Bampton CMS

Thin SVD of displacement snapshots $Y = U \Sigma V^T$ produces orthonormal modes $\Phi = U_{:,1:k}$ projecting the full system $(M, C, K)$ onto reduced coordinates $q \in \mathbb{R}^k$:

$$M_r = \Phi^T M \Phi, \qquad C_r = \Phi^T C \Phi, \qquad K_r = \Phi^T K \Phi$$

Craig–Bampton Component Mode Synthesis augments fixed-interface eigenmodes $\Phi_n$ with static constraint modes $\Psi_c = -K_{ii}^{-1}K_{ib}$.
