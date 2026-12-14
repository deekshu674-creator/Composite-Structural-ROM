import unittest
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
