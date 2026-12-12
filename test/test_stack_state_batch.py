import numpy as np
from scipy.linalg import expm

from quspin.basis import spin_basis_1d
from quspin.operators import hamiltonian


def test_stacked_real_hamiltonian_batched_evolution():
    basis = spin_basis_1d(2)
    h = hamiltonian(
        [["x", [[0.7, 0]]], ["zz", [[0.3, 0, 1]]]],
        [],
        basis=basis,
        dtype=np.float64,
    )
    # Two distinct complex initial states, not related by a phase.
    initial = np.array([[1, 0], [0, 1j], [2j, 0.5], [0.5, 1]], dtype=complex)
    initial /= np.linalg.norm(initial, axis=0)
    times = np.array([0.0, 0.2, 0.7])
    dense = h.toarray()
    expected = np.stack([expm(-1j * t * dense) @ initial for t in times], axis=-1)
    for iterate in (False, True):
        actual = h.evolve(
            initial, 0.0, times, stack_state=True, iterate=iterate,
            atol=1e-12, rtol=1e-12,
        )
        if iterate:
            actual = np.stack([state.copy() for state in actual], axis=-1)
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
    actual_final = h.evolve(
        initial, 0.0, times[-1], stack_state=True, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(actual_final, expected[..., -1], atol=1e-10, rtol=1e-10)
