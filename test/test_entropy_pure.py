from quspin.basis import spin_basis_1d
from quspin.operators import hamiltonian
from quspin.tools.measurements import _ent_entropy
import numpy as np
import scipy.sparse as sp
import scipy.linalg as spla


def test_sparse_entropy_batch_size():
    # Seventeen states, but the one-site reduced matrices are only 2 by 2.
    basis = spin_basis_1d(5)
    rng = np.random.default_rng(42)
    states = rng.normal(size=(32, 17)) + 1j * rng.normal(size=(32, 17))
    states /= np.linalg.norm(states, axis=0)
    expected = basis.ent_entropy(states, sub_sys_A=[0])["Sent_A"]
    for sparse_diag in (True, False):
        result = basis.ent_entropy(
            sp.csr_matrix(states), sub_sys_A=[0], sparse_diag=sparse_diag
        )
        np.testing.assert_allclose(result["Sent_A"], expected)


def test_sparse_entropy_batch_solver_options(monkeypatch):
    # Two states with 32 by 32 reduced matrices should honor sparse_diag and maxiter.
    import quspin.basis.lattice as lattice

    basis = spin_basis_1d(10)
    states = np.random.default_rng(42).normal(size=(1024, 2))
    states /= np.linalg.norm(states, axis=0)
    calls = []
    eigsh = lattice.eigsh

    def record(matrix, **kwargs):
        calls.append((matrix.shape, kwargs["maxiter"]))
        return eigsh(matrix, **kwargs)

    monkeypatch.setattr(lattice, "eigsh", record)
    states = sp.csr_matrix(states)
    dense = basis.ent_entropy(states, sparse_diag=False)
    assert not calls
    sparse = basis.ent_entropy(states, sparse_diag=True, maxiter=500)
    assert calls and all(call == ((32, 32), 500) for call in calls)
    np.testing.assert_allclose(sparse["Sent_A"], dense["Sent_A"])


def test():
    np.set_printoptions(linewidth=10000000, precision=1)
    L = 6

    Jxz = [[1.0, i, i + 1] for i in range(L - 1)]
    hx = [[(-1) ** i * np.sqrt(2), i] for i in range(L - 1)]

    static = [["zx", Jxz], ["xz", Jxz], ["y", hx]]
    H = hamiltonian(static, [], N=L, dtype=np.complex128)
    basis = H.basis

    E, V = H.eigh()


    ########## DENSE STATE ###########

    for i in range(100):

        state = V[:, 0]
        sub_sys_A = np.random.choice(L, size=L // 2, replace=False)
        #####

        p, rdm_A, rdm_B = basis._p_pure(
            np.expand_dims(state, -1),
            sub_sys_A,
            svd_solver=spla.svd,
            svd_kwargs=dict(
                compute_uv=False,
            ),
        )
        lmbda = _ent_entropy(
            state, basis, sub_sys_A, svd_return_vec=[0, 1, 0], subsys_ordering=False
        )["lmbda"]

        np.testing.assert_allclose(
            p - lmbda**2, 0.0, atol=1e-5, err_msg="Failed lmbda^2 comparison!"
        )

        #####

        p, p_rdm_A, p_rdm_B = basis._p_pure(
            np.expand_dims(state, -1),
            sub_sys_A,
            svd_solver=spla.svd,
            svd_kwargs=dict(
                full_matrices=False,
            ),
            return_rdm="A",
        )
        Sent = _ent_entropy(
            state,
            basis,
            sub_sys_A,
            DM="chain_subsys",
            svd_return_vec=[0, 1, 0],
            subsys_ordering=False,
        )
        lmbda = Sent["lmbda"]
        rdm_A = Sent["DM_chain_subsys"]

        np.testing.assert_allclose(
            p - lmbda**2, 0.0, atol=1e-5, err_msg="Failed lmbda^2 comparison!"
        )
        np.testing.assert_allclose(
            p_rdm_A - rdm_A, 0.0, atol=1e-5, err_msg="Failed subsys_A comparison!"
        )

        #####

        p, p_rdm_A, p_rdm_B = basis._p_pure(
            np.expand_dims(state, -1),
            sub_sys_A,
            svd_solver=spla.svd,
            svd_kwargs=dict(
                full_matrices=False,
            ),
            return_rdm="B",
        )
        Sent = _ent_entropy(
            state,
            basis,
            sub_sys_A,
            DM="other_subsys",
            svd_return_vec=[0, 1, 0],
            subsys_ordering=False,
        )
        lmbda = Sent["lmbda"]
        rdm_B = Sent["DM_other_subsys"]

        np.testing.assert_allclose(
            p - lmbda**2, 0.0, atol=1e-5, err_msg="Failed lmbda^2 comparison!"
        )
        np.testing.assert_allclose(
            p_rdm_B - rdm_B, 0.0, atol=1e-5, err_msg="Failed subsys_B comparison!"
        )

        #####

        p, p_rdm_A, p_rdm_B = basis._p_pure(
            np.expand_dims(state, -1),
            sub_sys_A,
            svd_solver=spla.svd,
            svd_kwargs=dict(
                full_matrices=False,
            ),
            return_rdm="both",
        )
        Sent = _ent_entropy(
            state,
            basis,
            sub_sys_A,
            DM="both",
            svd_return_vec=[0, 1, 0],
            subsys_ordering=False,
        )
        lmbda = Sent["lmbda"]
        rdm_A = Sent["DM_chain_subsys"]
        rdm_B = Sent["DM_other_subsys"]

        np.testing.assert_allclose(
            p - lmbda**2, 0.0, atol=1e-5, err_msg="Failed lmbda^2 comparison!"
        )
        np.testing.assert_allclose(
            p_rdm_A - rdm_A, 0.0, atol=1e-5, err_msg="Failed subsys_A comparison!"
        )
        np.testing.assert_allclose(
            p_rdm_B - rdm_B, 0.0, atol=1e-5, err_msg="Failed subsys_B comparison!"
        )

        ########## MANY DENSE STATES ###########

        states = V
        sub_sys_A = [i for i in range(basis.L // 2)]

        #####

        p, rdm_A, rdm_B = basis._p_pure(
            states,
            sub_sys_A,
        )
        lmbda = _ent_entropy(
            {"V_states": states},
            basis,
            sub_sys_A,
            svd_return_vec=[0, 1, 0],
            subsys_ordering=False,
        )["lmbda"]

        # np.testing.assert_allclose(p-lmbda**2,0.0,atol=1E-5,err_msg='Failed lmbda^2 comparison!')

        #####
        p, p_rdm_A, p_rdm_B = basis._p_pure(states, sub_sys_A, return_rdm="A")
        Sent = _ent_entropy(
            {"V_states": states},
            basis,
            sub_sys_A,
            DM="chain_subsys",
            svd_return_vec=[0, 1, 0],
            subsys_ordering=False,
        )
        lmbda = Sent["lmbda"]
        rdm_A = Sent["DM_chain_subsys"]

        np.testing.assert_allclose(
            p - lmbda**2, 0.0, atol=1e-5, err_msg="Failed lmbda^2 comparison!"
        )
        np.testing.assert_allclose(
            p_rdm_A - rdm_A, 0.0, atol=1e-5, err_msg="Failed subsys_A comparison!"
        )

        #####

        p, p_rdm_A, p_rdm_B = basis._p_pure(states, sub_sys_A, return_rdm="B")
        Sent = _ent_entropy(
            {"V_states": states},
            basis,
            sub_sys_A,
            DM="other_subsys",
            svd_return_vec=[0, 1, 0],
            subsys_ordering=False,
        )
        lmbda = Sent["lmbda"]
        rdm_B = Sent["DM_other_subsys"]

        np.testing.assert_allclose(
            p - lmbda**2, 0.0, atol=1e-5, err_msg="Failed lmbda^2 comparison!"
        )
        np.testing.assert_allclose(
            p_rdm_B - rdm_B, 0.0, atol=1e-5, err_msg="Failed subsys_B comparison!"
        )

        #####

        p, p_rdm_A, rdm_B = basis._p_pure(states, sub_sys_A, return_rdm="both")
        Sent = _ent_entropy(
            {"V_states": states},
            basis,
            sub_sys_A,
            DM="both",
            svd_return_vec=[0, 1, 0],
            subsys_ordering=False,
        )
        lmbda = Sent["lmbda"]
        rdm_A = Sent["DM_chain_subsys"]
        rdm_B = Sent["DM_other_subsys"]

        np.testing.assert_allclose(
            p - lmbda**2, 0.0, atol=1e-5, err_msg="Failed lmbda^2 comparison!"
        )
        np.testing.assert_allclose(
            p_rdm_A - rdm_A, 0.0, atol=1e-5, err_msg="Failed subsys_A comparison!"
        )
        np.testing.assert_allclose(
            p_rdm_B - rdm_B, 0.0, atol=1e-5, err_msg="Failed subsys_B comparison!"
        )

        ########## SPARSE STATE ###########
        system_state = V[:, 0]
        sp_state = sp.csr_matrix(system_state).T  #  '.T' to convert to column vector

        for sparse_diag in [1, 0]:

            #####
            p, p_rdm_A, p_rdm_B = basis._p_pure_sparse(
                sp_state, sub_sys_A, sparse_diag=sparse_diag
            )
            lmbda = _ent_entropy(
                system_state,
                basis,
                sub_sys_A,
                svd_return_vec=[0, 1, 0],
                subsys_ordering=False,
            )["lmbda"]

            np.testing.assert_allclose(
                p - lmbda**2, 0.0, atol=1e-5, err_msg="Failed lmbda^2 comparison!"
            )

            #####

            p, p_rdm_A, p_rdm_B = basis._p_pure_sparse(
                sp_state, sub_sys_A, return_rdm="A", sparse_diag=sparse_diag
            )
            Sent = _ent_entropy(
                system_state,
                basis,
                sub_sys_A,
                DM="chain_subsys",
                svd_return_vec=[0, 1, 0],
                subsys_ordering=False,
            )
            lmbda = Sent["lmbda"]
            rdm_A = Sent["DM_chain_subsys"]

            np.testing.assert_allclose(
                p - lmbda**2, 0.0, atol=1e-5, err_msg="Failed lmbda^2 comparison!"
            )
            np.testing.assert_allclose(
                p_rdm_A - rdm_A, 0.0, atol=1e-5, err_msg="Failed subsys_A comparison!"
            )

            #####

            p, p_rdm_A, p_rdm_B = basis._p_pure_sparse(
                sp_state, sub_sys_A, return_rdm="B", sparse_diag=sparse_diag
            )
            Sent = _ent_entropy(
                system_state,
                basis,
                sub_sys_A,
                DM="other_subsys",
                svd_return_vec=[0, 1, 0],
                subsys_ordering=False,
            )
            lmbda = Sent["lmbda"]
            rdm_B = Sent["DM_other_subsys"]

            np.testing.assert_allclose(
                p - lmbda**2, 0.0, atol=1e-5, err_msg="Failed lmbda^2 comparison!"
            )
            np.testing.assert_allclose(
                p_rdm_B - rdm_B, 0.0, atol=1e-5, err_msg="Failed subsys_B comparison!"
            )

            #####

            p, p_rdm_A, p_rdm_B = basis._p_pure_sparse(
                sp_state, sub_sys_A, return_rdm="both", sparse_diag=sparse_diag
            )
            Sent = _ent_entropy(
                system_state,
                basis,
                sub_sys_A,
                DM="both",
                svd_return_vec=[0, 1, 0],
                subsys_ordering=False,
            )
            lmbda = Sent["lmbda"]
            rdm_A = Sent["DM_chain_subsys"]
            rdm_B = Sent["DM_other_subsys"]

            np.testing.assert_allclose(
                p - lmbda**2, 0.0, atol=1e-5, err_msg="Failed lmbda^2 comparison!"
            )
            np.testing.assert_allclose(
                p_rdm_A - rdm_A, 0.0, atol=1e-5, err_msg="Failed subsys_A comparison!"
            )
            np.testing.assert_allclose(
                p_rdm_B - rdm_B, 0.0, atol=1e-5, err_msg="Failed subsys_B comparison!"
            )


if __name__ == "__main__":
    test()