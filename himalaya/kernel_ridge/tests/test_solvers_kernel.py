from functools import partial

import numpy as np
import pytest
import scipy.linalg
import sklearn.linear_model

from himalaya.backend import ALL_BACKENDS, set_backend
from himalaya.kernel_ridge import KERNEL_RIDGE_SOLVERS, WEIGHTED_KERNEL_RIDGE_SOLVERS
from himalaya.kernel_ridge._solvers import _weighted_kernel_ridge_gradient
from himalaya.utils import assert_array_almost_equal

KERNEL_RIDGE_SOLVERS['eigenvalues_svd'] = partial(
    KERNEL_RIDGE_SOLVERS['eigenvalues'], method="svd")


def _create_dataset(backend, intercept, many_targets=False):
    if many_targets:
        n_samples, n_targets = 10, 20
    else:
        n_samples, n_targets = 30, 3

    Xs = [
        backend.asarray(backend.randn(n_samples, n_features), backend.float64)
        for n_features in [100, 200]
    ]
    if intercept:
        Xs[0] += 1.1
        Xs[1] += 1.2

    Ks = backend.stack([backend.matmul(X, X.T) for X in Xs])
    Y = backend.asarray(backend.randn(n_samples, n_targets), backend.float64)
    dual_weights = backend.asarray(backend.randn(n_samples, n_targets),
                                   backend.float64)
    exp_deltas = backend.asarray(backend.rand(Ks.shape[0], n_targets),
                                 backend.float64)
    deltas = backend.log(exp_deltas)

    if intercept:
        Y += -8

    return Xs, Ks, Y, deltas, dual_weights


@pytest.mark.parametrize("double_K", [False, True])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_weighted_kernel_ridge_gradient(backend, double_K):
    backend = set_backend(backend)

    # Skip torch_mps backend due to float32 precision limitations in gradient computation
    if backend.name == "torch_mps":
        pytest.skip(
            "torch_mps backend has float32 precision limitations that cause "
            "gradient computation tests to fail"
        )

    _, Ks, Y, deltas, dual_weights = _create_dataset(backend, intercept=False)
    exp_deltas = backend.exp(deltas)
    alpha = 1.

    n_targets = Y.shape[1]
    grad = backend.zeros_like(dual_weights, dtype=backend.float64)
    func = backend.zeros_like(dual_weights, dtype=backend.float64,
                              shape=(n_targets))
    for tt in range(n_targets):
        K = backend.sum(
            backend.stack([K * g for K, g in zip(Ks, exp_deltas[:, tt])]), 0)
        grad[:, tt] = (backend.matmul(K, dual_weights[:, tt]) - Y[:, tt]
                       + alpha * dual_weights[:, tt])

        pred = backend.matmul(K, dual_weights[:, tt])
        func[tt] = backend.sum((pred - Y[:, tt]) ** 2, 0)
        func[tt] += alpha * (dual_weights[:, tt] @ K @ dual_weights[:, tt])

        if double_K:
            grad[:, tt] = backend.matmul(K.T, grad[:, tt])

    ########################
    grad2, func2 = _weighted_kernel_ridge_gradient(Ks, Y, dual_weights,
                                                   exp_deltas=exp_deltas,
                                                   alpha=alpha,
                                                   double_K=double_K,
                                                   return_objective=True)
    assert_array_almost_equal(grad, grad2)
    assert_array_almost_equal(func, func2)


@pytest.mark.parametrize('solver_name', WEIGHTED_KERNEL_RIDGE_SOLVERS)
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge(solver_name, backend):
    backend = set_backend(backend)

    solver = WEIGHTED_KERNEL_RIDGE_SOLVERS[solver_name]
    decimal = 3  # 1 if solver_name == "neumann_series" else 3

    Xs, Ks, Y, deltas, dual_weights = _create_dataset(backend, intercept=False)
    exp_deltas = backend.exp(deltas)

    for alpha in backend.asarray_like(backend.logspace(-2, 3, 7), Ks):
        if "eigenvalues" in solver_name:
            c2 = solver(Ks, Y, deltas, alpha=alpha)
        else:
            c2 = solver(Ks, Y, deltas, alpha=alpha, max_iter=3000, tol=1e-6)
        c2 = backend.to_gpu(c2)

        n_targets = Y.shape[1]
        for ii in range(n_targets):
            # compare dual coefficients with scipy.linalg.solve
            K = backend.matmul(Ks.T, exp_deltas[:, ii]).T
            reg = backend.asarray_like(np.eye(K.shape[0]), K) * alpha
            c1 = scipy.linalg.solve(backend.to_numpy(K + reg),
                                    backend.to_numpy(Y[:, ii]))
            assert_array_almost_equal(c1, c2[:, ii], decimal=decimal)

            if solver_name != "neumann_series":
                # compare predictions with sklearn.linear_model.Ridge
                X_scaled = backend.concatenate([
                    t * backend.sqrt(g) for t, g in zip(Xs, exp_deltas[:, ii])
                ], 1)
                prediction = backend.matmul(K, c2[:, ii])
                model = sklearn.linear_model.Ridge(
                    alpha=backend.to_numpy(alpha), solver="lsqr",
                    max_iter=1000, tol=1e-6, fit_intercept=False)
                model.fit(backend.to_numpy(X_scaled),
                          backend.to_numpy(Y[:, ii]))
                prediction_sklearn = model.predict(backend.to_numpy(X_scaled))
                assert_array_almost_equal(prediction, prediction_sklearn,
                                          decimal=decimal)


@pytest.mark.parametrize('solver_name', WEIGHTED_KERNEL_RIDGE_SOLVERS)
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_intercept(solver_name, backend):
    backend = set_backend(backend)

    solver = WEIGHTED_KERNEL_RIDGE_SOLVERS[solver_name]
    if solver_name == "neumann_series":
        pytest.skip()

    Xs, Ks, Y, deltas, dual_weights = _create_dataset(backend, intercept=True)
    exp_deltas = backend.exp(deltas)

    # torch with cuda has more limited precision in mean
    decimal = 1 if backend.name in ["torch_cuda", "torch_mps"] else 5

    for alpha in backend.asarray_like(backend.logspace(-2, 3, 7), Ks):
        if "eigenvalues" in solver_name:
            c2, i2 = solver(Ks, Y, deltas, alpha=alpha, fit_intercept=True)
        else:
            c2, i2 = solver(Ks, Y, deltas, alpha=alpha, max_iter=100, tol=1e-6,
                            fit_intercept=True)
        c2 = backend.to_gpu(c2)
        i2 = backend.to_gpu(i2)

        n_targets = Y.shape[1]
        for ii in range(n_targets):
            K = backend.matmul(Ks.T, exp_deltas[:, ii]).T
            # compare predictions with sklearn.linear_model.Ridge
            X_scaled = backend.concatenate(
                [t * backend.sqrt(g) for t, g in zip(Xs, exp_deltas[:, ii])],
                1)
            prediction = backend.matmul(K, c2[:, ii]) + i2[ii]
            model = sklearn.linear_model.Ridge(alpha=backend.to_numpy(alpha),
                                               solver="lsqr", max_iter=1000,
                                               tol=1e-6, fit_intercept=True)
            model.fit(backend.to_numpy(X_scaled), backend.to_numpy(Y[:, ii]))
            prediction_sklearn = model.predict(backend.to_numpy(X_scaled))
            assert_array_almost_equal(prediction, prediction_sklearn,
                                      decimal=decimal)


@pytest.mark.parametrize('many_targets', [False, True])
@pytest.mark.parametrize('solver_name', KERNEL_RIDGE_SOLVERS)
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_kernel_ridge(solver_name, backend, many_targets):
    backend = set_backend(backend)

    Xs, Ks, Y, deltas, dual_weights = _create_dataset(
        backend, intercept=False, many_targets=many_targets)
    alphas = backend.asarray_like(backend.logspace(-2, 5, 7), Ks)

    solver = KERNEL_RIDGE_SOLVERS[solver_name]

    deltas = deltas[:, 0]
    exp_deltas = backend.exp(deltas)
    K = backend.matmul(Ks.T, exp_deltas).T

    for alpha in alphas:
        alpha = backend.full_like(K, fill_value=alpha, shape=Y.shape[1])
        if "eigenvalues" in solver_name:
            c2 = solver(K, Y, alpha=alpha)
        else:
            c2 = solver(K, Y, alpha=alpha, max_iter=3000, tol=1e-6)
        c2 = backend.to_gpu(c2)

        n_targets = Y.shape[1]
        for ii in range(n_targets):
            # compare dual coefficients with scipy.linalg.solve
            reg = backend.asarray_like(np.eye(K.shape[0]), K) * alpha[ii]
            c1 = scipy.linalg.solve(backend.to_numpy(K + reg),
                                    backend.to_numpy(Y[:, ii]))
            assert_array_almost_equal(c1, c2[:, ii], decimal=3)

            # compare predictions with sklearn.linear_model.Ridge
            X_scaled = backend.concatenate(
                [t * backend.sqrt(g) for t, g in zip(Xs, exp_deltas)], 1)
            prediction = backend.matmul(K, c2[:, ii])
            model = sklearn.linear_model.Ridge(
                alpha=backend.to_numpy(alpha[ii]), solver="lsqr",
                max_iter=1000, tol=1e-6, fit_intercept=False)
            model.fit(backend.to_numpy(X_scaled), backend.to_numpy(Y[:, ii]))
            prediction_sklearn = model.predict(backend.to_numpy(X_scaled))
            assert_array_almost_equal(prediction, prediction_sklearn,
                                      decimal=5)


@pytest.mark.parametrize('solver_name', KERNEL_RIDGE_SOLVERS)
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_kernel_ridge_intercept(solver_name, backend):
    backend = set_backend(backend)

    Xs, Ks, Y, deltas, dual_weights = _create_dataset(backend, intercept=True)

    alphas = backend.asarray_like(backend.logspace(-2, 5, 7), Ks)

    solver = KERNEL_RIDGE_SOLVERS[solver_name]

    deltas = deltas[:, 0]
    exp_deltas = backend.exp(deltas)
    K = backend.matmul(Ks.T, exp_deltas).T

    # torch with cuda has more limited precision in mean
    decimal = 1 if backend.name in ["torch_cuda", "torch_mps"] else 5

    for alpha in alphas:
        alpha = backend.full_like(K, fill_value=alpha, shape=Y.shape[1])
        if "eigenvalues" in solver_name:
            c2, i2 = solver(K, Y, alpha=alpha, fit_intercept=True)
        else:
            c2, i2 = solver(K, Y, alpha=alpha, fit_intercept=True,
                            max_iter=100, tol=1e-5)
        c2 = backend.to_gpu(c2)
        i2 = backend.to_gpu(i2)

        n_targets = Y.shape[1]
        for ii in range(n_targets):
            # compare predictions with sklearn.linear_model.Ridge
            X_scaled = backend.concatenate(
                [t * backend.sqrt(g) for t, g in zip(Xs, exp_deltas)], 1)
            prediction = backend.matmul(K, c2[:, ii]) + i2[ii]
            model = sklearn.linear_model.Ridge(
                alpha=backend.to_numpy(alpha[ii]), solver="lsqr",
                max_iter=1000, tol=1e-6, fit_intercept=True)
            model.fit(backend.to_numpy(X_scaled), backend.to_numpy(Y[:, ii]))
            prediction_sklearn = model.predict(backend.to_numpy(X_scaled))
            assert_array_almost_equal(prediction, prediction_sklearn,
                                      decimal=decimal)


@pytest.mark.parametrize('solver_name', KERNEL_RIDGE_SOLVERS)
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_different_number_of_samples(solver_name, backend):
    backend = set_backend(backend)
    Xs, Ks, Y, deltas, dual_weights = _create_dataset(backend, intercept=False)
    solver = KERNEL_RIDGE_SOLVERS[solver_name]

    with pytest.raises(ValueError, match="same number of samples"):
        solver(Ks[0][:4], Y[:3])

    with pytest.raises(ValueError, match="Kernels must be square"):
        solver(Ks[0][:4, :3], Y[:4])


@pytest.mark.parametrize('solver_name', WEIGHTED_KERNEL_RIDGE_SOLVERS)
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_weighted_different_number_of_samples(solver_name, backend):
    backend = set_backend(backend)
    Xs, Ks, Y, deltas, dual_weights = _create_dataset(backend, intercept=False)
    solver = WEIGHTED_KERNEL_RIDGE_SOLVERS[solver_name]

    with pytest.raises(ValueError, match="same number of samples"):
        solver(Ks[:, :4], Y[:3], deltas)

    with pytest.raises(ValueError, match="Kernels must be square"):
        solver(Ks[:, :4, :3], Y[:4], deltas)


@pytest.mark.parametrize('many_targets', [False, True])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_kernel_ridge_eigenvalues_scalar_alpha(backend, many_targets):
    backend = set_backend(backend)
    _, Ks, Y, deltas, _ = _create_dataset(
        backend, intercept=False, many_targets=many_targets)
    K = backend.matmul(Ks.T, backend.exp(deltas[:, 0])).T
    solver = KERNEL_RIDGE_SOLVERS["eigenvalues"]

    w_scalar = solver(K, Y, alpha=1.5, n_targets_batch=7)
    alpha_vec = backend.full_like(K, fill_value=1.5, shape=Y.shape[1])
    w_vec = solver(K, Y, alpha=alpha_vec, n_targets_batch=7)
    assert_array_almost_equal(w_scalar, w_vec)


@pytest.mark.parametrize('method', ['eigh', 'svd'])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_kernel_ridge_eigenvalues_negative_eigenvalues(backend, method):
    backend = set_backend(backend)
    Xs, _, Y, _, _ = _create_dataset(backend, intercept=False)
    n_samples = Y.shape[0]
    # Rank-5 kernel shifted by -0.5 * I so smallest eigenvalue is exact -0.5
    K_psd = backend.matmul(Xs[0][:, :5], Xs[0][:, :5].T)
    eye = backend.asarray_like(np.eye(n_samples), K_psd)
    K_indef = K_psd - 0.5 * eye
    solver = KERNEL_RIDGE_SOLVERS["eigenvalues"]

    # 1) negative_eigenvalues="zeros" clips negative eigenvalues BEFORE inverse:
    # at alpha=0.5001, unclipped 1/(0.5001 - 0.5) = 10000 would blow up, whereas
    # clipped 1/(0.5001 + 0) matches K_psd with eigenvalues shifted by -0.5 -> clipped.
    alpha = 0.5001
    w_clipped = solver(
        K_indef, Y, alpha=alpha, method=method, negative_eigenvalues="zeros")
    evals_np, evecs_np = scipy.linalg.eigh(backend.to_numpy(K_indef))
    evals_clipped = np.clip(evals_np, 0.0, None)
    w_expected = (
        evecs_np @ ((evecs_np.T @ backend.to_numpy(Y))
                    / (evals_clipped[:, None] + alpha))
    )
    decimal = 3 if backend.name == "torch_mps" else 6
    assert_array_almost_equal(w_clipped, w_expected, decimal=decimal)

    # 2) negative_eigenvalues="nan": returns NaN only for targets with alpha < -2*min_eig (1.0)
    w_nan_all, i_nan_all = solver(
        K_indef, Y, alpha=0.2, method=method, fit_intercept=True,
        negative_eigenvalues="nan")
    assert np.all(np.isnan(backend.to_numpy(w_nan_all)))
    assert np.all(np.isnan(backend.to_numpy(i_nan_all)))

    alpha_mixed = backend.asarray_like([0.2, 2.0, 5.0], K_indef)
    w_nan_mixed = solver(
        K_indef, Y, alpha=alpha_mixed, method=method,
        negative_eigenvalues="nan")
    w_nan_np = backend.to_numpy(w_nan_mixed)
    assert np.all(np.isnan(w_nan_np[:, 0]))
    assert not np.any(np.isnan(w_nan_np[:, 1:]))

    # 3) negative_eigenvalues="error" and invalid options
    with pytest.raises(RuntimeError, match="Negative eigenvalues"):
        solver(
            K_indef, Y, alpha=2.0, method=method, negative_eigenvalues="error")

    with pytest.raises(ValueError, match="Unknown negative_eigenvalues"):
        solver(
            K_indef, Y, alpha=2.0, method=method,
            negative_eigenvalues="invalid")

    with pytest.raises(ValueError, match="Unknown method"):
        solver(K_psd, Y, alpha=1.0, method="invalid")


@pytest.mark.parametrize('method', ['eigh', 'svd'])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_kernel_ridge_eigenvalues_negative_eigenvalues_ignore(
        backend, method):
    backend = set_backend(backend)
    Xs, _, Y, _, _ = _create_dataset(backend, intercept=False)
    n_samples = Y.shape[0]
    # Rank-5 kernel shifted by -0.5 * I so smallest eigenvalue is exact -0.5
    K_psd = backend.matmul(Xs[0][:, :5], Xs[0][:, :5].T)
    eye = backend.asarray_like(np.eye(n_samples), K_psd)
    K_indef = K_psd - 0.5 * eye
    solver = KERNEL_RIDGE_SOLVERS["eigenvalues"]

    # "ignore" keeps negative eigenvalues: same as solving (K + alpha I) w = Y,
    # including for alpha < -2 * min_eig where "nan" returns NaN.
    alpha = 0.2
    w_ignore = solver(
        K_indef, Y, alpha=alpha, method=method, negative_eigenvalues="ignore")
    K_np = backend.to_numpy(K_indef)
    w_expected = np.linalg.solve(K_np + alpha * np.eye(n_samples),
                                 backend.to_numpy(Y))
    decimal = 3 if backend.name == "torch_mps" else 6
    assert_array_almost_equal(w_ignore, w_expected, decimal=decimal)


@pytest.mark.parametrize('n_targets_batch', [None, 2])
@pytest.mark.parametrize('fit_intercept', [False, True])
@pytest.mark.parametrize('method', ['auto', 'cholesky', 'eigh', 'svd'])
@pytest.mark.parametrize('deltas_kind', [
    'shared_1d', 'shared_2d', 'exact_groups', 'proportional_groups', 'unique'
])
@pytest.mark.parametrize('vector_alpha', [False, True])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_parity(
        backend, vector_alpha, deltas_kind, method, fit_intercept,
        n_targets_batch):
    from himalaya.kernel_ridge import (
        solve_weighted_kernel_ridge_conjugate_gradient,
        solve_weighted_kernel_ridge_eigenvalues,
    )
    from himalaya.kernel_ridge._solvers import _group_deltas

    backend = set_backend(backend)
    rng = np.random.RandomState(42)
    n_samples, n_targets = 24, 9
    Xs_np = [rng.randn(n_samples, n_feat) for n_feat in (30, 40, 25)]
    if fit_intercept:
        for ii, X in enumerate(Xs_np):
            X += 1.0 + 0.3 * ii
    Ks_np = np.stack([X @ X.T for X in Xs_np])
    Y_np = rng.randn(n_samples, n_targets)
    if fit_intercept:
        Y_np += -4.5

    n_kernels = len(Xs_np)
    if deltas_kind == 'shared_1d':
        deltas_np = np.log(rng.uniform(0.2, 2.0, size=(n_kernels, )))
    elif deltas_kind == 'shared_2d':
        deltas_np = np.log(rng.uniform(0.2, 2.0, size=(n_kernels, 1)))
    elif deltas_kind == 'exact_groups':
        base = np.log(rng.dirichlet([0.5] * n_kernels, size=3)).T
        group_ids = np.array([2, 0, 1, 2, 0, 0, 1, 2, 1])
        deltas_np = base[:, group_ids]
    elif deltas_kind == 'proportional_groups':
        base_gammas = rng.dirichlet([0.4] * n_kernels, size=3)
        per_target_alphas = np.logspace(-1, 3, n_targets)
        group_ids = np.array([1, 2, 0, 1, 0, 2, 1, 0, 2])
        deltas_np = (np.log(base_gammas[group_ids].T)
                     - np.log(per_target_alphas[None, :]))
        group_gammas, _, _ = _group_deltas(deltas_np)
        assert group_gammas.shape[1] == 3
    elif deltas_kind == 'unique':
        deltas_np = np.log(rng.uniform(0.1, 3.0, size=(n_kernels, n_targets)))

    if vector_alpha:
        alpha_np = np.logspace(-1, 2, n_targets)
        alpha = backend.asarray(alpha_np, dtype=backend.float64)
    else:
        alpha = 1.5

    Ks = backend.asarray(Ks_np, dtype=backend.float64)
    Y = backend.asarray(Y_np, dtype=backend.float64)
    deltas = backend.asarray(deltas_np, dtype=backend.float64)

    res_eig = solve_weighted_kernel_ridge_eigenvalues(
        Ks, Y, deltas, alpha=alpha, method=method,
        fit_intercept=fit_intercept, n_targets_batch=n_targets_batch)
    res_cg = solve_weighted_kernel_ridge_conjugate_gradient(
        Ks, Y, deltas, alpha=alpha, fit_intercept=fit_intercept,
        max_iter=3000, tol=1e-7, n_targets_batch=n_targets_batch)

    decimal_w = 3 if backend.name in ["torch_cuda", "torch_mps"] else 5
    decimal_i = 1 if backend.name in ["torch_cuda", "torch_mps"] else 5
    decimal_p = 2 if backend.name in ["torch_cuda", "torch_mps"] else 5
    if fit_intercept:
        w_eig, i_eig = res_eig
        w_cg, i_cg = res_cg
        assert_array_almost_equal(w_eig, w_cg, decimal=decimal_w)
        assert_array_almost_equal(i_eig, i_cg, decimal=decimal_i)
        exp_d = np.exp(
            deltas_np[:, None] if deltas_np.ndim == 1 else deltas_np)
        if exp_d.shape[1] == 1:
            exp_d = np.broadcast_to(exp_d, (n_kernels, n_targets))
        K_w = np.einsum("kij,kt->tij", Ks_np, exp_d)
        pred_eig = (np.einsum("tij,jt->it", K_w, backend.to_numpy(w_eig))
                    + backend.to_numpy(i_eig))
        pred_cg = (np.einsum("tij,jt->it", K_w, backend.to_numpy(w_cg))
                   + backend.to_numpy(i_cg))
        assert_array_almost_equal(pred_eig, pred_cg, decimal=decimal_p)
    else:
        assert_array_almost_equal(res_eig, res_cg, decimal=decimal_w)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_float32_float64_grouping(
        backend, dtype):
    from himalaya.kernel_ridge import (
        solve_weighted_kernel_ridge_conjugate_gradient,
        solve_weighted_kernel_ridge_eigenvalues,
    )
    from himalaya.kernel_ridge._solvers import _group_deltas

    if backend == "torch_mps" and dtype == "float64":
        pytest.skip("torch_mps does not support float64")
    backend = set_backend(backend)

    rng = np.random.RandomState(7)
    n_kernels, n_samples, n_targets = 4, 25, 16
    Xs_np = [rng.randn(n_samples, 30).astype(dtype) for _ in range(n_kernels)]
    Ks_np = np.stack([X @ X.T for X in Xs_np])
    Y_np = rng.randn(n_samples, n_targets).astype(dtype)

    # Simulate MultipleKernelRidgeCV random_search deltas = log(gamma) - log(alpha)
    gammas = rng.dirichlet([0.3] * n_kernels, size=4).astype(dtype)
    alphas = np.logspace(-2, 4, 8).astype(dtype)
    g_idx = rng.randint(0, 4, size=n_targets)
    a_idx = rng.randint(0, 8, size=n_targets)
    deltas_np = np.log(gammas[g_idx].T) - np.log(alphas[a_idx][None, :])

    # Verify proportional grouping collapses back to <= 4 groups in both float32/64
    group_gammas, _, _ = _group_deltas(deltas_np)
    assert group_gammas.shape[1] <= 4

    Ks = backend.asarray(Ks_np, dtype=dtype)
    Y = backend.asarray(Y_np, dtype=dtype)
    deltas = backend.asarray(deltas_np, dtype=dtype)

    w_default = solve_weighted_kernel_ridge_eigenvalues(
        Ks, Y, deltas, alpha=1.0)
    w_exact_tol = solve_weighted_kernel_ridge_eigenvalues(
        Ks, Y, deltas, alpha=1.0, deltas_tol=0)
    w_cg = solve_weighted_kernel_ridge_conjugate_gradient(
        Ks, Y, deltas, alpha=1.0, max_iter=3000, tol=1e-7)

    decimal = 3 if dtype == "float32" or backend.name == "torch_mps" else 5
    assert_array_almost_equal(w_default, w_exact_tol, decimal=decimal)
    assert_array_almost_equal(w_default, w_cg, decimal=decimal)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_single_kernel_and_extremes(
        backend):
    from himalaya.kernel_ridge import solve_weighted_kernel_ridge_eigenvalues

    backend = set_backend(backend)
    rng = np.random.RandomState(11)
    n_samples, n_targets = 15, 5
    X_np = rng.randn(n_samples, 25)
    Ks_np = (X_np @ X_np.T)[None]
    Y_np = rng.randn(n_samples, n_targets)

    # Single kernel with distinct delta and alpha per target
    deltas_np = np.array([[-2.0, -0.5, 0.0, 1.2, 3.0]])
    alpha_np = np.array([0.5, 1.0, 2.0, 5.0, 10.0])

    Ks = backend.asarray(Ks_np, dtype=backend.float64)
    Y = backend.asarray(Y_np, dtype=backend.float64)
    deltas = backend.asarray(deltas_np, dtype=backend.float64)
    alpha = backend.asarray(alpha_np, dtype=backend.float64)

    dec5 = 3 if backend.name == "torch_mps" else 5
    w = solve_weighted_kernel_ridge_eigenvalues(Ks, Y, deltas, alpha=alpha)
    for tt in range(n_targets):
        K_t = np.exp(deltas_np[0, tt]) * Ks_np[0]
        ref = scipy.linalg.solve(
            K_t + alpha_np[tt] * np.eye(n_samples), Y_np[:, tt])
        assert_array_almost_equal(w[:, tt], ref, decimal=dec5)

    # Very negative deltas where exp(deltas) underflows to 0: (0 + alpha I) w = Y
    Ks_32 = backend.asarray(
        np.concatenate([Ks_np, Ks_np], axis=0), dtype=backend.float32)
    Y_32 = backend.asarray(Y_np, dtype=backend.float32)
    underflow_deltas = backend.asarray(
        np.full((2, n_targets), -200.0, dtype=np.float32))
    w_zero = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_32, underflow_deltas, alpha=2.0)
    assert np.isfinite(backend.to_numpy(w_zero)).all()
    assert_array_almost_equal(w_zero, Y_np / 2.0, decimal=dec5)


def _closed_form_kernel_ridge_ref(K_uncentered_64, y_64, alpha_scalar):
    """Exact float64 reference via KernelCenterer + scipy.linalg.solve."""
    from sklearn.preprocessing import KernelCenterer

    centerer = KernelCenterer()
    K_centered = centerer.fit_transform(K_uncentered_64)
    y_mean = y_64.mean(0)
    w_ref = scipy.linalg.solve(
        K_centered + alpha_scalar * np.eye(K_uncentered_64.shape[0]),
        y_64 - y_mean,
    )
    intercept_ref = y_mean - centerer.K_fit_rows_ @ w_ref
    return w_ref, intercept_ref


def _ridgeless_kernel_ridge_ref(K_uncentered_64, y_64, alpha_scalar):
    """Exact float64 s -> +inf limit reference (ridgeless with intercept)."""
    from sklearn.preprocessing import KernelCenterer

    centerer = KernelCenterer()
    K_centered = centerer.fit_transform(K_uncentered_64)
    y_mean = y_64.mean(0)
    ev, V = np.linalg.eigh(K_centered)
    max_abs_ev = float(np.max(np.abs(ev))) if ev.size else 0.0
    tol_ev = K_uncentered_64.shape[0] * np.finfo(np.float64).eps * max_abs_ev
    zero_ev = np.abs(ev) <= tol_ev

    inv_lim = np.where(zero_ev, 1.0 / alpha_scalar, 0.0)
    pinv_lim = np.where(zero_ev, 0.0, 1.0 / np.where(zero_ev, 1.0, ev))
    uty = V.T @ (y_64 - y_mean)
    if y_64.ndim == 2:
        inv_lim = inv_lim[:, None]
        pinv_lim = pinv_lim[:, None]
    w_ref = V @ (inv_lim * uty)
    intercept_ref = y_mean - centerer.K_fit_rows_ @ (V @ (pinv_lim * uty))
    return w_ref, intercept_ref


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_validation_errors(backend):
    from himalaya.kernel_ridge import solve_weighted_kernel_ridge_eigenvalues

    backend = set_backend(backend)
    rng = np.random.RandomState(3)
    n_samples, n_targets = 8, 3
    X_np = rng.randn(n_samples, 12)
    K_pos = X_np @ X_np.T
    Ks = backend.asarray(np.stack([K_pos, K_pos]), dtype=backend.float64)
    Y = backend.asarray(rng.randn(n_samples, n_targets), dtype=backend.float64)
    deltas = backend.zeros_like(Ks, shape=(2, n_targets))

    with pytest.raises(ValueError, match="Unknown method"):
        solve_weighted_kernel_ridge_eigenvalues(
            Ks, Y, deltas, method="wrong")
    with pytest.raises(ValueError, match="Unknown negative_eigenvalues"):
        solve_weighted_kernel_ridge_eigenvalues(
            Ks, Y, deltas, negative_eigenvalues="wrong")
    with pytest.raises(ValueError, match="Inconsistent number of kernels"):
        solve_weighted_kernel_ridge_eigenvalues(
            Ks, Y, backend.zeros_like(Ks, shape=(3, n_targets)))
    with pytest.raises(ValueError, match="Inconsistent number of targets"):
        solve_weighted_kernel_ridge_eigenvalues(
            Ks, Y, backend.zeros_like(Ks, shape=(2, n_targets + 1)))
    with pytest.raises(ValueError, match="Inconsistent number of targets"):
        solve_weighted_kernel_ridge_eigenvalues(
            Ks, Y, deltas,
            alpha=backend.ones_like(Y, shape=(n_targets + 1, )))
    with pytest.raises(ValueError, match="n_targets_batch must be > 0"):
        solve_weighted_kernel_ridge_eigenvalues(
            Ks, Y, deltas, n_targets_batch=0)
    with pytest.raises(ValueError, match="deltas_tol must be >= 0"):
        solve_weighted_kernel_ridge_eigenvalues(
            Ks, Y, deltas, deltas_tol=-1.0)


@pytest.mark.parametrize('method', ['auto', 'cholesky', 'eigh', 'svd'])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_negative_eigenvalues(
        backend, method):
    from himalaya.kernel_ridge import solve_weighted_kernel_ridge_eigenvalues

    backend = set_backend(backend)
    dec5 = 3 if backend.name == "torch_mps" else 5
    dec_i = 2 if backend.name in ["torch_cuda", "torch_mps"] else 5
    rng = np.random.RandomState(3)
    n_samples, n_targets = 8, 3
    X_np = rng.randn(n_samples, 12)
    K_pos = X_np @ X_np.T
    # Indefinite symmetric kernel with smallest eigenvalue around -2.0
    K_indef = K_pos - 3.0 * np.eye(n_samples)
    Ks_np = np.stack([K_indef, K_pos])
    Y_np = rng.randn(n_samples, n_targets) + 2.5
    deltas_np = np.array([[2.0, 2.0, 0.0], [-5.0, -5.0, 2.0]])

    Ks = backend.asarray(Ks_np, dtype=backend.float64)
    Y = backend.asarray(Y_np, dtype=backend.float64)
    deltas = backend.asarray(deltas_np, dtype=backend.float64)

    with pytest.raises(RuntimeError, match="Negative eigenvalues"):
        solve_weighted_kernel_ridge_eigenvalues(
            Ks, Y, deltas, alpha=1.0, method=method,
            negative_eigenvalues="error")

    # Zero-scale (-inf) targets on an indefinite kernel must NOT raise
    d_neginf = backend.asarray(
        np.full((2, n_targets), -np.inf), dtype=backend.float64)
    w_zscale = solve_weighted_kernel_ridge_eigenvalues(
        Ks, Y, d_neginf, alpha=2.0, method=method,
        negative_eigenvalues="error")
    assert_array_almost_equal(w_zscale, Y_np / 2.0, decimal=dec5)

    # negative_eigenvalues="zeros" vs independent eigen-clamped reference
    w_zeros = solve_weighted_kernel_ridge_eigenvalues(
        Ks, Y, deltas, alpha=1.0, method=method, negative_eigenvalues="zeros")
    assert np.isfinite(backend.to_numpy(w_zeros)).all()
    for tt in range(n_targets):
        K_t = (np.exp(deltas_np[0, tt]) * Ks_np[0]
               + np.exp(deltas_np[1, tt]) * Ks_np[1])
        ev_t, V_t = np.linalg.eigh(K_t)
        ev_clamped = np.maximum(ev_t, 0.0)
        ref_zeros = V_t @ ((V_t.T @ Y_np[:, tt]) / (ev_clamped + 1.0))
        assert_array_almost_equal(w_zeros[:, tt], ref_zeros, decimal=dec5)

    # negative_eigenvalues="nan" (fit_intercept=False & True): target 0 is NaN,
    # well-regularized target 1 retains negative modes, PSD target 2 is exact.
    alpha_vec_np = np.array([0.1, 1000.0, 0.1])
    alpha_vec = backend.asarray(alpha_vec_np, dtype=backend.float64)
    w_nan = backend.to_numpy(solve_weighted_kernel_ridge_eigenvalues(
        Ks, Y, deltas, alpha=alpha_vec, method=method,
        negative_eigenvalues="nan"))
    assert np.isnan(w_nan[:, 0]).all()
    for tt in (1, 2):
        K_t = (np.exp(deltas_np[0, tt]) * Ks_np[0]
               + np.exp(deltas_np[1, tt]) * Ks_np[1])
        ref_exact = scipy.linalg.solve(
            K_t + alpha_vec_np[tt] * np.eye(n_samples), Y_np[:, tt])
        assert_array_almost_equal(w_nan[:, tt], ref_exact, decimal=dec5)

    w_nan_fi, i_nan_fi = solve_weighted_kernel_ridge_eigenvalues(
        Ks, Y, deltas, alpha=alpha_vec, method=method, fit_intercept=True,
        negative_eigenvalues="nan")
    w_nan_fi_np = backend.to_numpy(w_nan_fi)
    i_nan_fi_np = backend.to_numpy(i_nan_fi)
    assert np.isnan(w_nan_fi_np[:, 0]).all()
    assert np.isnan(i_nan_fi_np[0])
    for tt in (1, 2):
        K_t = (np.exp(deltas_np[0, tt]) * Ks_np[0]
               + np.exp(deltas_np[1, tt]) * Ks_np[1])
        w_ref_fi, i_ref_fi = _closed_form_kernel_ridge_ref(
            K_t, Y_np[:, tt], alpha_vec_np[tt])
        assert_array_almost_equal(w_nan_fi_np[:, tt], w_ref_fi, decimal=dec5)
        assert_array_almost_equal(i_nan_fi_np[tt], i_ref_fi, decimal=dec_i)

    # negative_eigenvalues="ignore" (fit_intercept=False & True): keeps
    # negative eigenvalues for all targets, matching direct (K + alpha I)^-1 Y
    # even when alpha < -2 * min_ev (target 0).
    w_ign = backend.to_numpy(solve_weighted_kernel_ridge_eigenvalues(
        Ks, Y, deltas, alpha=alpha_vec, method=method,
        negative_eigenvalues="ignore"))
    w_ign_fi, i_ign_fi = solve_weighted_kernel_ridge_eigenvalues(
        Ks, Y, deltas, alpha=alpha_vec, method=method, fit_intercept=True,
        negative_eigenvalues="ignore")
    w_ign_fi_np = backend.to_numpy(w_ign_fi)
    i_ign_fi_np = backend.to_numpy(i_ign_fi)
    for tt in range(n_targets):
        K_t = (np.exp(deltas_np[0, tt]) * Ks_np[0]
               + np.exp(deltas_np[1, tt]) * Ks_np[1])
        ref_exact = scipy.linalg.solve(
            K_t + alpha_vec_np[tt] * np.eye(n_samples), Y_np[:, tt])
        assert_array_almost_equal(w_ign[:, tt], ref_exact, decimal=dec5)
        w_ref_fi, i_ref_fi = _closed_form_kernel_ridge_ref(
            K_t, Y_np[:, tt], alpha_vec_np[tt])
        assert_array_almost_equal(w_ign_fi_np[:, tt], w_ref_fi, decimal=dec5)
        assert_array_almost_equal(i_ign_fi_np[tt], i_ref_fi, decimal=dec_i)


@pytest.mark.parametrize('method', ['eigh', 'svd'])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_svd_tied_singular_values(
        backend, method):
    from himalaya.kernel_ridge import solve_weighted_kernel_ridge_eigenvalues
    from himalaya.kernel_ridge._solvers import _eigh_from_svd

    backend = set_backend(backend)
    dec5 = 3 if backend.name == "torch_mps" else 5
    rng = np.random.RandomState(42)
    Y_deg_np = rng.randn(4, 2)
    Y_deg = backend.asarray(Y_deg_np, dtype=backend.float64)
    d_deg = backend.asarray(np.zeros((1, 2)), dtype=backend.float64)

    # Tied +sigma/-sigma singular values (seeds 5, 11 mix +2/-2 by small angles)
    # plus a 3-way near-tie [2.00005, 2.0, -2.0, 1.0].
    for seed, evs in [
        (3, [3.0, 2.0, -2.0, 1.0]),
        (5, [3.0, 2.0, -2.0, 1.0]),
        (11, [3.0, 2.0, -2.0, 1.0]),
        (7, [2.00005, 2.0, -2.0, 1.0]),
    ]:
        Q_orth, _ = np.linalg.qr(np.random.RandomState(seed).randn(4, 4))
        K_deg_np = Q_orth @ np.diag(evs) @ Q_orth.T
        K_deg_np = 0.5 * (K_deg_np + K_deg_np.T)
        Ks_deg = backend.asarray(K_deg_np[None], dtype=backend.float64)

        if method == "svd":
            ev_rec, V_rec = _eigh_from_svd(Ks_deg[0])
            ev_rec_np, V_rec_np = (
                backend.to_numpy(ev_rec), backend.to_numpy(V_rec))
            K_rec = (V_rec_np * ev_rec_np) @ V_rec_np.T
            assert_array_almost_equal(K_rec, K_deg_np, decimal=dec5)
            assert_array_almost_equal(
                V_rec_np.T @ V_rec_np, np.eye(4), decimal=dec5)

        with pytest.raises(RuntimeError, match="Negative eigenvalues"):
            solve_weighted_kernel_ridge_eigenvalues(
                Ks_deg, Y_deg, d_deg, alpha=1.0, method=method,
                negative_eigenvalues="error")

        w_deg_z = solve_weighted_kernel_ridge_eigenvalues(
            Ks_deg, Y_deg, d_deg, alpha=1.0, method=method,
            negative_eigenvalues="zeros")
        ev_d, V_d = np.linalg.eigh(K_deg_np)
        ref_deg_z = V_d @ (
            (V_d.T @ Y_deg_np) / (np.maximum(ev_d, 0.0)[:, None] + 1.0))
        assert_array_almost_equal(w_deg_z, ref_deg_z, decimal=dec5)

        # alpha=10.0 > 2 * |-2.0|: retains the -2.0 eigenvalue
        w_deg_nan = solve_weighted_kernel_ridge_eigenvalues(
            Ks_deg, Y_deg, d_deg, alpha=10.0, method=method,
            negative_eigenvalues="nan")
        ref_deg_exact = scipy.linalg.solve(
            K_deg_np + 10.0 * np.eye(4), Y_deg_np)
        assert_array_almost_equal(w_deg_nan, ref_deg_exact, decimal=dec5)


@pytest.mark.parametrize('method', ['auto', 'cholesky', 'eigh', 'svd'])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_alpha_dtype_mismatch(
        backend, method):
    from himalaya.kernel_ridge import (
        solve_weighted_kernel_ridge_conjugate_gradient,
        solve_weighted_kernel_ridge_eigenvalues,
    )

    backend = set_backend(backend)
    dec4 = 3 if backend.name in ["torch_cuda", "torch_mps"] else 4
    dec_i = 2 if backend.name in ["torch_cuda", "torch_mps"] else 3
    rng = np.random.RandomState(19)
    n_samples, n_targets = 16, 4
    X0_np = rng.randn(n_samples, 6) + 1.5
    X1_np = rng.randn(n_samples, 6) - 0.8
    Ks_64_np = np.stack([X0_np @ X0_np.T, X1_np @ X1_np.T])
    Y_64_np = rng.randn(n_samples, n_targets) + 3.2

    Ks_32_np = Ks_64_np.astype(np.float32)
    Y_32_np = Y_64_np.astype(np.float32)
    Ks_32 = backend.asarray(Ks_32_np, dtype=backend.float32)
    Y_32 = backend.asarray(Y_32_np, dtype=backend.float32)
    deltas_finite_np = rng.randn(2, n_targets).astype(np.float32)
    deltas_32 = backend.asarray(deltas_finite_np, dtype=backend.float32)
    alpha_64_np = np.logspace(0, 2, n_targets)  # float64 numpy array

    w_direct = np.empty_like(Y_64_np)
    i_direct = np.empty(n_targets, dtype=np.float64)
    pred_direct = np.empty_like(Y_64_np)
    for tt in range(n_targets):
        K_t = (np.exp(deltas_finite_np[0, tt].astype(np.float64)) * Ks_64_np[0]
               + np.exp(deltas_finite_np[1, tt].astype(np.float64))
               * Ks_64_np[1])
        w_t, i_t = _closed_form_kernel_ridge_ref(
            K_t, Y_64_np[:, tt], alpha_64_np[tt])
        w_direct[:, tt] = w_t
        i_direct[tt] = i_t
        pred_direct[:, tt] = K_t @ w_t + i_t

    w_32, i_32 = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_32, deltas_32, alpha=alpha_64_np, method=method,
        fit_intercept=True)
    w_cg, i_cg = solve_weighted_kernel_ridge_conjugate_gradient(
        Ks_32, Y_32, deltas_32, alpha=alpha_64_np, fit_intercept=True,
        max_iter=3000, tol=1e-6)

    w_32_np = backend.to_numpy(w_32)
    i_32_np = backend.to_numpy(i_32)
    assert_array_almost_equal(w_32_np, w_direct, decimal=dec4)
    assert_array_almost_equal(i_32_np, i_direct, decimal=dec_i)
    assert_array_almost_equal(w_32, w_cg, decimal=dec4)
    assert_array_almost_equal(i_32, i_cg, decimal=dec_i)

    exp_d_32 = np.exp(deltas_finite_np)
    i_from_w = (
        Y_32_np.mean(0) - ((Ks_32_np.mean(1) @ w_32_np) * exp_d_32).sum(0))
    assert_array_almost_equal(i_32_np, i_from_w, decimal=dec4)

    K_weighted_32 = np.einsum("kij,kt->tij", Ks_32_np, exp_d_32)
    pred_32 = np.einsum("tij,jt->it", K_weighted_32, w_32_np) + i_32_np
    pred_cg = (
        np.einsum("tij,jt->it", K_weighted_32, backend.to_numpy(w_cg))
        + backend.to_numpy(i_cg)
    )
    assert_array_almost_equal(pred_32, pred_direct, decimal=3)
    assert_array_almost_equal(pred_32, pred_cg, decimal=3)

    # Single-group (1D deltas) with 1D and 0D float64 numpy alpha arrays
    d_1d_32 = backend.asarray(
        np.array([0.3, -0.4], dtype=np.float32), dtype=backend.float32)
    K_1g = (np.exp(np.float32(0.3).astype(np.float64)) * Ks_64_np[0]
            + np.exp(np.float32(-0.4).astype(np.float64)) * Ks_64_np[1])
    for alpha_in in (alpha_64_np, np.array(2.5, dtype=np.float64)):
        w_1g, i_1g = solve_weighted_kernel_ridge_eigenvalues(
            Ks_32, Y_32, d_1d_32, alpha=alpha_in, method=method,
            fit_intercept=True, n_targets_batch=2)
        for tt in range(n_targets):
            a_t = float(alpha_in) if alpha_in.ndim == 0 else alpha_in[tt]
            w_r, i_r = _closed_form_kernel_ridge_ref(K_1g, Y_64_np[:, tt], a_t)
            assert_array_almost_equal(
                backend.to_numpy(w_1g)[:, tt], w_r, decimal=dec4)
            assert_array_almost_equal(
                backend.to_numpy(i_1g)[tt], i_r, decimal=dec_i)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_nonfinite_deltas(backend):
    from himalaya.kernel_ridge import solve_weighted_kernel_ridge_eigenvalues

    backend = set_backend(backend)
    dec4 = 3 if backend.name in ["torch_cuda", "torch_mps"] else 4
    dec_i = 2 if backend.name in ["torch_cuda", "torch_mps"] else 3
    rng = np.random.RandomState(19)
    n_samples, n_targets = 16, 6
    X0_np = rng.randn(n_samples, 6) + 1.5
    X1_np = rng.randn(n_samples, 6) - 0.8
    Ks_64_np = np.stack([X0_np @ X0_np.T, X1_np @ X1_np.T])
    Y_64_np = rng.randn(n_samples, n_targets) + 3.2
    Ks_32 = backend.asarray(Ks_64_np.astype(np.float32), dtype=backend.float32)
    Y_32 = backend.asarray(Y_64_np.astype(np.float32), dtype=backend.float32)

    # Cols: [+inf,0], [+inf,+inf], [0,-inf], [-inf,-inf], [NaN,0], [+inf,NaN]
    deltas_nonfinite = backend.asarray(
        np.array([
            [np.inf, np.inf, 0.0, -np.inf, np.nan, np.inf],
            [0.0, np.inf, -np.inf, -np.inf, 0.0, np.nan],
        ], dtype=np.float32),
        dtype=backend.float32,
    )
    alpha_val = 2.0
    w_nf, i_nf = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_32, deltas_nonfinite, alpha=alpha_val, fit_intercept=True)
    w_nf_np = backend.to_numpy(w_nf)
    i_nf_np = backend.to_numpy(i_nf)

    assert np.isfinite(w_nf_np[:, :4]).all()
    assert np.isfinite(i_nf_np[:4]).all()
    assert np.isnan(w_nf_np[:, 4:]).all()
    assert np.isnan(i_nf_np[4:]).all()

    for col, K_lim in [(0, Ks_64_np[0]), (1, 0.5 * (Ks_64_np[0] + Ks_64_np[1]))]:
        w_ref, i_ref = _ridgeless_kernel_ridge_ref(
            K_lim, Y_64_np[:, col], alpha_val)
        assert_array_almost_equal(w_nf_np[:, col], w_ref, decimal=3)
        assert_array_almost_equal(i_nf_np[col], i_ref, decimal=dec_i)
        assert not np.allclose(
            w_nf_np[:, col], (Y_64_np[:, col] - Y_64_np[:, col].mean()) / alpha_val,
            atol=1e-2)

    w_c2, i_c2 = _closed_form_kernel_ridge_ref(
        Ks_64_np[0], Y_64_np[:, 2], alpha_val)
    assert_array_almost_equal(w_nf_np[:, 2], w_c2, decimal=dec4)
    assert_array_almost_equal(i_nf_np[2], i_c2, decimal=dec_i)

    assert_array_almost_equal(
        w_nf_np[:, 3],
        (Y_64_np[:, 3] - Y_64_np[:, 3].mean()) / alpha_val,
        decimal=dec4,
    )
    assert_array_almost_equal(i_nf_np[3], Y_64_np[:, 3].mean(), decimal=dec4)

    # Scale-invariance when ||K_g||_2 << n_samples * eps (e.g. Ks scaled 1e-9)
    Ks_tiny = backend.asarray(
        (Ks_64_np * 1e-9).astype(np.float32), dtype=backend.float32)
    d_shared_inf = backend.asarray(
        np.array([[np.inf], [0.0]], dtype=np.float32), dtype=backend.float32)
    w_tiny, i_tiny = solve_weighted_kernel_ridge_eigenvalues(
        Ks_tiny, Y_32, d_shared_inf, alpha=alpha_val, fit_intercept=True)
    w_r0, i_r0 = _ridgeless_kernel_ridge_ref(
        Ks_64_np[0], Y_64_np[:, 0], alpha_val)
    assert_array_almost_equal(backend.to_numpy(w_tiny)[:, 0], w_r0, decimal=3)
    assert_array_almost_equal(backend.to_numpy(i_tiny)[0], i_r0, decimal=dec_i)

    # Full-rank SPD kernel (no zero eigenvalues) with 1D +inf and 1D NaN deltas
    Ks_spd = backend.asarray(
        (Ks_64_np[:1] + 5.0 * np.eye(n_samples)[None]).astype(np.float32),
        dtype=backend.float32,
    )
    alpha_vec = np.logspace(0, 2, n_targets)
    w_spd_inf = solve_weighted_kernel_ridge_eigenvalues(
        Ks_spd, Y_32,
        backend.asarray(np.array([np.inf], dtype=np.float32)),
        alpha=alpha_vec, fit_intercept=False)
    assert_array_almost_equal(
        w_spd_inf, np.zeros_like(Y_64_np, dtype=np.float32), decimal=dec4)
    w_spd_nan, i_spd_nan = solve_weighted_kernel_ridge_eigenvalues(
        Ks_spd, Y_32,
        backend.asarray(np.array([np.nan], dtype=np.float32)),
        alpha=alpha_vec, fit_intercept=True)
    assert np.isnan(backend.to_numpy(w_spd_nan)).all()
    assert np.isnan(backend.to_numpy(i_spd_nan)).all()


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_overflow_intercept(backend):
    from himalaya.kernel_ridge import solve_weighted_kernel_ridge_eigenvalues

    backend = set_backend(backend)
    dec4 = 3 if backend.name in ["torch_cuda", "torch_mps"] else 4
    dec_i = 2 if backend.name in ["torch_cuda", "torch_mps"] else 3
    rng = np.random.RandomState(19)
    n_samples, n_targets = 16, 4
    X0_np = rng.randn(n_samples, 6) + 1.5
    X1_np = rng.randn(n_samples, 6) - 0.8
    Ks_64_np = np.stack([X0_np @ X0_np.T, X1_np @ X1_np.T])
    Y_64_np = rng.randn(n_samples, n_targets) + 3.2
    Ks_32 = backend.asarray(Ks_64_np.astype(np.float32), dtype=backend.float32)
    Y_32 = backend.asarray(Y_64_np.astype(np.float32), dtype=backend.float32)
    alpha_val = 2.0

    # Single group (gammas = [0.5, 0.5]) mixing overflow, finite, underflow, NaN
    deltas_same_group = backend.asarray(
        np.array([
            [100.0, 0.0, -200.0, np.nan],
            [100.0, 0.0, -200.0, 0.0],
        ], dtype=np.float32))
    w_sg, i_sg = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_32, deltas_same_group, alpha=alpha_val, fit_intercept=True)
    w_sg_np = backend.to_numpy(w_sg)
    i_sg_np = backend.to_numpy(i_sg)
    assert np.isnan(w_sg_np[:, 3]).all()
    assert np.isnan(i_sg_np[3])

    w_sg0, i_sg0 = _ridgeless_kernel_ridge_ref(
        0.5 * (Ks_64_np[0] + Ks_64_np[1]), Y_64_np[:, 0], alpha_val)
    assert_array_almost_equal(w_sg_np[:, 0], w_sg0, decimal=3)
    assert_array_almost_equal(i_sg_np[0], i_sg0, decimal=dec_i)

    w_sg1, i_sg1 = _closed_form_kernel_ridge_ref(
        Ks_64_np[0] + Ks_64_np[1], Y_64_np[:, 1], alpha_val)
    assert_array_almost_equal(w_sg_np[:, 1], w_sg1, decimal=dec4)
    assert_array_almost_equal(i_sg_np[1], i_sg1, decimal=dec_i)

    assert_array_almost_equal(
        w_sg_np[:, 2],
        (Y_64_np[:, 2] - Y_64_np[:, 2].mean()) / alpha_val,
        decimal=dec4,
    )
    assert_array_almost_equal(i_sg_np[2], Y_64_np[:, 2].mean(), decimal=dec4)

    # Multi-group overflow across targets with and without target batching
    deltas_multi = backend.asarray(
        np.array([
            [100.0, 0.0, 0.5, 100.0],
            [0.0, 100.0, -0.3, 0.0],
        ], dtype=np.float32))
    w_m0, i_m0 = _ridgeless_kernel_ridge_ref(
        Ks_64_np[0], Y_64_np[:, 0], alpha_val)
    w_m1, i_m1 = _ridgeless_kernel_ridge_ref(
        Ks_64_np[1], Y_64_np[:, 1], alpha_val)
    K_m2 = (np.exp(np.float32(0.5).astype(np.float64)) * Ks_64_np[0]
            + np.exp(np.float32(-0.3).astype(np.float64)) * Ks_64_np[1])
    w_m2, i_m2 = _closed_form_kernel_ridge_ref(K_m2, Y_64_np[:, 2], alpha_val)
    w_m3, i_m3 = _ridgeless_kernel_ridge_ref(
        Ks_64_np[0], Y_64_np[:, 3], alpha_val)
    for batch_sz in (None, 2):
        w_ovf, i_ovf = solve_weighted_kernel_ridge_eigenvalues(
            Ks_32, Y_32, deltas_multi, alpha=alpha_val, fit_intercept=True,
            n_targets_batch=batch_sz)
        w_ovf_np = backend.to_numpy(w_ovf)
        i_ovf_np = backend.to_numpy(i_ovf)
        for col, (w_r, i_r) in enumerate(
                [(w_m0, i_m0), (w_m1, i_m1), (w_m2, i_m2), (w_m3, i_m3)]):
            assert_array_almost_equal(w_ovf_np[:, col], w_r, decimal=3)
            assert_array_almost_equal(i_ovf_np[col], i_r, decimal=dec_i)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_many_groups_batching(backend):
    from himalaya.kernel_ridge import (
        solve_weighted_kernel_ridge_conjugate_gradient,
        solve_weighted_kernel_ridge_eigenvalues,
    )

    backend = set_backend(backend)
    dec4 = 3 if backend.name in ["torch_cuda", "torch_mps"] else 4
    rng = np.random.RandomState(19)
    n_samples = 16
    X0_np = rng.randn(n_samples, 6) + 1.5
    X1_np = rng.randn(n_samples, 6) - 0.8
    Ks_32_np = np.stack([X0_np @ X0_np.T, X1_np @ X1_np.T]).astype(np.float32)
    Ks_32 = backend.asarray(Ks_32_np, dtype=backend.float32)

    # 35 groups across 50 targets: first 3 groups each contain 6 targets (so
    # n_targets_batch=3 splits them), plus 32 singleton groups.
    n_unique_groups = 35
    base_deltas = rng.uniform(-1.5, 1.5, size=(2, n_unique_groups))
    group_assign = np.concatenate([
        np.repeat(np.arange(3), 6),
        np.arange(3, n_unique_groups),
    ])
    rng.shuffle(group_assign)
    n_many = len(group_assign)
    scale_shifts = rng.uniform(-0.5, 0.5, size=(1, n_many))
    deltas_many_np = (
        base_deltas[:, group_assign] + scale_shifts).astype(np.float32)
    deltas_many = backend.asarray(deltas_many_np, dtype=backend.float32)
    Y_many = backend.asarray(
        rng.randn(n_samples, n_many) + 2.0, dtype=backend.float32)
    alpha_many = np.logspace(0, 2, n_many)

    w_batched, i_batched = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_many, deltas_many, alpha=alpha_many, fit_intercept=True,
        n_targets_batch=3)
    w_full, i_full = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_many, deltas_many, alpha=alpha_many, fit_intercept=True,
        n_targets_batch=None)
    assert_array_almost_equal(w_batched, w_full, decimal=dec4)
    assert_array_almost_equal(i_batched, i_full, decimal=dec4)

    w_cg, i_cg = solve_weighted_kernel_ridge_conjugate_gradient(
        Ks_32, Y_many, deltas_many, alpha=alpha_many, fit_intercept=True,
        max_iter=3000, tol=1e-6, n_targets_batch=3)
    assert_array_almost_equal(w_batched, w_cg, decimal=3)
    assert_array_almost_equal(i_batched, i_cg, decimal=2)

    K_many_32 = np.einsum("kij,kt->tij", Ks_32_np, np.exp(deltas_many_np))
    pred_batched = (
        np.einsum("tij,jt->it", K_many_32, backend.to_numpy(w_batched))
        + backend.to_numpy(i_batched)
    )
    pred_cg = (
        np.einsum("tij,jt->it", K_many_32, backend.to_numpy(w_cg))
        + backend.to_numpy(i_cg)
    )
    assert_array_almost_equal(pred_batched, pred_cg, decimal=3)


@pytest.mark.parametrize('fit_intercept', [False, True])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_cholesky_and_asymptotic(
        backend, fit_intercept):
    from himalaya.kernel_ridge import solve_weighted_kernel_ridge_eigenvalues

    backend = set_backend(backend)
    dec3 = 2 if backend.name in ["torch_cuda", "torch_mps"] else 3
    dec_i = 2 if backend.name in ["torch_cuda", "torch_mps"] else 3
    rng = np.random.RandomState(31)
    n_samples, n_targets = 16, 9
    X0_np = rng.randn(n_samples, 24)
    X1_np = rng.randn(n_samples, 24)
    if fit_intercept:
        X0_np += 1.2
        X1_np -= 0.7
    else:
        X0_np -= X0_np.mean(0, keepdims=True)
        X1_np -= X1_np.mean(0, keepdims=True)
    Ks_64_np = np.stack([
        X0_np @ X0_np.T + 0.5 * np.eye(n_samples),
        X1_np @ X1_np.T + 0.5 * np.eye(n_samples),
    ])
    Y_64_np = rng.randn(n_samples, n_targets)
    if fit_intercept:
        Y_64_np += 2.5
    else:
        Y_64_np -= Y_64_np.mean(0, keepdims=True)

    Ks_32 = backend.asarray(Ks_64_np.astype(np.float32), dtype=backend.float32)
    Y_32_np = Y_64_np.astype(np.float32)
    Y_32 = backend.asarray(Y_32_np, dtype=backend.float32)

    # Cols 0..2: same group with 3 distinct scales (batch_size=2 splits shift 0)
    # Col 3: subnormal/extreme negative scale (-100), finite alpha
    # Col 4: moderate deltas with huge alpha=1e18 (asymptotic shift shortcut)
    # Col 5: raw -inf in one kernel [0, -inf]
    # Col 6: np.nan_to_num([-inf, 0]) in float32 (production MKR-CV refit)
    # Col 7: all -inf [-inf, -inf]
    # Col 8: NaN entry
    neg_inf_f32 = np.float32(np.nan_to_num(np.float32(-np.inf)))
    deltas_np = np.array([
        [0.0, -2.0, -4.0, -100.0, 0.0, 0.0, float(neg_inf_f32), -np.inf,
         np.nan],
        [-0.5, -2.5, -4.5, -100.0, -0.5, -np.inf, 0.0, -np.inf, 0.0],
    ], dtype=np.float32)
    alpha_np = np.array(
        [1.0, 1.0, 1.0, 2.0, 1e18, 2.0, 2.0, 2.0, 1.0], dtype=np.float64)
    deltas_32 = backend.asarray(deltas_np, dtype=backend.float32)

    for method in ("auto", "cholesky"):
        for batch_sz in (None, 2):
            res_c = solve_weighted_kernel_ridge_eigenvalues(
                Ks_32, Y_32, deltas_32, alpha=alpha_np, method=method,
                fit_intercept=fit_intercept, n_targets_batch=batch_sz)
            res_e = solve_weighted_kernel_ridge_eigenvalues(
                Ks_32, Y_32, deltas_32, alpha=alpha_np, method="eigh",
                fit_intercept=fit_intercept, n_targets_batch=batch_sz)
            if fit_intercept:
                w_c, i_c = res_c
                w_e, i_e = res_e
                w_c_np, i_c_np = backend.to_numpy(w_c), backend.to_numpy(i_c)
                w_e_np, i_e_np = backend.to_numpy(w_e), backend.to_numpy(i_e)
                assert_array_almost_equal(w_c_np[:, :8], w_e_np[:, :8],
                                          decimal=dec3)
                assert_array_almost_equal(i_c_np[:8], i_e_np[:8],
                                          decimal=dec_i)
                assert np.isnan(w_c_np[:, 8]).all()
                assert np.isnan(i_c_np[8])
            else:
                w_c_np = backend.to_numpy(res_c)
                w_e_np = backend.to_numpy(res_e)
                assert_array_almost_equal(w_c_np[:, :8], w_e_np[:, :8],
                                          decimal=dec3)
                assert np.isnan(w_c_np[:, 8]).all()

            # Check non-asymptotic finite cols against float64 exact solve
            for col in (0, 1, 2, 5, 6):
                K_t = (
                    np.exp(deltas_np[0, col].astype(np.float64)) * Ks_64_np[0]
                    + np.exp(deltas_np[1, col].astype(np.float64))
                    * Ks_64_np[1])
                if fit_intercept:
                    w_ref, i_ref = _closed_form_kernel_ridge_ref(
                        K_t, Y_64_np[:, col], alpha_np[col])
                    assert_array_almost_equal(w_c_np[:, col], w_ref,
                                              decimal=dec3)
                    assert_array_almost_equal(i_c_np[col], i_ref,
                                              decimal=dec_i)
                else:
                    w_ref = scipy.linalg.solve(
                        K_t + alpha_np[col] * np.eye(n_samples),
                        Y_64_np[:, col])
                    assert_array_almost_equal(w_c_np[:, col], w_ref,
                                              decimal=dec3)

            # Check asymptotic / zero-scale cols (3, 4, 7): w = Y / alpha
            for col in (3, 4, 7):
                if fit_intercept:
                    y_c = Y_32_np[:, col] - Y_32_np[:, col].mean()
                    assert_array_almost_equal(
                        w_c_np[:, col], y_c / alpha_np[col], decimal=dec3)
                    assert_array_almost_equal(
                        i_c_np[col], Y_32_np[:, col].mean(), decimal=dec_i)
                else:
                    assert_array_almost_equal(
                        w_c_np[:, col], Y_32_np[:, col] / alpha_np[col],
                        decimal=dec3)

    # Contiguous single-group 1D deltas path with target batching
    d_1d = backend.asarray(
        np.array([0.2, -0.3], dtype=np.float32), dtype=backend.float32)
    for batch_sz in (None, 3):
        res_1d_c = solve_weighted_kernel_ridge_eigenvalues(
            Ks_32, Y_32, d_1d, alpha=1.5, method="cholesky",
            fit_intercept=fit_intercept, n_targets_batch=batch_sz)
        res_1d_e = solve_weighted_kernel_ridge_eigenvalues(
            Ks_32, Y_32, d_1d, alpha=1.5, method="eigh",
            fit_intercept=fit_intercept, n_targets_batch=batch_sz)
        if fit_intercept:
            assert_array_almost_equal(res_1d_c[0], res_1d_e[0], decimal=dec3)
            assert_array_almost_equal(res_1d_c[1], res_1d_e[1], decimal=dec_i)
        else:
            assert_array_almost_equal(res_1d_c, res_1d_e, decimal=dec3)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_cost_model_dispatch(
        backend, monkeypatch):
    from himalaya.kernel_ridge import _solvers
    from himalaya.kernel_ridge import solve_weighted_kernel_ridge_eigenvalues

    backend = set_backend(backend)
    dec3 = 2 if backend.name in ["torch_cuda", "torch_mps"] else 3
    rng = np.random.RandomState(53)
    n_samples = 72
    X0_np = rng.randn(n_samples, 90)
    X1_np = rng.randn(n_samples, 90)
    Ks_np = np.stack([
        (X0_np @ X0_np.T).astype(np.float32),
        (X1_np @ X1_np.T).astype(np.float32),
    ])
    Ks_32 = backend.asarray(Ks_np, dtype=backend.float32)

    monkeypatch.setattr(_solvers, "_EIGH_CHOLESKY_RATIO_CACHE", {})

    # 1. Cold calibration when n_samples >= 64 and remaining_gt3_targets > 8
    n_calib = 24
    Y_calib = backend.asarray(
        rng.randn(n_samples, n_calib).astype(np.float32),
        dtype=backend.float32)
    base_d = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float32)
    g_ids_cal = np.repeat([0, 1], 12)
    shift_cal = np.tile(np.linspace(-1.0, 1.0, 12), 2)[None, :]
    d_calib = backend.asarray(
        (base_d[:, g_ids_cal] + shift_cal).astype(np.float32),
        dtype=backend.float32)

    w_auto_cal = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_calib, d_calib, alpha=1.0, method="auto")
    w_eigh_cal = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_calib, d_calib, alpha=1.0, method="eigh")
    assert len(_solvers._EIGH_CHOLESKY_RATIO_CACHE) == 1
    cache_key, ratio = next(iter(_solvers._EIGH_CHOLESKY_RATIO_CACHE.items()))
    assert ratio >= 4.0
    assert_array_almost_equal(w_auto_cal, w_eigh_cal, decimal=dec3)

    # 2. Force cached ratio=6.0: verify k_g=2 -> Cholesky and k_g=8 -> eigh,
    # and n_groups > n_kernels runs check_psd only on the 2 base kernels.
    # (torch_cuda/cupy have min_chol_shifts=6, so use k_g=8 > 6 for eigh.)
    _solvers._EIGH_CHOLESKY_RATIO_CACHE[cache_key] = 6.0
    g0 = np.array([[0.0, 0.0], [-1.0, -1.0]]) + np.array([[0.0, 0.5]])
    g1 = np.array([[-1.0] * 8, [0.0] * 8]) + np.linspace(-1.0, 1.0, 8)[None, :]
    g2 = np.array([[0.0], [0.0]])
    g3 = np.array([[0.0], [-2.0]])
    g4 = np.array([[-2.0], [0.0]])
    d_dispatch_np = np.concatenate([g0, g1, g2, g3, g4], axis=1).astype(
        np.float32)
    d_dispatch = backend.asarray(d_dispatch_np, dtype=backend.float32)
    Y_disp = backend.asarray(
        rng.randn(n_samples, d_dispatch_np.shape[1]).astype(np.float32),
        dtype=backend.float32)

    cholesky_ks = []
    eigh_calls = []
    check_psd_calls = []
    orig_chol = _solvers._try_solve_group_cholesky
    orig_diag = _solvers._diagonalize_symmetric_kernel
    orig_make_ws = _solvers._make_cholesky_workspace

    def wrapped_chol(*args, **kwargs):
        plan = kwargs["plan"] if "plan" in kwargs else args[2]
        cholesky_ks.append(len(plan["unique_shifts"]))
        return orig_chol(*args, **kwargs)

    def wrapped_diag(*args, **kwargs):
        eigh_calls.append(True)
        return orig_diag(*args, **kwargs)

    def wrapped_make_ws(K_ref, b):
        ws = orig_make_ws(K_ref, b)
        if ws is not None:
            orig_cp = ws["check_psd"]

            def wrapped_cp(K_mat, shift=0.0):
                check_psd_calls.append(shift)
                return orig_cp(K_mat, shift)

            ws["check_psd"] = wrapped_cp
        return ws

    monkeypatch.setattr(_solvers, "_try_solve_group_cholesky", wrapped_chol)
    monkeypatch.setattr(
        _solvers, "_diagonalize_symmetric_kernel", wrapped_diag)
    monkeypatch.setattr(_solvers, "_make_cholesky_workspace", wrapped_make_ws)

    w_disp = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_disp, d_dispatch, alpha=1.0, method="auto")
    assert sorted(cholesky_ks) == [1, 1, 1, 2]
    assert len(eigh_calls) == 1
    # Both base kernels are strictly SPD -> 2 base checks, 0 per-group checks!
    assert len(check_psd_calls) == 2

    w_disp_eigh = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_disp, d_dispatch, alpha=1.0, method="eigh")
    assert_array_almost_equal(w_disp, w_disp_eigh, decimal=dec3)

    # 3. Mixed indefinite + PSD base kernels with n_groups > n_kernels, plus
    # an unused 3rd kernel: pure-PSD group uses Weyl certification, indefinite
    # groups fall back cleanly.
    K_indef_np = (
        Ks_np[0] - 5.0 * np.trace(Ks_np[0]) / n_samples * np.eye(n_samples)
    ).astype(np.float32)
    Ks_mixed = backend.asarray(
        np.stack([K_indef_np, Ks_np[1], Ks_np[1]]), dtype=backend.float32)
    d_mix_np = np.array([
        [0.0, 0.0, 0.0, -np.inf],
        [-np.inf, -1.0, 0.0, 0.0],
        [-np.inf, -np.inf, -np.inf, -np.inf],
    ], dtype=np.float32)
    d_mix = backend.asarray(d_mix_np, dtype=backend.float32)
    Y_mix = backend.asarray(
        rng.randn(n_samples, 4).astype(np.float32), dtype=backend.float32)

    cholesky_ks.clear()
    w_mix = solve_weighted_kernel_ridge_eigenvalues(
        Ks_mixed, Y_mix, d_mix, alpha=1.0, method="auto",
        negative_eigenvalues="zeros")
    assert cholesky_ks == [1]

    w_mix_eigh = solve_weighted_kernel_ridge_eigenvalues(
        Ks_mixed, Y_mix, d_mix, alpha=1.0, method="eigh",
        negative_eigenvalues="zeros")
    assert_array_almost_equal(w_mix, w_mix_eigh, decimal=dec3)

    with pytest.raises(RuntimeError, match="Negative eigenvalues"):
        solve_weighted_kernel_ridge_eigenvalues(
            Ks_mixed, Y_mix, d_mix, alpha=1.0, method="auto",
            negative_eigenvalues="error")

    # 4. Strictly SPD kernel with negative_eigenvalues="error" uses Cholesky,
    # and a 50-target k_g=1 group does not trigger eigh calibration for one
    # k_g=5 group (remaining_multi_shifts <= 2 * min_chol_shifts).
    monkeypatch.setattr(_solvers, "_EIGH_CHOLESKY_RATIO_CACHE", {})
    eigh_calls.clear()
    cholesky_ks.clear()
    d_k1 = np.tile(np.array([[0.0], [-1.0]], dtype=np.float32), (1, 50))
    d_k5 = (
        np.array([[-1.0] * 5, [0.0] * 5], dtype=np.float32)
        + np.linspace(-0.5, 0.5, 5, dtype=np.float32)[None, :]
    )
    d_no_cal = backend.asarray(
        np.concatenate([d_k5, d_k1], axis=1), dtype=backend.float32)
    Y_no_cal = backend.asarray(
        rng.randn(n_samples, 55).astype(np.float32), dtype=backend.float32)
    w_nc = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_no_cal, d_no_cal, alpha=1.0, method="auto",
        negative_eigenvalues="error")
    assert len(eigh_calls) == 0
    assert sorted(cholesky_ks) == [1, 5]
    assert len(_solvers._EIGH_CHOLESKY_RATIO_CACHE) == 0
    w_nc_ref = solve_weighted_kernel_ridge_eigenvalues(
        Ks_32, Y_no_cal, d_no_cal, alpha=1.0, method="svd",
        negative_eigenvalues="error")
    assert_array_almost_equal(w_nc, w_nc_ref, decimal=dec3)

    # 5. Diagonal kernel does not pollute _EIGH_CHOLESKY_RATIO_CACHE
    K_diag = backend.asarray(
        (5.0 * np.eye(n_samples, dtype=np.float32))[None],
        dtype=backend.float32)
    d_diag = backend.asarray(
        np.linspace(-1.0, 1.0, 20, dtype=np.float32)[None, :],
        dtype=backend.float32)
    Y_diag = backend.asarray(
        rng.randn(n_samples, 20).astype(np.float32), dtype=backend.float32)
    solve_weighted_kernel_ridge_eigenvalues(
        K_diag, Y_diag, d_diag, alpha=1.0, method="auto")
    assert len(_solvers._EIGH_CHOLESKY_RATIO_CACHE) == 0


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_weighted_kernel_ridge_eigenvalues_adversarial_numerics(
        backend, monkeypatch):
    from himalaya.kernel_ridge import _solvers
    from himalaya.kernel_ridge import solve_weighted_kernel_ridge_eigenvalues

    backend = set_backend(backend)
    dec3 = 2 if backend.name in ["torch_cuda", "torch_mps"] else 3
    rng = np.random.RandomState(42)

    # 1. Unequal base-kernel norms (~1e8x) + zero kernel: default deltas_tol
    # must NOT merge [-inf, 0, 0] with [-13.5, 0, 0].
    X_u = (rng.randn(24, 36) * 15.0).astype(np.float32)
    Y_u = backend.asarray(
        (rng.randn(24, 3) + 1.5).astype(np.float32), dtype=backend.float32)
    Ks_u_np = np.stack([
        (X_u @ X_u.T + 1.0) ** 3,
        X_u @ X_u.T,
        np.zeros((24, 24), dtype=np.float32),
    ])
    Ks_u = backend.asarray(Ks_u_np, dtype=backend.float32)
    d_u = backend.asarray(
        np.array([
            [-np.inf, -13.5, -np.inf],
            [0.0, 0.0, -np.inf],
            [0.0, 0.0, 2.0],
        ], dtype=np.float32),
        dtype=backend.float32,
    )
    w_u_def, i_u_def = solve_weighted_kernel_ridge_eigenvalues(
        Ks_u, Y_u, d_u, alpha=100.0, fit_intercept=True)
    w_u_ex, i_u_ex = solve_weighted_kernel_ridge_eigenvalues(
        Ks_u, Y_u, d_u, alpha=100.0, fit_intercept=True, deltas_tol=0)
    assert not backend.is_in_gpu(w_u_def)
    assert not backend.is_in_gpu(i_u_def)
    assert_array_almost_equal(w_u_def, w_u_ex, decimal=dec3)
    assert_array_almost_equal(i_u_def, i_u_ex, decimal=dec3)

    # 2. Extreme float32 scale * eigenvalues (> 3.4e38) parity across Cholesky
    # (k_g=1) and eigh (k_g=10), plus huge kernel ||K|| > 1e20 with tiny scale.
    X_ov = (rng.randn(20, 12) + 1.5) * 1e6
    Ks_ov = backend.asarray(
        (X_ov @ X_ov.T + 1e12 * np.eye(20))[None].astype(np.float32),
        dtype=backend.float32)
    Y_ov = backend.asarray(
        (rng.randn(20, 10) + 5.0).astype(np.float32), dtype=backend.float32)
    d_ov = backend.asarray(
        np.array([62.0], dtype=np.float32), dtype=backend.float32)
    a_k1 = np.full(10, 1e38, dtype=np.float32)
    a_k10 = np.linspace(1e38, 2e38, 10, dtype=np.float32)
    _, i_ov_1 = solve_weighted_kernel_ridge_eigenvalues(
        Ks_ov, Y_ov, d_ov, alpha=a_k1, method="auto", fit_intercept=True)
    _, i_ov_10 = solve_weighted_kernel_ridge_eigenvalues(
        Ks_ov, Y_ov, d_ov, alpha=a_k10, method="eigh", fit_intercept=True)
    assert_array_almost_equal(
        backend.to_numpy(i_ov_1)[:1], backend.to_numpy(i_ov_10)[:1], decimal=1)

    K_huge = backend.asarray(
        (np.eye(8, dtype=np.float32) * np.float32(1e38))[None],
        dtype=backend.float32)
    Y_huge = backend.asarray(np.ones((8, 1), dtype=np.float32))
    d_tiny = backend.asarray(np.array([[-87.49823]], dtype=np.float32))
    w_ha = solve_weighted_kernel_ridge_eigenvalues(
        K_huge, Y_huge, d_tiny, alpha=1.0, method="auto")
    w_he = solve_weighted_kernel_ridge_eigenvalues(
        K_huge, Y_huge, d_tiny, alpha=1.0, method="eigh")
    assert_array_almost_equal(w_ha, w_he, decimal=dec3)

    # 3. Non-finite / non-positive alpha corners (+inf, NaN, negative alpha)
    Ks_eye = backend.asarray(
        (np.eye(8, dtype=np.float32) * 4.0)[None], dtype=backend.float32)
    Y_eye_np = (rng.randn(8, 5) + 2.0).astype(np.float32)
    Y_eye = backend.asarray(Y_eye_np, dtype=backend.float32)
    d_eye = backend.asarray(
        np.array([[0.0, np.inf, np.inf, 0.0, 0.0]], dtype=np.float32))
    a_eye = backend.asarray(
        np.array([np.inf, np.nan, np.inf, np.nan, -1.0], dtype=np.float32))

    ref_outs = []
    for m in ("auto", "cholesky", "eigh", "svd"):
        w_m, i_m = solve_weighted_kernel_ridge_eigenvalues(
            Ks_eye, Y_eye, d_eye, alpha=a_eye, method=m, fit_intercept=True)
        w_m_np, i_m_np = backend.to_numpy(w_m), backend.to_numpy(i_m)
        assert_array_almost_equal(w_m_np[:, 0], np.zeros(8), decimal=dec3)
        assert_array_almost_equal(
            i_m_np[0], Y_eye_np[:, 0].mean(), decimal=dec3)
        assert np.isnan(w_m_np[:, 1:4]).all()
        assert np.isnan(i_m_np[1:4]).all()
        assert np.isfinite(w_m_np[:, 4]).all()
        ref_outs.append((w_m_np[:, 4], i_m_np[4]))
    for w_col, i_col in ref_outs[1:]:
        assert_array_almost_equal(w_col, ref_outs[0][0], decimal=dec3)
        assert_array_almost_equal(i_col, ref_outs[0][1], decimal=dec3)

    # 4. Relative-tolerance shift cluster merging (0 < diff <= 16 * eps)
    eps32 = float(np.finfo(np.float32).eps)
    shifts_close = np.array(
        [1.0, 1.0 + 4.0 * eps32, 1.0 + 8.0 * eps32, 2.0], dtype=np.float64)
    merged_s, merged_b = _solvers._merge_shift_clusters(
        shifts_close, 16.0 * eps32)
    assert len(merged_s) == 2
    assert list(merged_b) == [0, 3, 4]

    # 5. Mid-group Cholesky failure fallback to eigh across all 3 batch paths
    # (contiguous 1D deltas, n_pos <= step, and n_pos > step) with intercept.
    orig_make_ws = _solvers._make_cholesky_workspace

    def _failing_make_ws(K_ref, b):
        ws = orig_make_ws(K_ref, b)
        if ws is not None:
            ws["succeeded"] = lambda: False
        return ws

    monkeypatch.setattr(_solvers, "_make_cholesky_workspace", _failing_make_ws)
    for d_fb, b_sz in [
        (backend.asarray(np.array([0.2], dtype=np.float32)), 2),
        (backend.asarray(np.linspace(-0.5, 0.5, 5, dtype=np.float32)[None]),
         None),
        (backend.asarray(np.linspace(-0.5, 0.5, 5, dtype=np.float32)[None]),
         2),
    ]:
        w_fb, i_fb = solve_weighted_kernel_ridge_eigenvalues(
            Ks_eye, Y_eye, d_fb, alpha=1.5, method="cholesky",
            fit_intercept=True, n_targets_batch=b_sz)
        w_re, i_re = solve_weighted_kernel_ridge_eigenvalues(
            Ks_eye, Y_eye, d_fb, alpha=1.5, method="eigh",
            fit_intercept=True, n_targets_batch=b_sz)
        assert_array_almost_equal(w_fb, w_re, decimal=dec3)
        assert_array_almost_equal(i_fb, i_re, decimal=dec3)
    monkeypatch.setattr(_solvers, "_make_cholesky_workspace", orig_make_ws)

    # 6. KKT stationarity 1^T w = 0 for centered kernels with a large constant
    # offset (+500) at small alpha in float32.
    X_kkt = rng.randn(24, 24)
    K_kkt_64 = X_kkt @ X_kkt.T + 500.0
    Y_kkt_64 = rng.randn(24, 3) + 10.0
    Ks_kkt = backend.asarray(
        K_kkt_64[None].astype(np.float32), dtype=backend.float32)
    Y_kkt = backend.asarray(
        Y_kkt_64.astype(np.float32), dtype=backend.float32)
    d_kkt = backend.asarray(
        np.zeros((1, 3), dtype=np.float32), dtype=backend.float32)
    a_kkt_np = np.array([1e-3, 2e-3, 1e-3], dtype=np.float32)
    a_kkt = backend.asarray(a_kkt_np, dtype=backend.float32)

    i_refs = np.array([
        _closed_form_kernel_ridge_ref(
            K_kkt_64, Y_kkt_64[:, tt], float(a_kkt_np[tt]))[1]
        for tt in range(3)
    ])
    for m in ("auto", "cholesky", "eigh", "svd"):
        w_kkt, i_kkt = solve_weighted_kernel_ridge_eigenvalues(
            Ks_kkt, Y_kkt, d_kkt, alpha=a_kkt, method=m,
            fit_intercept=True, n_targets_batch=1)
        w_np = backend.to_numpy(w_kkt)
        assert np.max(np.abs(w_np.mean(0))) / np.max(np.abs(w_np)) < 1e-6
        assert_array_almost_equal(backend.to_numpy(i_kkt), i_refs, decimal=1)
    for em in ("eigh", "svd"):
        w_kkt, i_kkt = KERNEL_RIDGE_SOLVERS["eigenvalues"](
            Ks_kkt[0], Y_kkt, alpha=a_kkt, method=em, fit_intercept=True)
        w_np = backend.to_numpy(w_kkt)
        assert np.max(np.abs(w_np.mean(0))) / np.max(np.abs(w_np)) < 1e-6
        assert_array_almost_equal(backend.to_numpy(i_kkt), i_refs, decimal=1)


@pytest.mark.parametrize('dtype_str', ['float32', 'float64'])
@pytest.mark.parametrize('fit_intercept', [False, True])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_kernel_ridge_eigenvalues_svd_psd_nullspace(
        backend, fit_intercept, dtype_str):
    from himalaya.kernel_ridge import (
        KernelRidge, solve_weighted_kernel_ridge_eigenvalues)

    if backend == "torch_mps" and dtype_str == "float64":
        pytest.skip("torch_mps does not support float64")
    backend = set_backend(backend)
    dtype = getattr(backend, dtype_str)
    dec = 3 if (backend.name == "torch_mps" or dtype_str == "float32") else 6
    solver = KERNEL_RIDGE_SOLVERS["eigenvalues"]

    for seed in range(10):
        rng = np.random.RandomState(seed)
        X_np = (rng.randn(60, 10) + 3.0).astype(dtype_str)
        Y_np = (rng.randn(60, 3) + 1.0).astype(dtype_str)
        X = backend.asarray(X_np, dtype=dtype)
        Y = backend.asarray(Y_np, dtype=dtype)
        K = backend.matmul(X, X.T)

        out_err = solver(
            K, Y, alpha=1.0, method="svd", fit_intercept=fit_intercept,
            negative_eigenvalues="error")
        out_z = solver(
            K, Y, alpha=1.0, method="svd", fit_intercept=fit_intercept,
            negative_eigenvalues="zeros")
        if fit_intercept:
            assert_array_almost_equal(out_err[0], out_z[0], decimal=dec)
            assert_array_almost_equal(out_err[1], out_z[1], decimal=dec)
        else:
            assert_array_almost_equal(out_err, out_z, decimal=dec)

        d0 = backend.zeros_like(K, shape=(1, ))
        w_err = solve_weighted_kernel_ridge_eigenvalues(
            K[None], Y, d0, alpha=1.0, method="svd",
            fit_intercept=fit_intercept, negative_eigenvalues="error")
        w_z = solve_weighted_kernel_ridge_eigenvalues(
            K[None], Y, d0, alpha=1.0, method="svd",
            fit_intercept=fit_intercept, negative_eigenvalues="zeros")
        if fit_intercept:
            assert_array_almost_equal(w_err[0], w_z[0], decimal=dec)
            assert_array_almost_equal(w_err[1], w_z[1], decimal=dec)
        else:
            assert_array_almost_equal(w_err, w_z, decimal=dec)

    rng = np.random.RandomState(0)
    X = backend.asarray(rng.randn(60, 10).astype(dtype_str), dtype=dtype)
    Y = backend.asarray(rng.randn(60, 3).astype(dtype_str), dtype=dtype)
    model = KernelRidge(
        alpha=1.0, fit_intercept=True, solver="eigenvalues",
        solver_params={"method": "svd", "negative_eigenvalues": "error"})
    model.fit(X, Y)
    assert np.all(np.isfinite(backend.to_numpy(model.dual_coef_)))

    if dtype_str == "float32" and not fit_intercept:
        from himalaya.kernel_ridge._kernels import pairwise_kernels

        rng_adv = np.random.RandomState(0)
        # 1) Centered & uncentered sigmoid kernel
        X_sig = backend.asarray(
            rng_adv.randn(120, 120).astype(np.float32), dtype=backend.float32)
        Y_sig = backend.asarray(
            rng_adv.randn(120, 3).astype(np.float32), dtype=backend.float32)
        K_sig = pairwise_kernels(X_sig, X_sig, metric="sigmoid", coef0=1.0)
        for fi, alpha_sig in [(False, 1.0), (True, 0.05)]:
            with pytest.raises(RuntimeError, match="Negative eigenvalues"):
                solver(K_sig, Y_sig, alpha=alpha_sig, method="svd",
                       fit_intercept=fi, negative_eigenvalues="error")
            out_s = solver(
                K_sig, Y_sig, alpha=alpha_sig, method="svd",
                fit_intercept=fi, negative_eigenvalues="ignore")
            out_e = solver(
                K_sig, Y_sig, alpha=alpha_sig, method="eigh",
                fit_intercept=fi, negative_eigenvalues="ignore")
            w_s_np = backend.to_numpy(out_s[0] if fi else out_s)
            w_e_np = backend.to_numpy(out_e[0] if fi else out_e)
            assert (np.linalg.norm(w_s_np - w_e_np)
                    / np.linalg.norm(w_e_np) < 2e-3)
            # With alpha=0.05, min |lambda + alpha| is about 2e-3, which
            # amplifies float32 roundoff, so scale atol with the weights.
            np.testing.assert_allclose(
                w_s_np, w_e_np, rtol=1e-3, atol=2e-3 * np.abs(w_e_np).max())

        # 2) Shifted rank-deficient PSD kernel K = X @ X.T - 0.1 * I
        X_sh = backend.asarray(
            (rng_adv.randn(100, 20) + 10.0).astype(np.float32),
            dtype=backend.float32)
        Y_sh = backend.asarray(
            rng_adv.randn(100, 3).astype(np.float32), dtype=backend.float32)
        K_sh = (
            backend.matmul(X_sh, X_sh.T)
            - 0.1 * backend.asarray(np.eye(100, dtype=np.float32),
                                    dtype=backend.float32)
        )
        for fi in (False, True):
            with pytest.raises(RuntimeError, match="Negative eigenvalues"):
                solver(K_sh, Y_sh, alpha=0.2, method="svd",
                       fit_intercept=fi, negative_eigenvalues="error")
            out_s = solver(
                K_sh, Y_sh, alpha=0.2, method="svd",
                fit_intercept=fi, negative_eigenvalues="ignore")
            out_e = solver(
                K_sh, Y_sh, alpha=0.2, method="eigh",
                fit_intercept=fi, negative_eigenvalues="ignore")
            w_s_np = backend.to_numpy(out_s[0] if fi else out_s)
            w_e_np = backend.to_numpy(out_e[0] if fi else out_e)
            assert (np.linalg.norm(w_s_np - w_e_np)
                    / np.linalg.norm(w_e_np) < 0.1)
            out_z = solver(
                K_sh, Y_sh, alpha=0.2, method="svd",
                fit_intercept=fi, negative_eigenvalues="zeros")
            w_z_np = backend.to_numpy(out_z[0] if fi else out_z)
            assert (np.linalg.norm(w_s_np - w_z_np)
                    / np.linalg.norm(w_s_np) > 0.3)

        # 3) Ill-conditioned indefinite diagonal diag(1000, 1, ..., 1, -0.02)
        d3 = np.ones(300, dtype=np.float32)
        d3[0] = 1000.0
        d3[-1] = -0.02
        K_d3 = backend.asarray(np.diag(d3), dtype=backend.float32)
        Y_d3 = backend.asarray(
            rng_adv.randn(300, 2).astype(np.float32), dtype=backend.float32)
        with pytest.raises(RuntimeError, match="Negative eigenvalues"):
            solver(K_d3, Y_d3, alpha=1.0, method="svd",
                   negative_eigenvalues="error")

        # 4) Tied small +-sigma pair below large eigenvalues
        Q4, _ = np.linalg.qr(rng_adv.randn(20, 20))
        evs4 = np.array([1000.0] + [0.5] * 16 + [0.001, -0.001, 0.0])
        K_t4 = backend.asarray(
            (Q4 @ np.diag(evs4) @ Q4.T).astype(np.float32),
            dtype=backend.float32)
        Y_t4 = backend.asarray(
            rng_adv.randn(20, 2).astype(np.float32), dtype=backend.float32)
        with pytest.raises(RuntimeError, match="Negative eigenvalues"):
            solver(K_t4, Y_t4, alpha=1.0, method="svd",
                   negative_eigenvalues="error")

        # 5) Subnormal indefinite kernel (avoid scale_inv overflow to inf/nan)
        Q5, _ = np.linalg.qr(rng_adv.randn(8, 8))
        evs5 = np.array([1e-39, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5e-40])
        K_s5_np = (Q5 @ np.diag(evs5) @ Q5.T).astype(np.float32)
        if np.linalg.eigvalsh(K_s5_np)[0] < -1e-41:
            K_s5 = backend.asarray(K_s5_np, dtype=backend.float32)
            Y_s5 = backend.asarray(
                rng_adv.randn(8, 2).astype(np.float32), dtype=backend.float32)
            with pytest.raises(RuntimeError, match="Negative eigenvalues"):
                solver(K_s5, Y_s5, alpha=1.0, method="svd",
                       negative_eigenvalues="error")
