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


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_kernel_ridge_eigenvalues_negative_eigenvalues(backend):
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
    w_clipped = solver(K_indef, Y, alpha=alpha, negative_eigenvalues="zeros")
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
        K_indef, Y, alpha=0.2, fit_intercept=True, negative_eigenvalues="nan")
    assert np.all(np.isnan(backend.to_numpy(w_nan_all)))
    assert np.all(np.isnan(backend.to_numpy(i_nan_all)))

    alpha_mixed = backend.asarray_like([0.2, 2.0, 5.0], K_indef)
    w_nan_mixed = solver(
        K_indef, Y, alpha=alpha_mixed, negative_eigenvalues="nan")
    w_nan_np = backend.to_numpy(w_nan_mixed)
    assert np.all(np.isnan(w_nan_np[:, 0]))
    assert not np.any(np.isnan(w_nan_np[:, 1:]))

    # 3) negative_eigenvalues="error" and invalid options
    with pytest.raises(RuntimeError, match="Negative eigenvalues"):
        solver(K_indef, Y, alpha=2.0, negative_eigenvalues="error")

    with pytest.raises(ValueError, match="Unknown negative_eigenvalues"):
        solver(K_indef, Y, alpha=2.0, negative_eigenvalues="invalid")

    with pytest.raises(ValueError, match="Unknown method"):
        solver(K_psd, Y, alpha=1.0, method="invalid")


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_kernel_ridge_eigenvalues_negative_eigenvalues_ignore(backend):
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
    w_ignore = solver(K_indef, Y, alpha=alpha, negative_eigenvalues="ignore")
    K_np = backend.to_numpy(K_indef)
    w_expected = np.linalg.solve(K_np + alpha * np.eye(n_samples),
                                 backend.to_numpy(Y))
    decimal = 3 if backend.name == "torch_mps" else 6
    assert_array_almost_equal(w_ignore, w_expected, decimal=decimal)
