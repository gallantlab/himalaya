import pytest

import numpy as np
import sklearn.linear_model
import sklearn.model_selection
import scipy.linalg

from himalaya.backend import set_backend
from himalaya.backend import ALL_BACKENDS
from himalaya.utils import assert_array_almost_equal
from himalaya.scoring import r2_score

from himalaya.kernel_ridge import MultipleKernelRidgeCV
from himalaya.kernel_ridge import solve_multiple_kernel_ridge_random_search


def _create_dataset(backend, n_targets=4):
    n_featuress = (100, 200)
    n_samples = 80
    n_gammas = 3

    Xs = [
        backend.asarray(backend.randn(n_samples, n_features), backend.float64)
        for n_features in n_featuress
    ]
    Ks = backend.stack([X @ X.T for X in Xs])

    ws = [
        backend.asarray(backend.randn(n_features, n_targets), backend.float64)
        for n_features in n_featuress
    ]
    Ys = backend.stack([X @ w for X, w in zip(Xs, ws)])
    Y = Ys.sum(0)

    gammas = backend.asarray(backend.rand(n_gammas, Ks.shape[0]),
                             backend.float64)
    gammas /= gammas.sum(1)[:, None]

    return Ks, Y, gammas, Xs


@pytest.mark.parametrize('local_alpha', [True, False])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_random_search_local_alpha(
        backend, local_alpha):
    _test_solve_multiple_kernel_ridge_random_search(backend=backend,
                                                    local_alpha=local_alpha)


@pytest.mark.parametrize('n_targets_batch', [None, 3])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_random_search_n_targets_batch(
        backend, n_targets_batch):
    _test_solve_multiple_kernel_ridge_random_search(
        backend=backend, n_targets_batch=n_targets_batch)


@pytest.mark.parametrize('n_alphas_batch', [None, 2])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_random_search_n_alphas_batch(
        backend, n_alphas_batch):
    _test_solve_multiple_kernel_ridge_random_search(
        backend=backend, n_alphas_batch=n_alphas_batch)


@pytest.mark.parametrize('return_weights', ['primal', 'dual'])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_random_search_return_weights(
        backend, return_weights):
    _test_solve_multiple_kernel_ridge_random_search(
        backend=backend, return_weights=return_weights)


@pytest.mark.parametrize('diagonalize_method', ['eigh', 'svd'])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_random_search_diagonalize_method(
        backend, diagonalize_method):
    _test_solve_multiple_kernel_ridge_random_search(
        backend=backend, diagonalize_method=diagonalize_method)


def _test_solve_multiple_kernel_ridge_random_search(
        backend, n_targets_batch=None, n_alphas_batch=None,
        return_weights="dual", diagonalize_method="eigh", local_alpha=True):
    backend = set_backend(backend)

    Ks, Y, gammas, Xs = _create_dataset(backend)
    alphas = backend.asarray_like(backend.logspace(-3, 5, 9), Ks)
    n_targets = Y.shape[1]
    cv = sklearn.model_selection.check_cv(10)

    ############
    # run solver
    results = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=gammas, alphas=alphas, score_func=r2_score, cv=cv,
        n_targets_batch=n_targets_batch, Xs=Xs, progress_bar=False,
        return_weights=return_weights, n_alphas_batch=n_alphas_batch,
        diagonalize_method=diagonalize_method, local_alpha=local_alpha)
    best_deltas, refit_weights, cv_scores = results

    #########################################
    # compare with sklearn.linear_model.Ridge
    if local_alpha:  # only compare when each target optimizes alpha
        test_scores = []
        for gamma in backend.sqrt(gammas):
            X = backend.concatenate([x * g for x, g in zip(Xs, gamma)], 1)
            for train, test in cv.split(X):
                for alpha in alphas:
                    model = sklearn.linear_model.Ridge(
                        alpha=backend.to_numpy(alpha), fit_intercept=False)
                    model = model.fit(backend.to_numpy(X[train]),
                                      backend.to_numpy(Y[train]))
                    predictions = backend.asarray_like(
                        model.predict(backend.to_numpy(X[test])), Y)
                    test_scores.append(r2_score(Y[test], predictions))

        test_scores = backend.stack(test_scores)
        test_scores = test_scores.reshape(len(gammas), cv.get_n_splits(),
                                          len(alphas), n_targets)
        test_scores_mean = backend.max(test_scores.mean(1), 1)
        assert_array_almost_equal(cv_scores, test_scores_mean, decimal=5)

    ######################
    # test refited_weights
    for tt in range(n_targets):
        gamma = backend.exp(best_deltas[:, tt])
        alpha = 1.0

        if return_weights == 'primal':
            # compare primal weights with sklearn.linear_model.Ridge
            X = backend.concatenate(
                [X * backend.sqrt(g) for X, g in zip(Xs, gamma)], 1)
            model = sklearn.linear_model.Ridge(fit_intercept=False,
                                               alpha=backend.to_numpy(alpha))
            w1 = model.fit(backend.to_numpy(X),
                           backend.to_numpy(Y[:, tt])).coef_
            w1 = np.split(w1, np.cumsum([X.shape[1] for X in Xs][:-1]), axis=0)
            w1 = [backend.asarray(w) for w in w1]
            w1_scaled = backend.concatenate(
                [w * backend.sqrt(g) for w, g, in zip(w1, gamma)])
            assert_array_almost_equal(w1_scaled, refit_weights[:, tt],
                                      decimal=5)

        elif return_weights == 'dual':
            # compare dual weights with scipy.linalg.solve
            Ks_64 = backend.asarray(Ks, dtype=backend.float64)
            gamma_64 = backend.asarray(gamma, dtype=backend.float64)
            K = backend.matmul(Ks_64.T, gamma_64).T
            reg = backend.asarray_like(np.eye(K.shape[0]), K) * alpha
            Y_64 = backend.asarray(Y, dtype=backend.float64)
            c1 = scipy.linalg.solve(backend.to_numpy(K + reg),
                                    backend.to_numpy(Y_64[:, tt]))
            c1 = backend.asarray_like(c1, K)
            assert_array_almost_equal(c1, refit_weights[:, tt], decimal=5)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_random_search_single_alpha_numpy(backend):
    backend = set_backend(backend)
    # just a smoke test, so make it minimal
    Ks, Y, gammas, Xs = _create_dataset(backend)
    alphas = 1.0
    # make Y a numpy array
    Y = backend.to_numpy(Y)
    _ = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=gammas, alphas=alphas
    )


@pytest.mark.parametrize('backend', ALL_BACKENDS)
@pytest.mark.parametrize('n_kernels', [1, 2])
def test_solve_multiple_kernel_ridge_random_search_global_alpha(
        backend, n_kernels):
    backend = set_backend(backend)
    # add more targets to make sure we get some variability
    Ks, Y, gammas, Xs = _create_dataset(backend, n_targets=20)
    alphas = backend.asarray_like(backend.logspace(-3, 5, 9), Ks)
    cv = sklearn.model_selection.check_cv(5)

    deltas, *_, best_alphas = solve_multiple_kernel_ridge_random_search(
        Ks[:n_kernels],
        Y,
        n_iter=50,
        progress_bar=False,
        alphas=alphas,
        cv=cv,
        local_alpha=False,
        return_alphas=True
    )
    # test that we return a single combination of deltas
    deltas = backend.to_numpy(deltas)
    if deltas.ndim == 1:
        assert np.allclose(deltas[0], deltas)
    else:
        for dd in deltas:
            assert np.allclose(dd[0], dd)

    # test that we return a single alpha
    best_alphas = backend.to_numpy(best_alphas)
    assert np.allclose(best_alphas[0], best_alphas)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_multiple_kernel_ridge_float32_with_small_dirichlet_gamma(backend):
    backend = set_backend(backend)
    random_state = np.random.RandomState(0)
    Xs = [
        backend.asarray(random_state.randn(20, n_features), backend.float32)
        for n_features in (3, 4)
    ]
    Ks = backend.stack([X @ X.T for X in Xs])
    # Generate Y solely from Xs[1] so the Dirichlet candidate whose first
    # weight underflows to 0 in float32 (concentration=0.01, random_state=0)
    # is selected.
    w = backend.asarray(random_state.randn(4, 2), backend.float32)
    Y = Xs[1] @ w

    model = MultipleKernelRidgeCV(
        kernels="precomputed",
        cv=2,
        random_state=0,
        solver_params=dict(
            n_iter=5, concentration=0.01, progress_bar=False
        ),
    ).fit(Ks, Y)

    assert np.isfinite(backend.to_numpy(model.deltas_)).all()
    assert np.isfinite(backend.to_numpy(model.dual_coef_)).all()


@pytest.mark.parametrize('backend', ALL_BACKENDS)
@pytest.mark.parametrize(
    "gamma_dtype, small_gamma",
    [
        ("float64", 1e-46),
        ("float32", np.nextafter(np.float32(0), np.float32(1))),
    ],
)
def test_multiple_kernel_ridge_float32_with_small_explicit_gamma(
    backend, gamma_dtype, small_gamma
):
    backend = set_backend(backend)
    random_state = np.random.RandomState(1)
    Xs = [
        backend.asarray(random_state.randn(20, n_features), backend.float32)
        for n_features in (3, 4)
    ]
    Ks = backend.stack([X @ X.T for X in Xs])
    Y = backend.asarray(random_state.randn(20, 2), backend.float32)
    gammas = np.array([[small_gamma, 1.0]], dtype=gamma_dtype)
    original_gammas = gammas.copy()

    deltas, dual_weights, scores = solve_multiple_kernel_ridge_random_search(
        Ks,
        Y,
        n_iter=gammas,
        cv=2,
        return_weights="dual",
        progress_bar=False,
    )

    deltas_np = backend.to_numpy(deltas)
    assert np.isfinite(deltas_np).all()
    assert np.isfinite(backend.to_numpy(dual_weights)).all()
    assert np.isfinite(backend.to_numpy(scores)).all()
    expected_delta = np.log(np.finfo("float32").tiny)
    assert np.isclose(deltas_np[0], expected_delta).all()
    assert np.array_equal(gammas, original_gammas)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_multiple_kernel_ridge_float32_small_gamma_with_large_alpha(backend):
    backend = set_backend(backend)
    random_state = np.random.RandomState(1)
    Xs = [
        backend.asarray(random_state.randn(20, n_features), backend.float32)
        for n_features in (3, 4)
    ]
    Ks = backend.stack([X @ X.T for X in Xs])
    Y = backend.asarray(random_state.randn(20, 2), backend.float32)
    gammas = np.array([[0.0, 1.0]], dtype="float32")
    alpha = 1e8

    deltas, dual_weights, scores = solve_multiple_kernel_ridge_random_search(
        Ks,
        Y,
        n_iter=gammas,
        alphas=alpha,
        cv=2,
        return_weights="dual",
        progress_bar=False,
    )

    deltas_np = backend.to_numpy(deltas)
    assert np.isfinite(deltas_np).all()
    assert np.isfinite(backend.to_numpy(dual_weights)).all()
    assert np.isfinite(backend.to_numpy(scores)).all()
    expected_delta = np.log(np.finfo("float32").tiny) - np.log(alpha)
    assert np.isclose(deltas_np[0], expected_delta, rtol=1e-5).all()


def test_multiple_kernel_ridge_clamps_using_post_cast_dtype(monkeypatch):
    # Simulate a backend like torch_mps that automatically downcasts float64
    # inputs to float32 inside backend.asarray.
    backend = set_backend("numpy")
    orig_asarray = backend.asarray

    def downcasting_asarray(a, dtype=None, order=None, device=None):
        if dtype is not None and np.dtype(dtype) == np.float64:
            dtype = np.float32
        return orig_asarray(a, dtype=dtype, order=order, device=device)

    monkeypatch.setattr(backend, "asarray", downcasting_asarray)

    random_state = np.random.RandomState(1)
    Xs = [random_state.randn(20, n_features) for n_features in (3, 4)]
    Ks = np.stack([X @ X.T for X in Xs])
    Y = random_state.randn(20, 2)
    gammas = np.array([[1e-46, 1.0]], dtype="float64")

    deltas, dual_weights, scores = solve_multiple_kernel_ridge_random_search(
        Ks,
        Y,
        n_iter=gammas,
        cv=2,
        return_weights="dual",
        progress_bar=False,
    )

    assert np.isfinite(deltas).all()
    assert np.isfinite(dual_weights).all()
    assert np.isfinite(scores).all()
    expected_delta = np.log(np.finfo("float32").tiny)
    assert np.isclose(deltas[0], expected_delta).all()


@pytest.mark.parametrize('dtype_str', ['float32', 'float64'])
@pytest.mark.parametrize('fit_intercept', [False, True])
@pytest.mark.parametrize('shuffle_cv', [False, True])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_random_search_fast_paths_equivalence(
        backend, shuffle_cv, fit_intercept, dtype_str):
    """Verify fast built-in scoring, 2-slice KFold, and Cauchy-SVD compression
    match generic custom-callable and alpha-batched execution."""
    from himalaya.scoring import l2_neg_loss, correlation_score
    if backend == "torch_mps" and dtype_str == "float64":
        pytest.skip("torch_mps does not support float64")
    backend = set_backend(backend)

    Ks, Y, gammas, _ = _create_dataset(backend, n_targets=12)
    Ks = backend.asarray(Ks, dtype=getattr(backend, dtype_str))
    Y = backend.asarray(Y, dtype=getattr(backend, dtype_str))
    gammas = backend.asarray(gammas, dtype=getattr(backend, dtype_str))
    # Wide alpha grid triggers Cauchy-SVD operator compression when unbatched
    alphas = backend.asarray_like(backend.logspace(-2, 16, 20), Ks)
    cv = sklearn.model_selection.KFold(
        n_splits=5, shuffle=shuffle_cv,
        random_state=0 if shuffle_cv else None)

    for builtin_score in (l2_neg_loss, r2_score):
        def custom_score(y_true, y_pred):
            return builtin_score(y_true, y_pred)

        res_fast = solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, alphas=alphas, score_func=builtin_score,
            cv=cv, fit_intercept=fit_intercept, return_weights="dual",
            n_targets_batch=5, progress_bar=False)
        res_ref = solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, alphas=alphas, score_func=custom_score,
            cv=cv, fit_intercept=fit_intercept, return_weights="dual",
            n_targets_batch_refit=5, n_alphas_batch=4, progress_bar=False)

        decimal = 4 if dtype_str == "float32" else 10
        assert_array_almost_equal(res_fast[2], res_ref[2], decimal=decimal)
        assert_array_almost_equal(res_fast[0], res_ref[0], decimal=decimal)
        assert_array_almost_equal(res_fast[1], res_ref[1], decimal=decimal)
        if fit_intercept:
            assert_array_almost_equal(res_fast[3], res_ref[3], decimal=decimal)

    # Also smoke-test correlation_score, jitter_alphas, and conservative
    res_corr = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=4, alphas=alphas[:6], score_func=correlation_score,
        cv=cv, fit_intercept=fit_intercept, return_weights="dual",
        jitter_alphas=True, conservative=True, random_state=0,
        progress_bar=False)
    assert res_corr[1].shape == Y.shape
