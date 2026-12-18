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


def _create_dataset(backend, n_targets=4, seed=None, noise=0.0):
    n_featuress = (100, 200)
    n_samples = 80
    n_gammas = 3

    if seed is not None:
        rng = np.random.RandomState(seed)
        Xs = [
            backend.asarray(rng.randn(n_samples, n_features), backend.float64)
            for n_features in n_featuress
        ]
        Ks = backend.stack([X @ X.T for X in Xs])
        ws = [
            backend.asarray(rng.randn(n_features, n_targets), backend.float64)
            for n_features in n_featuress
        ]
        Ys = backend.stack([X @ w for X, w in zip(Xs, ws)])
        Y = Ys.sum(0)
        if noise:
            Y = Y + backend.asarray(
                rng.randn(*Y.shape) * noise, backend.float64)
        gammas = backend.asarray(rng.rand(n_gammas, Ks.shape[0]),
                                 backend.float64)
        gammas /= gammas.sum(1)[:, None]
        return Ks, Y, gammas, Xs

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


@pytest.mark.parametrize(
    'diagonalize_method', ['auto', 'eigh', 'svd', 'cholesky'])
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

    Ks, Y, gammas, _ = _create_dataset(backend, n_targets=12, seed=42,
                                       noise=1.0)
    Ks = backend.asarray(Ks, dtype=getattr(backend, dtype_str))
    Y = backend.asarray(Y, dtype=getattr(backend, dtype_str))
    gammas = backend.asarray(gammas, dtype=getattr(backend, dtype_str))
    # Wide alpha grid triggers Cauchy-SVD operator compression when unbatched
    alphas = backend.asarray_like(backend.logspace(-2, 16, 20), Ks)
    cv = sklearn.model_selection.KFold(
        n_splits=5, shuffle=shuffle_cv,
        random_state=0 if shuffle_cv else None)

    rtol = 2e-5 if dtype_str == "float32" else 1e-10
    atol = 2e-4 if dtype_str == "float32" else 1e-10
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

        for idx in (2, 0, 1) + ((3, ) if fit_intercept else ()):
            np.testing.assert_allclose(
                backend.to_numpy(res_fast[idx]),
                backend.to_numpy(res_ref[idx]), rtol=rtol, atol=atol)

    # Also smoke-test correlation_score, jitter_alphas, and conservative
    res_corr = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=4, alphas=alphas[:6], score_func=correlation_score,
        cv=cv, fit_intercept=fit_intercept, return_weights="dual",
        jitter_alphas=True, conservative=True, random_state=0,
        progress_bar=False)
    assert res_corr[1].shape == Y.shape


def test_random_search_helper_edge_cases(monkeypatch):
    from himalaya.kernel_ridge._random_search import (
        _index_to_slices,
        _prepare_cv_splits,
        _try_factorize_alpha_operator,
    )

    assert _index_to_slices([]) is None
    assert _index_to_slices(np.zeros((2, 2), dtype=int)) is None
    assert _index_to_slices([5]) == slice(5, 6)
    assert _index_to_slices([2, 3, 4]) == slice(2, 5)
    assert _index_to_slices([0, 1, 4, 5]) == (slice(0, 2), slice(4, 6))
    assert _index_to_slices([4, 5, 0, 1]) is None
    assert _index_to_slices([0, 2, 4]) is None

    backend = set_backend("numpy")

    class _EmptySplit:
        def split(self, Y):
            yield np.arange(len(Y)), np.array([], dtype=int)

    with pytest.raises(ValueError, match="Empty train or validation set"):
        _prepare_cv_splits(_EmptySplit(), np.zeros((4, 2)), None, False,
                           backend)

    C_zero = np.zeros((10, 36), dtype=np.float64)
    ev_valid = 1.0 / (np.logspace(-2, 4, 12)[:, None] + np.ones((1, 36)))
    assert _try_factorize_alpha_operator(
        ev_valid, C_zero, {}, 2e-16, backend) is None

    C_ones = np.ones((10, 36), dtype=np.float64)
    ev_inf = ev_valid.copy()
    ev_inf[0, 0] = np.inf
    assert _try_factorize_alpha_operator(
        ev_inf, C_ones, {}, 2e-16, backend) is None

    # High-rank Cauchy grid where factorization does not beat direct GEMM cost
    ev_full_rank = 1.0 / (
        np.logspace(-12, 12, 8)[:, None] + np.logspace(-12, 12, 32)[None, :])
    assert _try_factorize_alpha_operator(
        ev_full_rank, np.ones((4, 32)), {}, 2e-16, backend) is None

    # SVD failure gracefully returns None
    def _raise_svd(*args, **kwargs):
        raise np.linalg.LinAlgError("forced")

    monkeypatch.setattr(np.linalg, "svd", _raise_svd)
    assert _try_factorize_alpha_operator(
        ev_valid, C_ones, {}, 2e-16, backend) is None


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_random_search_custom_cv_and_cpu_flags(
        backend):
    backend = set_backend(backend)
    Ks, Y, gammas, _ = _create_dataset(backend, n_targets=5)
    Ks = Ks[:, :12, :12]
    Y = backend.copy(Y[:12])
    Y[:, 0] = 0.0  # zero-variance target column for r2_score
    alphas = backend.asarray_like(backend.logspace(-1, 3, 5), Ks)

    # Splits exercise all (tuple/slice/array) combinations in _extract_kernel_fold
    custom_cv = [
        (np.array([0, 1, 2, 6, 7, 8, 9, 10]), np.array([3, 11])),
        (np.array([0, 1, 2, 3, 4, 5, 6, 7]), np.array([8, 10])),
        (np.array([0, 2, 4, 6, 8, 9, 10, 11]), np.array([1])),
    ]

    res_cpu_flags = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=gammas, alphas=alphas, score_func=r2_score,
        cv=custom_cv, return_weights="dual", n_targets_batch=2,
        Ks_in_cpu=True, Y_in_cpu=True, progress_bar=False)
    res_default = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=gammas, alphas=alphas, score_func=r2_score,
        cv=custom_cv, return_weights="dual", progress_bar=False)

    assert_array_almost_equal(res_cpu_flags[2], res_default[2], decimal=6)
    assert_array_almost_equal(res_cpu_flags[1], res_default[1], decimal=6)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_random_search_indefinite_and_overflow(
        backend):
    from himalaya.scoring import l2_neg_loss
    backend = set_backend(backend)
    _, Y, gammas, Xs = _create_dataset(backend, n_targets=4)
    n_samples = Y.shape[0]
    eye = backend.asarray_like(np.eye(n_samples), Y)
    # Rank-deficient kernels shifted by -0.5 * I guarantee eigenvalues[0] == -0.5
    Ks_low = backend.stack([X[:, :5] @ X[:, :5].T for X in Xs])
    Ks_indef = Ks_low - 0.5 * eye[None, :, :]

    # 1) All candidate alphas too small -> early -1e5 score assignment & refit clip
    alphas_all_small = backend.asarray_like([0.05, 0.1], Ks_indef)
    _, weights_small, cv_small = solve_multiple_kernel_ridge_random_search(
        Ks_indef, Y, n_iter=gammas[:2], alphas=alphas_all_small,
        return_weights="dual", progress_bar=False)
    assert_array_almost_equal(
        cv_small, backend.full_like(cv_small, fill_value=-1e5), decimal=3)
    assert weights_small.shape == Y.shape

    # 2) Partial invalid alphas: compare unbatched vs n_alphas_batch=2
    alphas_mixed = backend.asarray_like(
        [0.05, 0.1, 0.2, 2.0, 5.0, 10.0], Ks_indef)
    res_unbatched = solve_multiple_kernel_ridge_random_search(
        Ks_indef, Y, n_iter=gammas, alphas=alphas_mixed,
        return_weights="dual", n_alphas_batch=None, progress_bar=False)
    res_batched = solve_multiple_kernel_ridge_random_search(
        Ks_indef, Y, n_iter=gammas, alphas=alphas_mixed,
        return_weights="dual", n_alphas_batch=2, progress_bar=False)
    assert_array_almost_equal(res_unbatched[2], res_batched[2], decimal=6)
    assert_array_almost_equal(res_unbatched[1], res_batched[1], decimal=6)

    # 3) Dense alpha grid on n_samples=150, cv=3 (train rank=100) exercises
    # Cauchy-SVD factorization (single_factor is not None) on finite & overflow Y
    X150 = backend.asarray(backend.randn(150, 149), backend.float32)
    Ks_150 = backend.stack([X150 @ X150.T, (X150[:, :80] @ X150[:, :80].T)])
    Y_150 = backend.asarray(backend.randn(150, 4), backend.float32)
    gammas_32 = backend.asarray(gammas[:2], dtype=backend.float32)
    alphas_dense = backend.asarray_like(backend.logspace(2, 4, 30), Ks_150)

    res_svd_fast = solve_multiple_kernel_ridge_random_search(
        Ks_150, Y_150, n_iter=gammas_32, alphas=alphas_dense, cv=3,
        score_func=l2_neg_loss, progress_bar=False)
    res_svd_ref = solve_multiple_kernel_ridge_random_search(
        Ks_150, Y_150, n_iter=gammas_32, alphas=alphas_dense, cv=3,
        score_func=l2_neg_loss, n_alphas_batch=5, progress_bar=False)
    assert_array_almost_equal(res_svd_fast[2], res_svd_ref[2], decimal=4)

    Y_overflow = Y_150 * 1e22
    for alphas_over in (alphas_dense[:3], alphas_dense):
        _, _, cv_over = solve_multiple_kernel_ridge_random_search(
            Ks_150, Y_overflow, n_iter=gammas_32[:1], alphas=alphas_over,
            cv=3, score_func=l2_neg_loss, progress_bar=False)
        assert cv_over.shape == (1, Y_150.shape[1])


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_random_search_invalid_args(backend):
    backend = set_backend(backend)
    Ks, Y, gammas, Xs = _create_dataset(backend, n_targets=3)
    Ks = Ks[:, :12, :12]
    Y = Y[:12]
    Xs = [X[:12] for X in Xs]

    with pytest.raises(ValueError, match="Unknown parameter n_iter"):
        solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=backend.ones_like(Ks, shape=(2, )))

    with pytest.raises(NotImplementedError):
        solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, fit_intercept=True, return_weights="primal",
            Xs=Xs)

    with pytest.raises(ValueError, match="Cannot compute the intercept"):
        solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, fit_intercept=True, return_weights=None)

    with pytest.raises(ValueError, match="Unknown method"):
        solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, diagonalize_method="invalid")

    with pytest.raises(ValueError, match="Xs is needed"):
        solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, return_weights="primal", Xs=None)

    with pytest.raises(ValueError, match="Unknown parameter return_weights"):
        solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, return_weights="invalid")

    with pytest.raises(NotImplementedError):
        solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, local_alpha=False, conservative=True)


@pytest.mark.parametrize('dtype_str', ['float32', 'float64'])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_random_search_cholesky_and_order2(
        backend, dtype_str):
    from himalaya.scoring import l2_neg_loss
    if backend == "torch_mps" and dtype_str == "float64":
        pytest.skip("torch_mps does not support float64")
    backend = set_backend(backend)
    dtype = getattr(backend, dtype_str)
    rtol = 2e-5 if dtype_str == "float32" else 1e-10
    atol = 2e-4 if dtype_str == "float32" else 1e-10

    def _check_close(a, b):
        np.testing.assert_allclose(
            backend.to_numpy(a), backend.to_numpy(b), rtol=rtol, atol=atol)

    # 1) Wide alpha grid exercises Cholesky + exact Neumann basis, 2-slice and
    # fit_intercept=True direct scoring, and multi-alpha / single-alpha refit
    Ks, Y, gammas, _ = _create_dataset(backend, n_targets=10, seed=42,
                                       noise=1.0)
    Ks = backend.asarray(Ks, dtype=dtype)
    Y = backend.copy(backend.asarray(Y, dtype=dtype))
    Y[:, 0] = 0.0
    gammas = backend.asarray(gammas, dtype=dtype)
    alphas_wide = backend.asarray_like(backend.logspace(-1, 18, 18), Ks)

    for fit_intercept in (False, True):
        for score_fn in (l2_neg_loss, r2_score):
            res_chol = solve_multiple_kernel_ridge_random_search(
                Ks, Y, n_iter=gammas, alphas=alphas_wide, score_func=score_fn,
                cv=5, fit_intercept=fit_intercept, return_weights="dual",
                n_targets_batch_refit=3, diagonalize_method="cholesky",
                progress_bar=False)
            res_eigh = solve_multiple_kernel_ridge_random_search(
                Ks, Y, n_iter=gammas, alphas=alphas_wide, score_func=score_fn,
                cv=5, fit_intercept=fit_intercept, return_weights="dual",
                diagonalize_method="eigh", progress_bar=False)
            _check_close(res_chol[2], res_eigh[2])
            _check_close(res_chol[1], res_eigh[1])

    # Pure-Neumann huge alphas (len(chol_idx) == 0) + shared-alpha refit
    alphas_huge = backend.asarray_like([1e16, 1e17, 1e18], Ks)
    res_huge_c = solve_multiple_kernel_ridge_random_search(
        Ks, Y[:, :4], n_iter=gammas[:2], alphas=alphas_huge, cv=3,
        diagonalize_method="cholesky", progress_bar=False)
    res_huge_e = solve_multiple_kernel_ridge_random_search(
        Ks, Y[:, :4], n_iter=gammas[:2], alphas=alphas_huge, cv=3,
        diagonalize_method="eigh", progress_bar=False)
    _check_close(res_huge_c[2], res_huge_e[2])

    res_shared_c = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=gammas, alphas=alphas_wide[:6],
        score_func=lambda yt, yp: l2_neg_loss(yt, yp), cv=5,
        local_alpha=False, return_weights="dual", Y_in_cpu=True,
        n_targets_batch_refit=4, diagonalize_method="cholesky",
        progress_bar=False)
    res_shared_e = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=gammas, alphas=alphas_wide[:6],
        score_func=l2_neg_loss, cv=5, local_alpha=False,
        return_weights="dual", diagonalize_method="eigh", progress_bar=False)
    _check_close(res_shared_c[1], res_shared_e[1])

    # 2) Indefinite kernel binary-search threshold & refit fallback in Cholesky
    n_s = Y.shape[0]
    eye = backend.asarray_like(np.eye(n_s), Ks)
    Ks_indef = Ks * 0.0 + (Ks[:, :, :3] @ Ks[:, :3, :]) * 0.01 - 0.5 * eye[None]
    # All-small alphas -> early -1e5 score assignment & eigh refit fallback
    _, w_all_small, cv_all_small = solve_multiple_kernel_ridge_random_search(
        Ks_indef, Y[:, :3], n_iter=gammas[:2],
        alphas=backend.asarray_like([0.05, 0.1], Ks),
        return_weights="dual", diagonalize_method="cholesky",
        progress_bar=False)
    assert_array_almost_equal(
        cv_all_small, backend.full_like(cv_all_small, fill_value=-1e5),
        decimal=3)
    assert w_all_small.shape == (n_s, 3)

    # Mixed unsorted alphas with n_alphas_batch=2 exercises empty, partial,
    # and all-valid batches in _score_cv_fold_cholesky
    alphas_unsorted = backend.asarray_like(
        [0.05, 0.1, 0.2, 5.0, 2.0, 10.0], Ks)
    res_indef_c = solve_multiple_kernel_ridge_random_search(
        Ks_indef, Y[:, :4], n_iter=gammas, alphas=alphas_unsorted,
        return_weights="dual", n_alphas_batch=2,
        diagonalize_method="cholesky", progress_bar=False)
    res_indef_e = solve_multiple_kernel_ridge_random_search(
        Ks_indef, Y[:, :4], n_iter=gammas, alphas=alphas_unsorted,
        return_weights="dual", n_alphas_batch=2,
        diagonalize_method="eigh", progress_bar=False)
    _check_close(res_indef_c[2], res_indef_e[2])
    _check_close(res_indef_c[1], res_indef_e[1])

    # 3) Order-2 contraction in _score_cv_fold_from_decomposition (T >> m_rows)
    rng = np.random.RandomState(7)
    X60 = backend.asarray(rng.randn(60, 55), dtype=dtype)
    Ks_60 = backend.stack([X60 @ X60.T, (X60[:, :30] @ X60[:, :30].T)])
    Y60 = backend.asarray(rng.randn(60, 400), dtype=dtype)
    g60 = backend.asarray(gammas[:2], dtype=dtype)

    for alphas_o2 in (
            backend.asarray_like(backend.logspace(-1, 16, 16), Ks_60),
            backend.asarray_like([0.5, 5.0, 50.0], Ks_60)):
        for fi in (False, True):
            res_o2 = solve_multiple_kernel_ridge_random_search(
                Ks_60, Y60, n_iter=g60, alphas=alphas_o2, cv=3,
                fit_intercept=fi, return_weights="dual",
                diagonalize_method="eigh", progress_bar=False)
            res_o1_batched = solve_multiple_kernel_ridge_random_search(
                Ks_60, Y60, n_iter=g60, alphas=alphas_o2, cv=3,
                fit_intercept=fi, return_weights="dual", n_alphas_batch=2,
                diagonalize_method="eigh", progress_bar=False)
            res_o1_small = solve_multiple_kernel_ridge_random_search(
                Ks_60, Y60[:, :8], n_iter=g60, alphas=alphas_o2, cv=3,
                fit_intercept=fi, return_weights="dual",
                diagonalize_method="eigh", progress_bar=False)
            _check_close(res_o2[2], res_o1_batched[2])
            _check_close(res_o2[1], res_o1_batched[1])
            _check_close(res_o2[2][:, :8], res_o1_small[2])
            _check_close(res_o2[1][:, :8], res_o1_small[1])

    # Multi-batch Cauchy-SVD compression + streamed Order-2 / Order-1
    alphas_mb = backend.asarray_like(backend.logspace(-1, 12, 20), Ks_60)
    res_mb_ref = solve_multiple_kernel_ridge_random_search(
        Ks_60, Y60, n_iter=g60, alphas=alphas_mb, cv=3,
        fit_intercept=True, return_weights="dual",
        diagonalize_method="eigh", progress_bar=False)
    res_mb_o2 = solve_multiple_kernel_ridge_random_search(
        Ks_60, Y60, n_iter=g60, alphas=alphas_mb, cv=3,
        fit_intercept=True, return_weights="dual", n_alphas_batch=10,
        diagonalize_method="eigh", progress_bar=False)
    res_mb_ycpu = solve_multiple_kernel_ridge_random_search(
        Ks_60, Y60, n_iter=g60, alphas=alphas_mb, cv=3,
        fit_intercept=True, return_weights="dual", n_alphas_batch=10,
        Y_in_cpu=True, diagonalize_method="eigh", progress_bar=False)
    res_mb_o1_small = solve_multiple_kernel_ridge_random_search(
        Ks_60, Y60[:, :8], n_iter=g60, alphas=alphas_mb, cv=3,
        fit_intercept=True, return_weights="dual", n_alphas_batch=10,
        diagonalize_method="eigh", progress_bar=False)
    _check_close(res_mb_o2[2], res_mb_ref[2])
    _check_close(res_mb_o2[1], res_mb_ref[1])
    _check_close(res_mb_ycpu[2], res_mb_ref[2])
    _check_close(res_mb_ycpu[1], res_mb_ref[1])
    _check_close(res_mb_o1_small[2], res_mb_ref[2][:, :8])
    _check_close(res_mb_o1_small[1], res_mb_ref[1][:, :8])

    # Overflow fallback inside _score_tiles_from_direct_operators
    _, _, cv_ov = solve_multiple_kernel_ridge_random_search(
        Ks_60, Y60[:, :4] * (1e22 if dtype_str == "float32" else 1e160),
        n_iter=g60[:1], alphas=backend.asarray_like([1.0, 10.0], Ks_60),
        cv=3, diagonalize_method="cholesky", progress_bar=False)
    assert cv_ov.shape == (1, 4)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_cholesky_cv_n_alphas_batch_streams_single_operator(
        backend, monkeypatch):
    import himalaya.kernel_ridge._random_search as rs_mod

    backend = set_backend(backend)
    rng = np.random.RandomState(11)
    X = backend.asarray(rng.randn(48, 30), dtype=backend.float32)
    Ks = backend.stack([X @ X.T, X[:, :15] @ X[:, :15].T])
    Y = backend.asarray(rng.randn(48, 6), dtype=backend.float32)
    gammas = backend.asarray([[0.7, 0.3], [0.2, 0.8]], dtype=backend.float32)
    alphas = backend.asarray_like(backend.logspace(-2, 16, 11), Ks)

    orig_score = rs_mod._score_tiles_from_direct_operators
    recorded = []

    def _wrapped_score(*args, **kwargs):
        specs = kwargs["direct_specs"] if "direct_specs" in kwargs else args[0]
        recorded.append((len(specs), specs[0][1].shape[0]))
        return orig_score(*args, **kwargs)

    monkeypatch.setattr(
        rs_mod, "_score_tiles_from_direct_operators", _wrapped_score)

    n_test_max = 16
    for fit_intercept in (False, True):
        recorded.clear()
        res_batched = solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, alphas=alphas, cv=3,
            fit_intercept=fit_intercept, return_weights="dual",
            n_alphas_batch=3, diagonalize_method="cholesky",
            progress_bar=False)
        assert len(recorded) == 2 * 3 * 4
        assert all(n_specs == 1 for n_specs, _ in recorded)
        assert all(h_rows <= 3 * n_test_max for _, h_rows in recorded)

        res_unbatched = solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, alphas=alphas, cv=3,
            fit_intercept=fit_intercept, return_weights="dual",
            n_alphas_batch=None, diagonalize_method="cholesky",
            progress_bar=False)
        res_eigh = solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, alphas=alphas, cv=3,
            fit_intercept=fit_intercept, return_weights="dual",
            diagonalize_method="eigh", progress_bar=False)
        for ref in (res_unbatched, res_eigh):
            for idx in (0, 1, 2) + ((3, ) if fit_intercept else ()):
                np.testing.assert_allclose(
                    backend.to_numpy(res_batched[idx]),
                    backend.to_numpy(ref[idx]),
                    rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_cholesky_cv_small_alphas_match_eigh_without_frobenius_floor(backend):
    backend = set_backend(backend)
    rng = np.random.RandomState(7)

    # (a) Strictly SPD spiked kernel (fit_intercept=False) where
    # 0 < alpha < 2 * eps * ||Ktrain||_F must still be kept, not scored -1e5.
    n_samples = 120
    Q, _ = np.linalg.qr(rng.randn(n_samples, 30))
    K0_np = (200.0 * (Q[:, :25] @ Q[:, :25].T)
             + 0.2 * (Q[:, 25:30] @ Q[:, 25:30].T)
             + 0.2 * np.eye(n_samples))
    K1_np = 10.0 * np.eye(n_samples)
    Ks_a = backend.stack([
        backend.asarray(K0_np, dtype=backend.float32),
        backend.asarray(K1_np, dtype=backend.float32),
    ])
    Y_a = backend.asarray(
        10.0 * (Q[:, 25:30] @ rng.randn(5, 3)), dtype=backend.float32)
    gammas_a = backend.asarray(
        [[1.0, 0.0], [0.5, 0.5]], dtype=backend.float32)
    alphas_a = backend.asarray([1e-5, 1e-2, 1.0], dtype=backend.float32)
    assert (1e-5 < 2.0 * np.finfo(np.float32).eps
            * np.linalg.norm(K0_np[:80, :80].astype(np.float32)))

    res_a_chol = solve_multiple_kernel_ridge_random_search(
        Ks_a, Y_a, n_iter=gammas_a, alphas=alphas_a, cv=3,
        fit_intercept=False, return_weights="dual",
        diagonalize_method="cholesky", return_alphas=True, progress_bar=False)
    res_a_eigh = solve_multiple_kernel_ridge_random_search(
        Ks_a, Y_a, n_iter=gammas_a, alphas=alphas_a, cv=3,
        fit_intercept=False, return_weights="dual",
        diagonalize_method="eigh", return_alphas=True, progress_bar=False)
    assert np.all(backend.to_numpy(res_a_chol[2]) > -1e4)
    np.testing.assert_allclose(
        backend.to_numpy(res_a_chol[3]), 1e-5, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(
        backend.to_numpy(res_a_chol[2]),
        backend.to_numpy(res_a_eigh[2]), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        backend.to_numpy(res_a_chol[0]),
        backend.to_numpy(res_a_eigh[0]), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        backend.to_numpy(res_a_chol[1]),
        backend.to_numpy(res_a_eigh[1]), rtol=2e-3, atol=2e-3)

    # (b) Centered near-identity kernel (fit_intercept=True) where centered
    # ||Ktrain||_F is large and 2 * eps * ||Ktrain||_F > all alphas_b.
    n_samples_b = 300
    Z = rng.randn(n_samples_b, 10)
    K_eye_np = 200.0 * np.eye(n_samples_b) + 0.5 * (Z @ Z.T)
    K1_b_np = 100.0 * np.eye(n_samples_b)
    Ks_b = backend.stack([
        backend.asarray(K_eye_np, dtype=backend.float32),
        backend.asarray(K1_b_np, dtype=backend.float32),
    ])
    Y_b = backend.asarray(
        Z @ rng.randn(10, 3) + 1.5, dtype=backend.float32)
    alphas_b = backend.asarray([4e-4], dtype=backend.float32)
    K_eye_tr = K_eye_np[:200, :200].copy()
    K_eye_tr -= K_eye_tr.mean(0, keepdims=True)
    K_eye_tr -= K_eye_tr.mean(1, keepdims=True)
    assert (4e-4 < 2.0 * np.finfo(np.float32).eps
            * np.linalg.norm(K_eye_tr.astype(np.float32)))

    res_b_chol = solve_multiple_kernel_ridge_random_search(
        Ks_b, Y_b, n_iter=gammas_a, alphas=alphas_b, cv=3,
        fit_intercept=True, return_weights="dual",
        diagonalize_method="cholesky", progress_bar=False)
    res_b_eigh = solve_multiple_kernel_ridge_random_search(
        Ks_b, Y_b, n_iter=gammas_a, alphas=alphas_b, cv=3,
        fit_intercept=True, return_weights="dual",
        diagonalize_method="eigh", progress_bar=False)
    assert np.all(backend.to_numpy(res_b_chol[2]) > -1e4)
    for idx in (2, 0, 1, 3):
        np.testing.assert_allclose(
            backend.to_numpy(res_b_chol[idx]),
            backend.to_numpy(res_b_eigh[idx]), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_diagonalize_method_explicit_vs_auto_and_post_neumann_crossover(
        backend, monkeypatch):
    import himalaya.kernel_ridge._random_search as rs_mod

    backend = set_backend(backend)
    rng = np.random.RandomState(5)
    n_samples = 160
    X = rng.randn(n_samples, 40).astype(np.float32)
    Ks = backend.stack([
        backend.asarray(X @ X.T, dtype=backend.float32),
        backend.asarray(
            (X[:, :20] @ X[:, :20].T) + 0.5 * np.eye(n_samples),
            dtype=backend.float32),
    ])
    Y = backend.asarray(
        X[:, :4] @ rng.randn(4, 3) + 0.1 * rng.randn(n_samples, 3),
        dtype=backend.float32)
    gammas = backend.asarray([[1.0, 0.0], [0.5, 0.5]], dtype=backend.float32)
    alphas_small = backend.asarray([0.1, 1.0], dtype=backend.float32)

    orig_cv_chol = rs_mod._score_cv_fold_cholesky
    orig_refit_chol = rs_mod._try_refit_weights_cholesky
    calls = {"cv": 0, "refit": 0}

    def _wrapped_cv_chol(*args, **kwargs):
        calls["cv"] += 1
        return orig_cv_chol(*args, **kwargs)

    def _wrapped_refit_chol(*args, **kwargs):
        calls["refit"] += 1
        return orig_refit_chol(*args, **kwargs)

    monkeypatch.setattr(rs_mod, "_score_cv_fold_cholesky", _wrapped_cv_chol)
    monkeypatch.setattr(
        rs_mod, "_try_refit_weights_cholesky", _wrapped_refit_chol)

    for explicit in ("eigh", "svd"):
        calls["cv"] = 0
        calls["refit"] = 0
        solve_multiple_kernel_ridge_random_search(
            Ks, Y, n_iter=gammas, alphas=alphas_small, cv=5,
            return_weights="dual", diagonalize_method=explicit,
            progress_bar=False)
        assert calls["cv"] == 0
        assert calls["refit"] == 0

    calls["refit"] = 0
    solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=gammas, alphas=alphas_small, cv=5,
        return_weights="dual", diagonalize_method="auto",
        progress_bar=False)
    assert calls["refit"] > 0

    if backend.name in ("torch", "torch_cuda", "cupy"):
        with monkeypatch.context() as mp:
            if backend.name == "torch":
                mp.setattr(backend, "name", "torch_cuda")

            for explicit in ("eigh", "svd"):
                calls["cv"] = 0
                calls["refit"] = 0
                solve_multiple_kernel_ridge_random_search(
                    Ks, Y, n_iter=gammas, alphas=alphas_small, cv=5,
                    return_weights="dual", diagonalize_method=explicit,
                    progress_bar=False)
                assert calls["cv"] == 0
                assert calls["refit"] == 0

            # 80 total alphas > 64, but only 20 are below Neumann threshold
            alphas_post_neu = backend.asarray(
                np.concatenate([
                    np.logspace(-1, 3, 20),
                    np.logspace(10, 16, 60),
                ]).astype(np.float32),
                dtype=backend.float32)
            calls["cv"] = 0
            res_auto = solve_multiple_kernel_ridge_random_search(
                Ks, Y, n_iter=gammas, alphas=alphas_post_neu, cv=5,
                return_weights="dual", diagonalize_method="auto",
                progress_bar=False)
            assert calls["cv"] > 0

            res_eigh = solve_multiple_kernel_ridge_random_search(
                Ks, Y, n_iter=gammas, alphas=alphas_post_neu, cv=5,
                return_weights="dual", diagonalize_method="eigh",
                progress_bar=False)
            for idx in (0, 1, 2):
                np.testing.assert_allclose(
                    backend.to_numpy(res_auto[idx]),
                    backend.to_numpy(res_eigh[idx]), rtol=2e-4, atol=2e-4)

            # 80 moderate alphas all below Neumann threshold -> stays on eigh
            alphas_all_chol = backend.asarray(
                np.logspace(-1, 3, 80).astype(np.float32),
                dtype=backend.float32)
            calls["cv"] = 0
            solve_multiple_kernel_ridge_random_search(
                Ks, Y, n_iter=gammas, alphas=alphas_all_chol, cv=5,
                return_weights="dual", diagonalize_method="auto",
                progress_bar=False)
            assert calls["cv"] == 0


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_cholesky_refit_float64_precision_and_spd_small_alpha(
        backend, monkeypatch):
    import himalaya.kernel_ridge._random_search as rs_mod

    if backend == "torch_mps":
        pytest.skip("torch_mps does not support float64")
    backend = set_backend(backend)
    rng = np.random.RandomState(13)
    n_samples = 130

    orig_refit_chol = rs_mod._try_refit_weights_cholesky
    refit_returns = []

    def _recording_refit(*args, **kwargs):
        out = orig_refit_chol(*args, **kwargs)
        refit_returns.append(out is not None)
        return out

    monkeypatch.setattr(
        rs_mod, "_try_refit_weights_cholesky", _recording_refit)

    # 1) Mildly indefinite float64 kernel (-5e-7 mode): Cholesky refit must
    # reject and fall back to eigh zero-clipping to preserve float64 precision.
    Q, _ = np.linalg.qr(rng.randn(n_samples, n_samples))
    eigs = np.linspace(0.5, 2.0, n_samples)
    eigs[0] = -5e-7
    K_mild = (Q * eigs) @ Q.T
    Ks_mild = backend.asarray(K_mild[None], dtype=backend.float64)
    Y_mild = backend.asarray(rng.randn(n_samples, 8), dtype=backend.float64)
    gammas = backend.asarray([[1.0]], dtype=backend.float64)
    alphas_mild = backend.asarray([1e-4, 2e-4], dtype=backend.float64)

    res_eigh = solve_multiple_kernel_ridge_random_search(
        Ks_mild, Y_mild, n_iter=gammas, alphas=alphas_mild, cv=3,
        return_weights="dual", diagonalize_method="eigh", progress_bar=False)

    for method in ("auto", "cholesky"):
        refit_returns.clear()
        res_m = solve_multiple_kernel_ridge_random_search(
            Ks_mild, Y_mild, n_iter=gammas, alphas=alphas_mild, cv=3,
            return_weights="dual", diagonalize_method=method,
            progress_bar=False)
        assert refit_returns == [False]
        np.testing.assert_allclose(
            backend.to_numpy(res_m[1]), backend.to_numpy(res_eigh[1]),
            rtol=1e-11, atol=1e-11)

    # Crossing max_chol_refit unique alphas remains invariant at float64 prec
    alphas_many = backend.asarray(
        np.logspace(-4, -2, 8), dtype=backend.float64)
    res_many_auto = solve_multiple_kernel_ridge_random_search(
        Ks_mild, Y_mild, n_iter=gammas, alphas=alphas_many, cv=3,
        return_weights="dual", diagonalize_method="auto", progress_bar=False)
    res_many_eigh = solve_multiple_kernel_ridge_random_search(
        Ks_mild, Y_mild, n_iter=gammas, alphas=alphas_many, cv=3,
        return_weights="dual", diagonalize_method="eigh", progress_bar=False)
    np.testing.assert_allclose(
        backend.to_numpy(res_many_auto[1]),
        backend.to_numpy(res_many_eigh[1]), rtol=1e-11, atol=1e-11)

    # 2) Strictly SPD float64 kernel with tiny alpha < 1e-4: Cholesky refit
    # succeeds without needlessly rejecting small positive alphas.
    Ks_spd = backend.asarray(np.eye(n_samples)[None], dtype=backend.float64)
    Y_spd = backend.asarray(rng.randn(n_samples, 4), dtype=backend.float64)
    alphas_tiny = backend.asarray([1e-6, 1e-5], dtype=backend.float64)

    refit_returns.clear()
    res_spd_auto = solve_multiple_kernel_ridge_random_search(
        Ks_spd, Y_spd, n_iter=gammas, alphas=alphas_tiny, cv=3,
        return_weights="dual", diagonalize_method="auto", progress_bar=False)
    res_spd_eigh = solve_multiple_kernel_ridge_random_search(
        Ks_spd, Y_spd, n_iter=gammas, alphas=alphas_tiny, cv=3,
        return_weights="dual", diagonalize_method="eigh", progress_bar=False)
    assert refit_returns == [True]
    np.testing.assert_allclose(
        backend.to_numpy(res_spd_auto[1]), backend.to_numpy(res_spd_eigh[1]),
        rtol=1e-11, atol=1e-11)

    # 3) Centered kernel with fit_intercept=True and small alpha in float32:
    # KKT nullspace projection enforces 1^T w = 0 so Cholesky and eigh refit
    # intercepts agree closely with float64 despite small-alpha conditioning.
    rng_int = np.random.RandomState(2)
    Z = rng_int.randn(n_samples, 10)
    K_int = 200.0 * np.eye(n_samples) + Z @ Z.T
    Y_int = Z @ rng_int.randn(10, 3) + 1.5
    alphas_int = np.array([1e-4])

    res_f64 = solve_multiple_kernel_ridge_random_search(
        backend.asarray(K_int[None], dtype=backend.float64),
        backend.asarray(Y_int, dtype=backend.float64),
        n_iter=gammas,
        alphas=backend.asarray(alphas_int, dtype=backend.float64),
        cv=3, fit_intercept=True, return_weights="dual",
        diagonalize_method="eigh", progress_bar=False)

    Ks_int_f32 = backend.asarray(K_int[None], dtype=backend.float32)
    Y_int_f32 = backend.asarray(Y_int, dtype=backend.float32)
    gammas_f32 = backend.asarray([[1.0]], dtype=backend.float32)
    alphas_int_f32 = backend.asarray(alphas_int, dtype=backend.float32)

    refit_returns.clear()
    res_f32_chol = solve_multiple_kernel_ridge_random_search(
        Ks_int_f32, Y_int_f32, n_iter=gammas_f32, alphas=alphas_int_f32,
        cv=3, fit_intercept=True, return_weights="dual",
        diagonalize_method="cholesky", progress_bar=False)
    assert refit_returns == [True]
    res_f32_eigh = solve_multiple_kernel_ridge_random_search(
        Ks_int_f32, Y_int_f32, n_iter=gammas_f32, alphas=alphas_int_f32,
        cv=3, fit_intercept=True, return_weights="dual",
        diagonalize_method="eigh", progress_bar=False)

    assert np.allclose(
        backend.to_numpy(res_f32_chol[1]).mean(0), 0.0, atol=1e-7)
    assert np.allclose(
        backend.to_numpy(res_f32_eigh[1]).mean(0), 0.0, atol=1e-7)
    np.testing.assert_allclose(
        backend.to_numpy(res_f32_chol[3]), backend.to_numpy(res_f64[3]),
        rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        backend.to_numpy(res_f32_eigh[3]), backend.to_numpy(res_f64[3]),
        rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_cholesky_neumann_descending_and_unsorted_alphas_float32(backend):
    backend = set_backend(backend)
    rng = np.random.RandomState(23)
    n_samples = 60
    X = rng.randn(n_samples, 30).astype(np.float32)
    Ks = backend.stack([
        backend.asarray(X @ X.T, dtype=backend.float32),
        backend.asarray(X[:, :15] @ X[:, :15].T, dtype=backend.float32),
    ])
    Y = backend.asarray(
        X[:, :10] @ rng.randn(10, 6).astype(np.float32)
        + 0.5 * rng.randn(n_samples, 6).astype(np.float32),
        dtype=backend.float32)
    gammas = backend.asarray([[0.7, 0.3], [0.2, 0.8]], dtype=backend.float32)

    alphas_asc = backend.asarray(
        [1.0, 10.0, 1e7, 1e12, 1e20, 1e27], dtype=backend.float32)
    alphas_desc = backend.asarray(
        [1e27, 1e20, 1e12, 1e7, 10.0, 1.0], dtype=backend.float32)
    alphas_shuf = backend.asarray(
        [1e12, 1.0, 1e27, 10.0, 1e20, 1e7], dtype=backend.float32)

    res_eigh = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=gammas, alphas=alphas_asc, cv=3, return_weights="dual",
        diagonalize_method="eigh", progress_bar=False)
    res_asc = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=gammas, alphas=alphas_asc, cv=3, return_weights="dual",
        diagonalize_method="cholesky", progress_bar=False)

    for alphas_in in (alphas_desc, alphas_shuf):
        for batch in (None, 2, 1):
            res = solve_multiple_kernel_ridge_random_search(
                Ks, Y, n_iter=gammas, alphas=alphas_in, cv=3,
                return_weights="dual", n_alphas_batch=batch,
                diagonalize_method="cholesky", progress_bar=False)
            for idx in (0, 1, 2):
                arr = backend.to_numpy(res[idx])
                assert np.all(np.isfinite(arr))
                np.testing.assert_allclose(
                    arr, backend.to_numpy(res_asc[idx]), rtol=2e-4, atol=2e-4)
                np.testing.assert_allclose(
                    arr, backend.to_numpy(res_eigh[idx]), rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_order2_operator_memory_cap_falls_back_to_order1(
        backend, monkeypatch):
    import himalaya.kernel_ridge._random_search as rs_mod

    backend = set_backend(backend)
    rng = np.random.RandomState(17)
    X = rng.randn(60, 55).astype(np.float32)
    Ks = backend.stack([
        backend.asarray(X @ X.T, dtype=backend.float32),
        backend.asarray(X[:, :30] @ X[:, :30].T, dtype=backend.float32),
    ])
    Y = backend.asarray(rng.randn(60, 400), dtype=backend.float32)
    gammas = backend.asarray([[0.7, 0.3], [0.2, 0.8]], dtype=backend.float32)
    alphas = backend.asarray([0.5, 5.0, 50.0], dtype=backend.float32)

    orig_direct = rs_mod._score_tiles_from_direct_operators
    direct_calls = []

    def _wrapped_direct(*args, **kwargs):
        direct_calls.append(1)
        return orig_direct(*args, **kwargs)

    monkeypatch.setattr(
        rs_mod, "_score_tiles_from_direct_operators", _wrapped_direct)

    res_ord2 = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=gammas, alphas=alphas, cv=3, return_weights="dual",
        diagonalize_method="eigh", progress_bar=False)
    assert len(direct_calls) > 0

    direct_calls.clear()
    monkeypatch.setattr(rs_mod, "_CPU_MAX_OPERATOR_BYTES", 1024)
    monkeypatch.setattr(rs_mod, "_GPU_MAX_OPERATOR_BYTES", 1024)
    res_ord1 = solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=gammas, alphas=alphas, cv=3, return_weights="dual",
        diagonalize_method="eigh", progress_bar=False)
    assert len(direct_calls) == 0

    for idx in (0, 1, 2):
        np.testing.assert_allclose(
            backend.to_numpy(res_ord1[idx]),
            backend.to_numpy(res_ord2[idx]), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_cholesky_refit_workspace_lazy_and_released_before_eigh(
        backend, monkeypatch):
    import gc
    import weakref
    import himalaya.kernel_ridge._random_search as rs_mod

    backend = set_backend(backend)
    rng = np.random.RandomState(23)
    n_samples = 132
    X0 = rng.randn(n_samples, 60).astype(np.float32)
    X1 = rng.randn(n_samples, 60).astype(np.float32)
    Ks = backend.stack([
        backend.asarray(X0 @ X0.T + np.eye(n_samples, dtype=np.float32)),
        backend.asarray(X1 @ X1.T + np.eye(n_samples, dtype=np.float32)),
    ])
    alphas = backend.asarray(np.logspace(-1, 3, 36), dtype=backend.float32)

    orig_make_ws = rs_mod._make_cholesky_workspace
    orig_refit = rs_mod._try_refit_weights_cholesky
    orig_eigh = backend.eigh

    # 1) When unique winning alphas exceed max_chol_refit on the first winner,
    # no Cholesky refit workspace is allocated at all before eigh runs.
    n_targets_1 = 36
    Y1 = backend.asarray(rng.randn(n_samples, n_targets_1),
                         dtype=backend.float32)
    gammas_1 = backend.asarray([[0.7, 0.3]], dtype=backend.float32)
    state_1 = {"in_refit": False, "ws_calls": 0, "eigh_calls": 0,
               "caches": []}

    def _select_unique(scores, alphas_vec, local_alpha, conservative):
        ref_idx = backend.argmax(scores[0], 0)
        best_a = backend.asarray_like(np.arange(n_targets_1), ref_idx)
        best_s = backend.full_like(alphas_vec, 0.5, shape=(n_targets_1, ))
        return best_a, best_s

    def _wrap_make_ws_1(K_ref, b):
        if state_1["in_refit"]:
            state_1["ws_calls"] += 1
        return orig_make_ws(K_ref, b)

    def _wrap_refit_1(*args, **kwargs):
        state_1["in_refit"] = True
        if "ws_cache" in kwargs and kwargs["ws_cache"] is not None:
            state_1["caches"].append(kwargs["ws_cache"])
        return orig_refit(*args, **kwargs)

    def _wrap_eigh_1(K_mat):
        if state_1["in_refit"]:
            state_1["eigh_calls"] += 1
            assert state_1["ws_calls"] == 0
            assert all(len(c) == 0 for c in state_1["caches"])
        return orig_eigh(K_mat)

    with monkeypatch.context() as mp:
        mp.setattr(rs_mod, "_select_best_alphas", _select_unique)
        mp.setattr(rs_mod, "_make_cholesky_workspace", _wrap_make_ws_1)
        mp.setattr(rs_mod, "_try_refit_weights_cholesky", _wrap_refit_1)
        mp.setattr(backend, "eigh", _wrap_eigh_1)
        res_1 = solve_multiple_kernel_ridge_random_search(
            Ks, Y1, n_iter=gammas_1, alphas=alphas, cv=2,
            return_weights="dual", diagonalize_method="auto",
            progress_bar=False)
    assert state_1["ws_calls"] == 0
    assert state_1["eigh_calls"] == 1
    assert np.all(np.isfinite(backend.to_numpy(res_1[1])))

    # 2) Two SPD winners with 1 unique alpha reuse a single refit workspace,
    # then a third winner exceeding max_chol_refit clears and releases it
    # before eigh runs.
    n_targets_2 = 40
    Y2 = backend.asarray(rng.randn(n_samples, n_targets_2),
                         dtype=backend.float32)
    gammas_2 = backend.asarray(
        [[0.8, 0.2], [0.5, 0.5], [0.2, 0.8]], dtype=backend.float32)
    winner_call = [0]

    def _select_mixed(scores, alphas_vec, local_alpha, conservative):
        ii = winner_call[0]
        winner_call[0] += 1
        s_vec = np.zeros(n_targets_2, dtype=np.float32)
        a_idx = np.zeros(n_targets_2, dtype=np.int64)
        if ii == 0:
            s_vec[0:2] = 1.0
        elif ii == 1:
            s_vec[2:4] = 1.0
        else:
            s_vec[4:] = 1.0
            a_idx[4:] = np.arange(36)
        ref_idx = backend.argmax(scores[0], 0)
        return (backend.asarray_like(a_idx, ref_idx),
                backend.asarray_like(s_vec, alphas_vec))

    state_2 = {"in_refit": False, "ws_calls": 0, "eigh_calls": 0,
               "caches": [], "fn_refs": []}

    def _wrap_make_ws_2(K_ref, b):
        ws = orig_make_ws(K_ref, b)
        if state_2["in_refit"]:
            state_2["ws_calls"] += 1
            if ws is not None:
                state_2["fn_refs"].append(weakref.ref(ws["check_psd"]))
        return ws

    def _wrap_refit_2(*args, **kwargs):
        state_2["in_refit"] = True
        if "ws_cache" in kwargs and kwargs["ws_cache"] is not None:
            state_2["caches"].append(kwargs["ws_cache"])
        return orig_refit(*args, **kwargs)

    def _wrap_eigh_2(K_mat):
        if state_2["in_refit"]:
            state_2["eigh_calls"] += 1
            assert state_2["ws_calls"] == 1
            assert all(len(c) == 0 for c in state_2["caches"])
            gc.collect()
            assert all(ref() is None for ref in state_2["fn_refs"])
        return orig_eigh(K_mat)

    with monkeypatch.context() as mp:
        mp.setattr(rs_mod, "_select_best_alphas", _select_mixed)
        mp.setattr(rs_mod, "_make_cholesky_workspace", _wrap_make_ws_2)
        mp.setattr(rs_mod, "_try_refit_weights_cholesky", _wrap_refit_2)
        mp.setattr(backend, "eigh", _wrap_eigh_2)
        res_auto = solve_multiple_kernel_ridge_random_search(
            Ks, Y2, n_iter=gammas_2, alphas=alphas, cv=2,
            return_weights="dual", diagonalize_method="auto",
            progress_bar=False)
    assert state_2["ws_calls"] == 1
    assert state_2["eigh_calls"] == 1

    winner_call[0] = 0
    with monkeypatch.context() as mp:
        mp.setattr(rs_mod, "_select_best_alphas", _select_mixed)
        res_eigh = solve_multiple_kernel_ridge_random_search(
            Ks, Y2, n_iter=gammas_2, alphas=alphas, cv=2,
            return_weights="dual", diagonalize_method="eigh",
            progress_bar=False)
    for idx in (0, 1, 2):
        np.testing.assert_allclose(
            backend.to_numpy(res_auto[idx]),
            backend.to_numpy(res_eigh[idx]), rtol=5e-4, atol=5e-4)

    # 3) When an SPD winner allocates a refit workspace and a subsequent
    # indefinite winner fails check_psd, ws_cache is cleared and released
    # before eigh runs.
    X2 = rng.randn(n_samples, 60).astype(np.float32)
    K_indef = X2 @ X2.T - 0.5 * np.eye(n_samples, dtype=np.float32)
    Ks_indef = backend.stack([
        backend.asarray(X0 @ X0.T + np.eye(n_samples, dtype=np.float32)),
        backend.asarray(K_indef),
    ])
    Y3 = backend.asarray(rng.randn(n_samples, 4), dtype=backend.float32)
    alphas_3 = backend.asarray([0.1, 1.0], dtype=backend.float32)
    gammas_3 = backend.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=backend.float32)
    w_call_3 = [0]

    def _select_psd_then_indef(scores, alphas_vec, local_alpha, conservative):
        ii = w_call_3[0]
        w_call_3[0] += 1
        s_vec = np.zeros(4, dtype=np.float32)
        if ii == 0:
            s_vec[0:2] = 1.0
        else:
            s_vec[2:4] = 1.0
        ref_idx = backend.argmax(scores[0], 0)
        return (backend.asarray_like(np.zeros(4, dtype=np.int64), ref_idx),
                backend.asarray_like(s_vec, alphas_vec))

    state_3 = {"in_refit": False, "ws_calls": 0, "eigh_calls": 0,
               "caches": [], "fn_refs": []}

    def _wrap_make_ws_3(K_ref, b):
        ws = orig_make_ws(K_ref, b)
        if state_3["in_refit"]:
            state_3["ws_calls"] += 1
            if ws is not None:
                state_3["fn_refs"].append(weakref.ref(ws["check_psd"]))
        return ws

    def _wrap_refit_3(*args, **kwargs):
        state_3["in_refit"] = True
        if "ws_cache" in kwargs and kwargs["ws_cache"] is not None:
            state_3["caches"].append(kwargs["ws_cache"])
        return orig_refit(*args, **kwargs)

    def _wrap_eigh_3(K_mat):
        if state_3["in_refit"]:
            state_3["eigh_calls"] += 1
            assert state_3["ws_calls"] == 1
            assert all(len(c) == 0 for c in state_3["caches"])
            gc.collect()
            assert all(ref() is None for ref in state_3["fn_refs"])
        return orig_eigh(K_mat)

    with monkeypatch.context() as mp:
        mp.setattr(rs_mod, "_select_best_alphas", _select_psd_then_indef)
        mp.setattr(rs_mod, "_make_cholesky_workspace", _wrap_make_ws_3)
        mp.setattr(rs_mod, "_try_refit_weights_cholesky", _wrap_refit_3)
        mp.setattr(backend, "eigh", _wrap_eigh_3)
        res_3 = solve_multiple_kernel_ridge_random_search(
            Ks_indef, Y3, n_iter=gammas_3, alphas=alphas_3, cv=2,
            return_weights="dual", diagonalize_method="auto",
            progress_bar=False)
    assert state_3["ws_calls"] == 1
    assert state_3["eigh_calls"] == 1
    assert np.all(np.isfinite(backend.to_numpy(res_3[1])))
