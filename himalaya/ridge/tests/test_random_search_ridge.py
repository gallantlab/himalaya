import pytest

import numpy as np
import sklearn.linear_model
import sklearn.model_selection

from himalaya.backend import set_backend
from himalaya.backend import ALL_BACKENDS
from himalaya.utils import assert_array_almost_equal
from himalaya.scoring import r2_score

from himalaya.ridge import GroupRidgeCV
from himalaya.ridge import solve_group_ridge_random_search

GPU_BACKENDS = [
    "cupy",
    "torch_cuda",
]


def _create_dataset(backend):
    n_featuress = (10, 20)
    n_samples = 80
    n_targets = 4
    n_gammas = 3

    Xs = [
        backend.asarray(backend.randn(n_samples, n_features), backend.float64)
        for n_features in n_featuress
    ]

    ws = [
        backend.asarray(backend.randn(n_features, n_targets), backend.float64)
        for n_features in n_featuress
    ]
    Ys = backend.stack([X @ w for X, w in zip(Xs, ws)])
    Y = Ys.sum(0)
    Y += backend.asarray(backend.randn(*Y.shape), backend.float64)

    gammas = backend.asarray(backend.rand(n_gammas, len(Xs)), backend.float64)
    gammas /= gammas.sum(1)[:, None]

    return Xs, Y, gammas


@pytest.mark.parametrize('n_targets_batch', [None, 3])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_group_ridge_random_search_n_targets_batch(
        backend, n_targets_batch):
    _test_solve_group_ridge_random_search(backend=backend,
                                          n_targets_batch=n_targets_batch)


@pytest.mark.parametrize('n_alphas_batch', [None, 2])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_group_ridge_random_search_n_alphas_batch(
        backend, n_alphas_batch):
    _test_solve_group_ridge_random_search(backend=backend,
                                          n_alphas_batch=n_alphas_batch)


def _test_solve_group_ridge_random_search(backend, n_targets_batch=None,
                                          n_alphas_batch=None):
    backend = set_backend(backend)

    Xs, Y, gammas = _create_dataset(backend)
    alphas = backend.asarray_like(backend.logspace(-3, 5, 9), Xs[0])
    n_targets = Y.shape[1]
    cv = sklearn.model_selection.check_cv(10)

    ############
    # run solver
    results = solve_group_ridge_random_search(
        Xs, Y, n_iter=gammas, alphas=alphas, score_func=r2_score, cv=cv,
        n_targets_batch=n_targets_batch, progress_bar=False,
        return_weights=True, n_alphas_batch=n_alphas_batch,
        diagonalize_method="svd")
    best_deltas, refit_weights, cv_scores = results

    #########################################
    # compare with sklearn.linear_model.Ridge
    test_scores = []
    for gamma in gammas:
        X = backend.concatenate(
            [x * backend.sqrt(g) for x, g in zip(Xs, gamma)], 1)
        for train, test in cv.split(X):
            for alpha in alphas:
                model = sklearn.linear_model.Ridge(
                    alpha=backend.to_numpy(alpha), fit_intercept=False)
                model = model.fit(backend.to_numpy(X[train]),
                                  backend.to_numpy(Y[train]))
                predictions = backend.asarray_like(
                    model.predict(backend.to_numpy(X[test])), ref=Y)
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

        # compare primal weights with sklearn.linear_model.Ridge
        X = backend.concatenate(
            [X * backend.sqrt(g) for X, g in zip(Xs, gamma)], 1)
        model = sklearn.linear_model.Ridge(fit_intercept=False,
                                           alpha=backend.to_numpy(alpha))
        w1 = model.fit(backend.to_numpy(X), backend.to_numpy(Y[:, tt])).coef_
        w1 = np.split(w1, np.cumsum([X.shape[1] for X in Xs][:-1]), axis=0)
        w1 = [backend.asarray(w) for w in w1]
        w1_scaled = backend.concatenate(
            [w * backend.sqrt(g) for w, g, in zip(w1, gamma)])
        assert_array_almost_equal(w1_scaled, refit_weights[:, tt], decimal=5)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_different_number_of_samples(backend):
    backend = set_backend(backend)
    Xs, Y, gammas = _create_dataset(backend)

    with pytest.raises(ValueError, match="same number of samples"):
        solve_group_ridge_random_search(Xs[:4], Y[:3])


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_group_ridge_scales_float32_with_small_dirichlet_gamma(backend):
    backend = set_backend(backend)
    random_state = np.random.RandomState(0)
    Xs = [
        backend.asarray(random_state.randn(20, n_features), backend.float32)
        for n_features in (3, 4)
    ]
    Y = backend.asarray(random_state.randn(20, 2), backend.float32)

    # random_state=13 produces a sampled weight that casts to zero in float32.
    model = GroupRidgeCV(
        groups="input",
        cv=2,
        random_state=13,
        solver_params=dict(n_iter=100, progress_bar=False),
    ).fit(Xs, Y)

    assert np.isfinite(backend.to_numpy(model.deltas_)).all()
    assert np.isfinite(backend.to_numpy(model.coef_)).all()


@pytest.mark.parametrize('backend', ALL_BACKENDS)
@pytest.mark.parametrize(
    "gamma_dtype, small_gamma",
    [
        ("float64", 1e-46),
        ("float32", np.nextafter(np.float32(0), np.float32(1))),
    ],
)
def test_group_ridge_scales_float32_with_small_explicit_gamma(
    backend, gamma_dtype, small_gamma
):
    backend = set_backend(backend)
    random_state = np.random.RandomState(1)
    Xs = [
        backend.asarray(random_state.randn(20, n_features), backend.float32)
        for n_features in (3, 4)
    ]
    Y = backend.asarray(random_state.randn(20, 2), backend.float32)
    gammas = np.array([[0.5, 0.5], [small_gamma, 1.0]], dtype=gamma_dtype)
    original_gammas = gammas.copy()

    deltas, coefficients, scores = solve_group_ridge_random_search(
        Xs,
        Y,
        n_iter=gammas,
        cv=2,
        return_weights=True,
        progress_bar=False,
    )

    assert np.isfinite(backend.to_numpy(deltas)).all()
    assert np.isfinite(backend.to_numpy(coefficients)).all()
    assert np.isfinite(backend.to_numpy(scores)).all()
    expected_delta = np.log(np.finfo("float32").tiny)
    assert np.isclose(backend.to_numpy(deltas), expected_delta).any()
    assert np.array_equal(gammas, original_gammas)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_group_ridge_float32_small_gamma_with_large_alpha(backend):
    backend = set_backend(backend)
    random_state = np.random.RandomState(1)
    Xs = [
        backend.asarray(random_state.randn(20, n_features), backend.float32)
        for n_features in (3, 4)
    ]
    Y = backend.asarray(random_state.randn(20, 2), backend.float32)
    gammas = np.array([[0.0, 1.0]], dtype="float32")
    alpha = 1e8

    deltas, coefficients, scores = solve_group_ridge_random_search(
        Xs,
        Y,
        n_iter=gammas,
        alphas=alpha,
        cv=2,
        return_weights=True,
        progress_bar=False,
    )

    deltas_np = backend.to_numpy(deltas)
    assert np.isfinite(deltas_np).all()
    assert np.isfinite(backend.to_numpy(coefficients)).all()
    assert np.isfinite(backend.to_numpy(scores)).all()
    expected_delta = np.log(np.finfo("float32").tiny) - np.log(alpha)
    assert np.isclose(deltas_np[0], expected_delta, rtol=1e-5).all()


def test_group_ridge_clamps_using_post_cast_dtype(monkeypatch):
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
    Y = random_state.randn(20, 2)
    gammas = np.array([[0.5, 0.5], [1e-46, 1.0]], dtype="float64")

    deltas, coefficients, scores = solve_group_ridge_random_search(
        Xs,
        Y,
        n_iter=gammas,
        cv=2,
        return_weights=True,
        progress_bar=False,
    )

    assert np.isfinite(deltas).all()
    assert np.isfinite(coefficients).all()
    assert np.isfinite(scores).all()
    expected_delta = np.log(np.finfo("float32").tiny)
    assert np.isclose(deltas, expected_delta).any()


@pytest.mark.parametrize('backend', GPU_BACKENDS)
def test_solve_group_ridge_random_search_Y_in_cpu(backend):
    """Test that Y_in_cpu=True works correctly with GPU backends.

    Regression test for device mismatch when indexing CPU tensor Y with GPU
    indices (train/test splits) during cross-validation.
    """
    backend = set_backend(backend)

    Xs, Y, gammas = _create_dataset(backend)
    # Keep Y on CPU while Xs are on GPU
    Y_cpu = backend.to_cpu(Y)
    alphas = backend.asarray_like(backend.logspace(-3, 5, 9), Xs[0])
    cv = sklearn.model_selection.check_cv(5)

    # This should not raise a device mismatch error
    results = solve_group_ridge_random_search(
        Xs, Y_cpu, n_iter=gammas, alphas=alphas, score_func=r2_score, cv=cv,
        progress_bar=False, return_weights=True, Y_in_cpu=True,
        diagonalize_method="svd")
    best_deltas, refit_weights, cv_scores = results

    # Results should be on CPU (since Y_in_cpu=True)
    assert not backend.is_in_gpu(cv_scores)


@pytest.mark.parametrize('fit_intercept', [False, True])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_group_ridge_random_search_winner_take_all_and_fast_paths(
        backend, fit_intercept):
    """Test zero-gamma winner-take-all candidates (np.eye) and equivalence
    between fast built-in scoring and generic custom callable scoring."""
    from himalaya.scoring import l2_neg_loss
    backend = set_backend(backend)

    Xs, Y, _ = _create_dataset(backend)
    alphas = backend.asarray_like(backend.logspace(-2, 14, 16), Xs[0])
    gammas = backend.asarray_like(np.eye(len(Xs)), Xs[0])
    cv = sklearn.model_selection.KFold(n_splits=5, shuffle=False)

    def custom_l2(y_true, y_pred):
        return l2_neg_loss(y_true, y_pred)

    res_fast = solve_group_ridge_random_search(
        Xs, Y, n_iter=gammas, alphas=alphas, score_func=l2_neg_loss,
        cv=cv, fit_intercept=fit_intercept, return_weights=True,
        n_targets_batch=2, progress_bar=False)
    res_ref = solve_group_ridge_random_search(
        Xs, Y, n_iter=gammas, alphas=alphas, score_func=custom_l2,
        cv=cv, fit_intercept=fit_intercept, return_weights=True,
        n_alphas_batch=4, progress_bar=False)

    decimal = 3 if backend.name == "torch_mps" else 10
    assert not np.any(np.isnan(backend.to_numpy(res_fast[1])))
    assert not np.any(np.isnan(backend.to_numpy(res_fast[2])))
    assert_array_almost_equal(res_fast[2], res_ref[2], decimal=decimal)
    assert_array_almost_equal(res_fast[1], res_ref[1], decimal=decimal)
    if fit_intercept:
        assert_array_almost_equal(res_fast[3], res_ref[3], decimal=decimal)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_solve_group_ridge_random_search_options_and_errors(backend):
    backend = set_backend(backend)
    Xs, Y, gammas = _create_dataset(backend)
    alphas = backend.asarray_like(backend.logspace(-2, 3, 6), Xs[0])

    deltas, weights, cv_scores = solve_group_ridge_random_search(
        Xs, backend.to_cpu(Y), n_iter=4, alphas=alphas, local_alpha=False,
        jitter_alphas=True, random_state=0, return_weights=True,
        n_targets_batch_refit=2, Y_in_cpu=True, progress_bar=False)
    deltas_np = backend.to_numpy(deltas)
    for row in deltas_np:
        assert np.allclose(row[0], row)
    assert weights.shape == (sum(X.shape[1] for X in Xs), Y.shape[1])
    assert cv_scores.shape == (4, Y.shape[1])

    # Scalar alpha and fit_intercept=True with return_weights=False
    _, weights_none, _, intercept_none = solve_group_ridge_random_search(
        Xs, Y, n_iter=gammas, alphas=1.0, fit_intercept=True,
        return_weights=False, progress_bar=False)
    assert weights_none is None
    assert intercept_none is None

    # Warning when n_samples < n_features
    with pytest.warns(UserWarning, match="slower than solving multiple-kernel"):
        solve_group_ridge_random_search(
            [X[:10] for X in Xs], Y[:10], n_iter=gammas, alphas=1.0,
            cv=2, progress_bar=False, warn=True)

    with pytest.raises(ValueError, match="Unknown parameter n_iter"):
        solve_group_ridge_random_search(
            Xs, Y, n_iter=backend.ones_like(Y, shape=(2, )))

    with pytest.raises(ValueError, match="Unknown method"):
        solve_group_ridge_random_search(
            Xs, Y, n_iter=gammas, diagonalize_method="eigh")
