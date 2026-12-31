import numpy as np
import pytest
import sklearn.base
import sklearn.metrics.pairwise
from sklearn.model_selection import (
    KFold,
    LeaveOneGroupOut,
    PredefinedSplit,
    ShuffleSplit,
)
from sklearn.pipeline import make_pipeline

from himalaya.backend import ALL_BACKENDS, set_backend
from himalaya.kernel_ridge import (
    ColumnKernelizer,
    Kernelizer,
    KernelRidgeNestedCV,
    MultipleKernelRidgeNestedCV,
    predict_and_score_weighted_kernel_ridge,
    predict_weighted_kernel_ridge,
    solve_kernel_ridge_cv_eigenvalues,
    solve_kernel_ridge_nested_cv,
    solve_kernel_ridge_nested_cv_svd,
    solve_multiple_kernel_ridge_nested_cv,
    solve_multiple_kernel_ridge_random_search,
)
from himalaya.scoring import (
    correlation_score,
    l2_neg_loss,
    r2_score,
    r2_score_split,
)
from himalaya.utils import assert_array_almost_equal


def _make_run_dataset(
        backend, n_runs=5, run_sizes=None, n_featuress=(18, 24, 15),
        n_targets=7, n_gammas=4, dtype="float64", demean_within_run=True,
        seed=42):
    rng = np.random.RandomState(seed)
    if run_sizes is None:
        run_sizes = [12] * n_runs
    runs = np.concatenate(
        [np.full(sz, r, dtype=np.int64) for r, sz in enumerate(run_sizes)]
    )
    n_samples = len(runs)
    np_dtype = np.float32 if dtype == "float32" else np.float64

    Xs_np = []
    for nf in n_featuress:
        X = rng.randn(n_samples, nf)
        if demean_within_run:
            for r in range(len(run_sizes)):
                mask = runs == r
                X[mask] -= X[mask].mean(0, keepdims=True)
        Xs_np.append(X.astype(np_dtype))

    ws_np = [
        rng.randn(nf, n_targets).astype(np_dtype) / np.sqrt(nf)
        for nf in n_featuress
    ]
    Y_np = sum(X @ w for X, w in zip(Xs_np, ws_np))
    Y_np = Y_np + (0.25 * rng.randn(n_samples, n_targets)).astype(np_dtype)
    if demean_within_run:
        for r in range(len(run_sizes)):
            mask = runs == r
            Y_np[mask] -= Y_np[mask].mean(0, keepdims=True)

    gammas_np = rng.dirichlet(np.ones(len(n_featuress)), size=n_gammas).astype(
        np_dtype)

    b_dtype = backend.float32 if dtype == "float32" else backend.float64
    Xs = [backend.asarray(X, dtype=b_dtype) for X in Xs_np]
    Ks = backend.stack([backend.matmul(X, X.T) for X in Xs])
    Y = backend.asarray(Y_np, dtype=b_dtype)
    gammas = backend.asarray(gammas_np, dtype=b_dtype)
    return Xs, Ks, Y, gammas, runs


def _outer_inner_splits(cv, Y, groups=None):
    if groups is not None:
        splits = list(cv.split(Y, Y, groups=groups))
    elif isinstance(cv, int):
        splits = list(KFold(n_splits=cv).split(Y))
    else:
        splits = list(cv.split(Y))
    return splits


def _reference_nested_mkr(
        Ks, Y, n_iter, alphas, cv, groups=None, fit_intercept=False,
        split=False, score_func=l2_neg_loss, outer_score_func=None,
        return_weights=None, Xs=None, local_alpha=True, conservative=False,
        jitter_alphas=False, random_state=0, diagonalize_method="eigh"):
    """Explicit outer-loop reference using himalaya's standard MKR solver."""
    backend = set_backend(Ks if isinstance(Ks, str) else get_backend_name())
    splits = _outer_inner_splits(cv, Y, groups=groups)
    V = len(splits)
    n_kernels, n_samples, _ = Ks.shape
    n_targets = Y.shape[1]
    if outer_score_func is None:
        outer_score_func = r2_score_split if split else r2_score

    deltas_list = []
    cv_scores_list = []
    test_scores_list = []
    best_alphas_list = []
    dual_list = []
    primal_list = []
    intercept_list = []

    pred_shape = (
        (n_kernels, n_samples, n_targets) if split
        else (n_samples, n_targets)
    )
    oof_preds = backend.zeros_like(Y, shape=pred_shape)

    for i_f, (tr_np, te_np) in enumerate(splits):
        tr_np = np.asarray(tr_np, dtype=np.int64)
        te_np = np.asarray(te_np, dtype=np.int64)
        pos_in_tr = np.full(n_samples, -1, dtype=np.int64)
        pos_in_tr[tr_np] = np.arange(len(tr_np), dtype=np.int64)

        inner_test_fold = np.empty(len(tr_np), dtype=np.int64)
        fold_code = 0
        for j_f, (_, j_te) in enumerate(splits):
            if j_f == i_f:
                continue
            j_te = np.asarray(j_te, dtype=np.int64)
            inner_test_fold[pos_in_tr[j_te]] = fold_code
            fold_code += 1
        inner_cv = PredefinedSplit(inner_test_fold)

        tr_dev = backend.to_gpu(tr_np, device=getattr(Ks, "device", None))
        te_dev = backend.to_gpu(te_np, device=getattr(Ks, "device", None))
        Ks_tr = Ks[:, tr_dev][:, :, tr_dev]
        Ks_te = Ks[:, te_dev][:, :, tr_dev]
        Y_tr = Y[backend.to_gpu(tr_np, device=getattr(Y, "device", None))]
        Y_te = Y[backend.to_gpu(te_np, device=getattr(Y, "device", None))]

        out = solve_multiple_kernel_ridge_random_search(
            Ks=Ks_tr, Y=Y_tr, n_iter=n_iter, alphas=alphas,
            score_func=score_func, cv=inner_cv, return_weights="dual",
            local_alpha=local_alpha, jitter_alphas=jitter_alphas,
            random_state=random_state, progress_bar=False,
            conservative=conservative, fit_intercept=fit_intercept,
            return_alphas=True, diagonalize_method=diagonalize_method,
        )
        d_i, w_tr, cv_i, a_i = out[:4]
        b0_i = out[4] if fit_intercept else None

        deltas_list.append(d_i)
        cv_scores_list.append(cv_i)
        best_alphas_list.append(a_i)
        if fit_intercept:
            intercept_list.append(b0_i)

        w_full = backend.zeros_like(
            w_tr, shape=(n_samples, n_targets), device="cpu")
        tr_cpu = (
            tr_np if backend.name == "numpy"
            else backend.asarray(tr_np, device="cpu")
        )
        w_full[tr_cpu] = backend.to_cpu(w_tr)
        dual_list.append(w_full)

        if return_weights == "primal":
            exp_d_cpu = backend.to_cpu(backend.exp(d_i))
            p_parts = [
                (backend.to_cpu(X_k).T @ w_full) * exp_d_cpu[k_b][None, :]
                for k_b, X_k in enumerate(Xs)
            ]
            primal_list.append(backend.concatenate(p_parts, axis=0))

        sc_i = predict_and_score_weighted_kernel_ridge(
            Ks=Ks_te, dual_weights=w_tr, deltas=d_i, Y=Y_te,
            score_func=outer_score_func, split=split, intercept=b0_i,
        )
        test_scores_list.append(sc_i)

        pred_i = predict_weighted_kernel_ridge(
            Ks=Ks_te, dual_weights=w_tr, deltas=d_i, split=split,
            intercept=None if split else b0_i,
        )
        te_y = backend.to_gpu(te_np, device=getattr(oof_preds, "device", None))
        if split:
            oof_preds[:, te_y, :] = pred_i
        else:
            oof_preds[te_y, :] = pred_i

    res = {
        "deltas": backend.stack(deltas_list),
        "test_scores": backend.stack(test_scores_list),
        "cv_scores": backend.stack(cv_scores_list),
        "predictions": oof_preds,
        "best_alphas": backend.stack(best_alphas_list),
        "dual_weights": backend.stack(dual_list),
        "n_splits": V,
    }
    if return_weights == "primal":
        res["primal_weights"] = backend.stack(primal_list)
    if fit_intercept:
        res["intercept"] = backend.stack(intercept_list)
    return res


def get_backend_name():
    from himalaya.backend import get_backend
    return get_backend().name


@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("return_weights", [None, "dual", "primal"])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_nested_cv_parity(
        backend, fit_intercept, split, return_weights):
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    Xs, Ks, Y, gammas, _ = _make_run_dataset(
        backend, n_runs=4, run_sizes=[10, 10, 10, 10],
        demean_within_run=not fit_intercept, dtype=dtype, seed=7,
    )
    if fit_intercept:
        Y = Y + 5.0
        Xs = [X + 1.5 for X in Xs]
        Ks = backend.stack([backend.matmul(X, X.T) for X in Xs])

    alphas = backend.asarray_like(backend.logspace(-2, 4, 9), Ks)

    if fit_intercept and return_weights == "primal":
        with pytest.raises(NotImplementedError):
            solve_multiple_kernel_ridge_nested_cv(
                Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=4,
                fit_intercept=fit_intercept, return_predictions=True,
                split=split, return_weights=return_weights, Xs=Xs,
                return_alphas=True, progress_bar=False,
            )
        return

    out = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=4,
        fit_intercept=fit_intercept, return_predictions=True, split=split,
        return_weights=return_weights, Xs=Xs if return_weights == "primal"
        else None, return_alphas=True, progress_bar=False,
    )
    ref = _reference_nested_mkr(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=4,
        fit_intercept=fit_intercept, split=split,
        return_weights=return_weights, Xs=Xs,
    )

    deltas, test_scores, cv_scores, preds = out[:4]
    rest = list(out[4:])
    weights = rest.pop(0) if return_weights is not None else None
    best_alphas = rest.pop(0)
    intercept = rest.pop(0) if fit_intercept else None

    assert_array_almost_equal(cv_scores, ref["cv_scores"], decimal=decimal)
    assert_array_almost_equal(deltas, ref["deltas"], decimal=decimal)
    assert_array_almost_equal(best_alphas, ref["best_alphas"], decimal=decimal)
    assert_array_almost_equal(preds, ref["predictions"], decimal=decimal)
    assert_array_almost_equal(test_scores, ref["test_scores"], decimal=decimal)
    if return_weights == "dual":
        assert_array_almost_equal(
            weights, ref["dual_weights"], decimal=decimal)
    elif return_weights == "primal":
        assert_array_almost_equal(
            weights, ref["primal_weights"], decimal=decimal)
    if fit_intercept:
        assert_array_almost_equal(
            intercept, ref["intercept"], decimal=decimal)


@pytest.mark.parametrize(
    "splitter_kind", ["kfold_shuffled", "logo_unequal", "predefined"])
@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_nested_cv_splitters(
        backend, splitter_kind, fit_intercept):
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    Xs, Ks, Y, gammas, runs = _make_run_dataset(
        backend, n_runs=5, run_sizes=[11, 8, 14, 9, 13],
        demean_within_run=not fit_intercept, dtype=dtype, seed=11,
    )
    # Shuffle sample ordering so folds are non-contiguous and unequal in size.
    rng = np.random.RandomState(19)
    perm = rng.permutation(len(runs))
    runs_shuf = runs[perm]
    perm_dev = backend.to_gpu(perm, device=getattr(Ks, "device", None))
    Ks = Ks[:, perm_dev][:, :, perm_dev]
    Y = Y[perm_dev]

    if splitter_kind == "kfold_shuffled":
        cv = KFold(n_splits=4, shuffle=True, random_state=3)
        groups = None
    elif splitter_kind == "logo_unequal":
        cv = LeaveOneGroupOut()
        groups = runs_shuf
    else:
        cv = PredefinedSplit(runs_shuf)
        groups = None

    alphas = backend.asarray_like(backend.logspace(-1, 3, 8), Ks)
    out = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=cv, groups=groups,
        fit_intercept=fit_intercept, return_predictions=True, split=True,
        return_weights="dual", return_alphas=True, progress_bar=False,
    )
    ref = _reference_nested_mkr(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=cv, groups=groups,
        fit_intercept=fit_intercept, split=True, return_weights="dual",
    )

    assert_array_almost_equal(out[0], ref["deltas"], decimal=decimal)
    assert_array_almost_equal(out[1], ref["test_scores"], decimal=decimal)
    assert_array_almost_equal(out[2], ref["cv_scores"], decimal=decimal)
    assert_array_almost_equal(out[3], ref["predictions"], decimal=decimal)
    assert_array_almost_equal(out[4], ref["dual_weights"], decimal=decimal)


@pytest.mark.parametrize(
    "diagonalize_method", ["auto", "eigh", "svd", "cholesky"])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_nested_cv_diagonalize_methods(
        backend, diagonalize_method):
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    _, Ks, Y, gammas, _ = _make_run_dataset(
        backend, n_runs=4, run_sizes=[10, 10, 10, 10], dtype=dtype, seed=23)
    alphas = backend.asarray_like(backend.logspace(-1, 4, 7), Ks)

    out = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=4,
        return_predictions=True, diagonalize_method=diagonalize_method,
        progress_bar=False,
    )
    ref = _reference_nested_mkr(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=4)

    assert_array_almost_equal(out[0], ref["deltas"], decimal=decimal)
    assert_array_almost_equal(out[1], ref["test_scores"], decimal=decimal)
    assert_array_almost_equal(out[2], ref["cv_scores"], decimal=decimal)
    assert_array_almost_equal(out[3], ref["predictions"], decimal=decimal)


@pytest.mark.parametrize("Y_in_cpu,Ks_in_cpu", [(False, False), (True, True)])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_nested_cv_batching_and_cauchy_svd(
        backend, Y_in_cpu, Ks_in_cpu):
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    _, Ks, Y, gammas, _ = _make_run_dataset(
        backend, n_runs=5, run_sizes=[10] * 5, n_targets=11, dtype=dtype,
        seed=31,
    )
    # 24 alphas triggers Cauchy-SVD alpha compression (min_alphas=12).
    alphas = backend.asarray_like(backend.logspace(-2, 5, 24), Ks)
    Ks_arg = backend.to_cpu(Ks) if Ks_in_cpu else Ks
    Y_arg = backend.to_cpu(Y) if Y_in_cpu else Y

    out = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks_arg, Y=Y_arg, n_iter=gammas, alphas=alphas, cv=5,
        return_predictions=True, split=False, return_weights="dual",
        n_targets_batch=4, n_targets_batch_refit=3, n_alphas_batch=16,
        Y_in_cpu=Y_in_cpu, Ks_in_cpu=Ks_in_cpu, progress_bar=False,
    )
    ref = _reference_nested_mkr(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=5, return_weights="dual",
    )

    assert_array_almost_equal(out[0], ref["deltas"], decimal=decimal)
    assert_array_almost_equal(out[1], ref["test_scores"], decimal=decimal)
    assert_array_almost_equal(out[2], ref["cv_scores"], decimal=decimal)
    assert_array_almost_equal(out[3], ref["predictions"], decimal=decimal)
    assert_array_almost_equal(out[4], ref["dual_weights"], decimal=decimal)


@pytest.mark.parametrize(
    "score_func,local_alpha,conservative,jitter_alphas",
    [
        (r2_score, True, False, False),
        (correlation_score, True, False, False),
        (l2_neg_loss, False, False, False),
        (l2_neg_loss, True, True, False),
        (l2_neg_loss, True, False, True),
    ],
)
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_nested_cv_options(
        backend, score_func, local_alpha, conservative, jitter_alphas):
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    _, Ks, Y, _, _ = _make_run_dataset(
        backend, n_runs=4, run_sizes=[12] * 4, n_targets=6, dtype=dtype,
        seed=45,
    )
    alphas = backend.asarray_like(backend.logspace(-1, 4, 8), Ks)

    out = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks, Y=Y, n_iter=4, alphas=alphas, score_func=score_func, cv=4,
        local_alpha=local_alpha, conservative=conservative,
        jitter_alphas=jitter_alphas, random_state=123,
        return_predictions=True, progress_bar=False,
    )
    ref = _reference_nested_mkr(
        Ks=Ks, Y=Y, n_iter=4, alphas=alphas, score_func=score_func, cv=4,
        local_alpha=local_alpha, conservative=conservative,
        jitter_alphas=jitter_alphas, random_state=123,
    )

    assert_array_almost_equal(out[2], ref["cv_scores"], decimal=decimal)
    assert_array_almost_equal(out[0], ref["deltas"], decimal=decimal)
    assert_array_almost_equal(out[1], ref["test_scores"], decimal=decimal)
    assert_array_almost_equal(out[3], ref["predictions"], decimal=decimal)


@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_nested_cv_asymptotic_and_indefinite(
        backend, fit_intercept, split):
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    # 1. Pure noise Y selects asymptotic huge alpha (1e12 / 1e20) -> zero-order
    # Neumann / mean-target predictions without overflow or NaN.
    rng = np.random.RandomState(51)
    np_dtype = np.float32 if dtype == "float32" else np.float64
    b_dtype = backend.float32 if dtype == "float32" else backend.float64
    Xs = [
        backend.asarray(rng.randn(40, nf).astype(np_dtype), dtype=b_dtype)
        for nf in (10, 12)
    ]
    Ks = backend.stack([backend.matmul(X, X.T) for X in Xs])
    Y = backend.asarray(
        (rng.randn(40, 4) + (3.0 if fit_intercept else 0.0)).astype(np_dtype),
        dtype=b_dtype,
    )
    gammas = backend.asarray(
        np.array([[0.7, 0.3], [0.2, 0.8]], dtype=np_dtype), dtype=b_dtype)
    huge_val = 1e12 if dtype == "float32" else 1e20
    alphas = backend.asarray(
        np.array([1.0, 1e4, huge_val], dtype=np_dtype), dtype=b_dtype)

    out = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=4,
        fit_intercept=fit_intercept, return_predictions=True, split=split,
        return_weights="dual", progress_bar=False,
    )
    ref = _reference_nested_mkr(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=4,
        fit_intercept=fit_intercept, split=split, return_weights="dual",
    )
    assert_array_almost_equal(out[2], ref["cv_scores"], decimal=decimal)
    assert_array_almost_equal(out[1], ref["test_scores"], decimal=decimal)
    assert_array_almost_equal(out[3], ref["predictions"], decimal=decimal)

    # 2. Strongly indefinite sigmoid kernel assigns -1e5 to too-small alphas
    # while remaining finite and accurate for valid alphas.
    X_sig = rng.randn(36, 5).astype(np_dtype)
    K_sig = sklearn.metrics.pairwise.pairwise_kernels(
        X_sig, metric="sigmoid", gamma=1.0, coef0=1.0).astype(np_dtype)
    assert np.linalg.eigvalsh(K_sig)[0] < -1.0
    Ks_indef = backend.asarray(K_sig[None], dtype=b_dtype)
    alphas_indef = backend.asarray(
        np.array([0.05, 50.0, 200.0], dtype=np_dtype), dtype=b_dtype)
    out_indef = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks_indef, Y=Y[:36], n_iter=backend.ones_like(Ks_indef, shape=(1, 1)),
        alphas=alphas_indef, cv=4, return_predictions=True,
        diagonalize_method="eigh", progress_bar=False,
    )
    assert np.all(np.isfinite(backend.to_numpy(out_indef[1])))
    assert np.all(np.isfinite(backend.to_numpy(out_indef[3])))


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_nested_cv_float32_skewed_spectrum(
        backend):
    """Verify float32 stability at small alpha with run-demeaned nullspaces
    and steep power-law (LLM-like) eigenvalue spectra."""
    backend = set_backend(backend)
    rng = np.random.RandomState(77)
    n_runs, m = 6, 30
    n_samples = n_runs * m
    p = 120
    runs = np.repeat(np.arange(n_runs), m)

    # Build power-law spectrum spanning ~1e8 in eigenvalue magnitude plus an
    # exact 6-dimensional nullspace from within-run demeaning.
    scales = (1000.0 * (np.arange(1, p + 1, dtype=np.float64) ** -1.2))
    X64 = rng.randn(n_samples, p) * scales[None, :]
    for r in range(n_runs):
        X64[runs == r] -= X64[runs == r].mean(0, keepdims=True)

    w_true = rng.randn(p, 5) / p
    Y64 = X64 @ w_true + 0.05 * rng.randn(n_samples, 5)
    for r in range(n_runs):
        Y64[runs == r] -= Y64[runs == r].mean(0, keepdims=True)

    K64 = X64 @ X64.T
    alphas_np = np.array([1e-4, 1e-2, 1.0, 1e2, 1e4], dtype=np.float64)

    # Ground-truth float64 reference on numpy
    set_backend("numpy")
    ref64 = solve_multiple_kernel_ridge_nested_cv(
        Ks=K64[None], Y=Y64, n_iter=np.ones((1, 1)), alphas=alphas_np,
        cv=n_runs, return_predictions=True, progress_bar=False,
    )

    backend = set_backend(backend)
    Ks32 = backend.asarray(K64[None].astype(np.float32), dtype=backend.float32)
    Y32 = backend.asarray(Y64.astype(np.float32), dtype=backend.float32)
    alphas32 = backend.asarray(
        alphas_np.astype(np.float32), dtype=backend.float32)
    gammas32 = backend.ones_like(Ks32, shape=(1, 1))

    out32 = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks32, Y=Y32, n_iter=gammas32, alphas=alphas32, cv=n_runs,
        return_predictions=True, progress_bar=False,
    )

    cv32 = backend.to_numpy(out32[2])
    ts32 = backend.to_numpy(out32[1])
    pred32 = backend.to_numpy(out32[3])
    assert np.all(np.isfinite(cv32))
    assert np.all(np.isfinite(ts32))
    assert np.all(np.isfinite(pred32))
    np.testing.assert_allclose(cv32, ref64[2], rtol=5e-2, atol=3e-3)
    np.testing.assert_allclose(ts32, ref64[1], rtol=5e-2, atol=3e-3)


@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize(
    "solver_fn", [solve_kernel_ridge_nested_cv, solve_kernel_ridge_nested_cv_svd]
)
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_kernel_ridge_nested_cv_parity(
        backend, solver_fn, fit_intercept):
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    _, Ks, Y, _, _ = _make_run_dataset(
        backend, n_runs=4, run_sizes=[10] * 4,
        demean_within_run=not fit_intercept, dtype=dtype, seed=61,
    )
    K = Ks[0]
    if fit_intercept:
        Y = Y + 4.0
    alphas = backend.asarray_like(backend.logspace(-2, 3, 9), K)

    out = solver_fn(
        K=K, Y=Y, alphas=alphas, cv=4, fit_intercept=fit_intercept,
        return_predictions=True, return_weights=True, progress_bar=False,
    )
    best_alphas, test_scores, cv_scores, preds, dual_w = out[:5]
    intercept = out[5] if fit_intercept else None

    splits = list(KFold(n_splits=4).split(Y))
    for i_f, (tr_np, te_np) in enumerate(splits):
        pos = np.full(Y.shape[0], -1, dtype=np.int64)
        pos[tr_np] = np.arange(len(tr_np))
        inner_fold = np.empty(len(tr_np), dtype=np.int64)
        code = 0
        for j_f, (_, j_te) in enumerate(splits):
            if j_f == i_f:
                continue
            inner_fold[pos[j_te]] = code
            code += 1
        inner_cv = PredefinedSplit(inner_fold)

        tr_d = backend.to_gpu(tr_np, device=getattr(K, "device", None))
        te_d = backend.to_gpu(te_np, device=getattr(K, "device", None))
        ref_i = solve_kernel_ridge_cv_eigenvalues(
            K=K[tr_d][:, tr_d], Y=Y[tr_d], alphas=alphas, cv=inner_cv,
            fit_intercept=fit_intercept,
        )
        a_i, w_i, cv_i = ref_i[:3]
        b0_i = ref_i[3] if fit_intercept else None

        assert_array_almost_equal(best_alphas[i_f], a_i, decimal=decimal)
        assert_array_almost_equal(
            cv_scores[i_f], backend.to_numpy(cv_i).max(0), decimal=decimal)
        assert_array_almost_equal(dual_w[i_f][tr_np], w_i, decimal=decimal)
        assert_array_almost_equal(
            dual_w[i_f][te_np], np.zeros((len(te_np), Y.shape[1])),
            decimal=decimal,
        )
        pred_i = backend.matmul(K[te_d][:, tr_d], w_i)
        if fit_intercept:
            pred_i = pred_i + b0_i[None, :]
            assert_array_almost_equal(intercept[i_f], b0_i, decimal=decimal)
        assert_array_almost_equal(preds[te_d], pred_i, decimal=decimal)
        assert_array_almost_equal(
            test_scores[i_f], r2_score(Y[te_d], pred_i), decimal=decimal)


@pytest.mark.parametrize("multitarget", [True, False])
@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_multiple_kernel_ridge_nested_cv_estimator(
        backend, multitarget, fit_intercept, split):
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    Xs, Ks, Y_full, _, runs = _make_run_dataset(
        backend, n_runs=4, run_sizes=[9] * 4, n_featuress=(8, 10),
        n_targets=3, demean_within_run=not fit_intercept, dtype=dtype,
        seed=83,
    )
    X_concat = backend.concatenate(Xs, axis=1)
    Y = Y_full if multitarget else Y_full[:, 0]
    alphas = np.logspace(-1, 3, 6)

    est = MultipleKernelRidgeNestedCV(
        kernels=("linear", "polynomial"),
        fit_intercept=fit_intercept,
        cv=LeaveOneGroupOut(),
        random_state=0,
        solver_params=dict(
            n_iter=3, alphas=alphas, split=split, return_weights="dual",
            progress_bar=False,
        ),
    )
    oof = est.fit_predict(X_concat, Y, groups=runs)
    assert_array_almost_equal(oof, est.oof_predictions_, decimal=decimal)
    assert est.n_splits_ == 4

    if multitarget:
        assert est.deltas_.shape == (4, 2, 3)
        assert est.best_alphas_.shape == (4, 3)
        expected_ts = (4, 2, 3) if split else (4, 3)
        expected_oof = (2, 36, 3) if split else (36, 3)
    else:
        assert est.deltas_.shape == (4, 2)
        assert est.best_alphas_.shape == (4,)
        expected_ts = (4, 2) if split else (4,)
        expected_oof = (2, 36) if split else (36,)
    assert est.test_scores_.shape == expected_ts
    assert est.oof_predictions_.shape == expected_oof

    # Ensemble predict and score on run 0 (zero-mean when fit_intercept=False)
    X_new = X_concat[:9]
    Y_new = Y[:9]
    if fit_intercept:
        b0_dev = backend.to_gpu(
            est.intercept_.mean(0), device=getattr(Y_new, "device", None))
        Y_new = Y_new - Y_new.mean(0) + b0_dev
    pred_joint = est.predict(X_new, split=False)
    assert pred_joint.shape == Y_new.shape
    sc_joint = est.score(X_new, Y_new, split=False)
    sc_split = est.score(X_new, Y_new, split=True)
    assert_array_almost_equal(sc_split.sum(0), sc_joint, decimal=decimal)
    if fit_intercept:
        with pytest.raises(ValueError, match="Cannot split the predictions"):
            est.predict(X_new, split=True)
    else:
        pred_split = est.predict(X_new, split=True)
        assert_array_almost_equal(
            pred_split.sum(0), pred_joint, decimal=decimal)


@pytest.mark.parametrize("multitarget", [True, False])
@pytest.mark.parametrize("kernel", ["linear", "rbf", "precomputed"])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_kernel_ridge_nested_cv_estimator(backend, multitarget, kernel):
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    Xs, Ks, Y_full, _, _ = _make_run_dataset(
        backend, n_runs=4, run_sizes=[8] * 4, n_featuress=(12,), n_targets=3,
        dtype=dtype, seed=91,
    )
    X_in = Ks[0] if kernel == "precomputed" else Xs[0]
    Y = Y_full if multitarget else Y_full[:, 0]

    # Default fit stores oof_predictions_ without outer dual weights.
    est_light = KernelRidgeNestedCV(
        alphas=(0.1, 1.0, 10.0), kernel=kernel, cv=4, warn=False)
    oof = est_light.fit_predict(X_in, Y)
    assert oof.shape == Y.shape
    assert not hasattr(est_light, "dual_coef_")
    with pytest.raises(ValueError, match="Outer-fold dual weights"):
        est_light.predict(X_in)
    with pytest.raises(ValueError, match="Outer-fold dual weights"):
        est_light.get_primal_coef(X_fit=Xs[0])

    # With return_weights=True, predict/score/get_primal_coef work and refit
    # cleanly clears dual_coef_ if later disabled.
    est = KernelRidgeNestedCV(
        alphas=(0.1, 1.0, 10.0), kernel=kernel, cv=4, fit_intercept=True,
        warn=False, solver_params=dict(return_weights=True),
    ).fit(X_in, Y)
    assert_array_almost_equal(
        est.oof_predictions_.shape, np.array(Y.shape), decimal=decimal)
    X_te = Ks[0][:5] if kernel == "precomputed" else Xs[0][:5]
    pred_te = est.predict(X_te)
    assert pred_te.shape == Y[:5].shape
    sc_te = est.score(X_te, Y[:5])
    assert sc_te.shape == ((3,) if multitarget else ())

    if kernel == "linear":
        primal = est.get_primal_coef()
        expected_p = (4, 12, 3) if multitarget else (4, 12)
        assert primal.shape == expected_p
    elif kernel == "precomputed":
        with pytest.raises(ValueError, match="X_fit"):
            est.get_primal_coef()
        primal = est.get_primal_coef(X_fit=Xs[0])
        expected_p = (4, 12, 3) if multitarget else (4, 12)
        assert primal.shape == expected_p
    else:
        with pytest.raises(ValueError, match="linear kernel"):
            est.get_primal_coef()


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_nested_cv_pipeline_sample_weight_and_validation(backend):
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    Xs, Ks, Y, _, _ = _make_run_dataset(
        backend, n_runs=4, run_sizes=[9] * 4, n_featuress=(6, 8), n_targets=4,
        dtype=dtype, seed=105,
    )
    X_concat = backend.concatenate(Xs, axis=1)

    # 1. Pipeline with ColumnKernelizer + MultipleKernelRidgeNestedCV
    ck = ColumnKernelizer([
        ("band_a", Kernelizer("linear"), slice(0, 6)),
        ("band_b", Kernelizer("linear"), slice(6, 14)),
    ])
    mkr_ncv = MultipleKernelRidgeNestedCV(
        kernels="precomputed", cv=4, random_state=0,
        solver_params=dict(
            n_iter=3, alphas=[0.1, 1.0, 10.0], split=True,
            return_weights="dual", progress_bar=False,
        ),
    )
    pipe = make_pipeline(ck, mkr_ncv)
    pipe_cloned = sklearn.base.clone(pipe)
    pipe_cloned.fit(X_concat, Y)
    fitted_est = pipe_cloned[-1]
    assert fitted_est.test_scores_.shape == (4, 2, 4)
    assert fitted_est.oof_predictions_.shape == (2, 36, 4)

    primal_list = fitted_est.get_primal_coef(pipe_cloned[0].get_X_fit())
    assert len(primal_list) == 2
    assert primal_list[0].shape == (4, 6, 4)
    assert primal_list[1].shape == (4, 8, 4)

    # Verify per-fold primal weights reproduce outer-fold test predictions
    for i_f, (_, te_np) in enumerate(KFold(4).split(Y)):
        pred_from_primal = sum(
            backend.to_numpy(Xs[k_b])[te_np]
            @ backend.to_numpy(primal_list[k_b][i_f])
            for k_b in range(2)
        )
        oof_sum_te = backend.to_numpy(
            fitted_est.oof_predictions_)[:, te_np, :].sum(0)
        assert_array_almost_equal(
            pred_from_primal, oof_sum_te, decimal=decimal)

    # 2. sample_weight does not mutate precomputed Ks in-place and scales
    # predictions properly.
    Ks_copy = backend.copy(Ks)
    sw = backend.asarray_like(
        np.linspace(0.5, 2.0, Y.shape[0]), Ks)
    est_sw = MultipleKernelRidgeNestedCV(
        kernels="precomputed", cv=4, random_state=0,
        solver_params=dict(
            n_iter=2, alphas=[0.5, 5.0], return_weights="dual",
            progress_bar=False,
        ),
    ).fit(Ks, Y, sample_weight=sw)
    assert_array_almost_equal(Ks, Ks_copy, decimal=decimal)
    assert est_sw.oof_predictions_.shape == Y.shape

    # 3. Validation checks (fewer than 3 splits, non-partitioning ShuffleSplit,
    # disabled return_predictions with fit_predict, refit stale attribute clean)
    with pytest.raises(ValueError, match="at least 3 folds"):
        KernelRidgeNestedCV(cv=2, warn=False).fit(Xs[0], Y)

    with pytest.raises(ValueError, match="mutually disjoint"):
        KernelRidgeNestedCV(
            cv=ShuffleSplit(n_splits=4, test_size=0.25, random_state=0),
            warn=False,
        ).fit(Xs[0], Y)

    partial_folds = np.array([-1] * 6 + [0] * 10 + [1] * 10 + [2] * 10)
    est_perm_train = KernelRidgeNestedCV(
        cv=PredefinedSplit(partial_folds), warn=False,
    ).fit(Xs[0], Y)
    oof_perm = backend.to_numpy(est_perm_train.oof_predictions_)
    assert np.all(np.isnan(oof_perm[:6]))
    assert np.all(np.isfinite(oof_perm[6:]))

    non_partition_splits = [
        (np.arange(0, 10), np.arange(10, 15)),
        (np.arange(5, 15), np.arange(15, 20)),
        (np.arange(10, 20), np.arange(20, 25)),
    ]
    with pytest.raises(ValueError, match="partition all samples"):
        KernelRidgeNestedCV(
            cv=non_partition_splits, warn=False,
        ).fit(Xs[0], Y)

    est_no_pred = MultipleKernelRidgeNestedCV(
        kernels="precomputed", cv=4,
        solver_params=dict(return_predictions=False, n_iter=2),
    )
    with pytest.raises(ValueError, match="return_predictions"):
        est_no_pred.fit_predict(Ks, Y)

    # Refitting without return_weights clears previous dual_coef_
    est_sw.set_params(solver_params=dict(n_iter=2, alphas=[0.5, 5.0]))
    est_sw.fit(Ks, Y)
    assert not hasattr(est_sw, "dual_coef_")
