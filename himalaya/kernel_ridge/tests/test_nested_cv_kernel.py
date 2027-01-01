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
        jitter_alphas=False, random_state=0, diagonalize_method="eigh",
        n_alphas_batch=None):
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

        inner_test_fold = np.full(len(tr_np), -1, dtype=np.int64)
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
            n_alphas_batch=n_alphas_batch,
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
        # the CV solver returns dual weights and intercept on CPU
        w_i = backend.to_gpu(w_i, device=getattr(K, "device", None))
        if fit_intercept:
            b0_i = backend.to_gpu(ref_i[3], device=getattr(K, "device", None))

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


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_nested_cv_cauchy_svd_and_wide_tiles(
        backend):
    """Exercise Cauchy-SVD residual filter compression (rank >= 32, many
    alphas) and wide target tiling (n_targets > 1024) with shuffled folds."""
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    _, Ks, Y, gammas, runs = _make_run_dataset(
        backend, n_runs=4, run_sizes=[30, 30, 30, 30], n_featuress=(20, 25),
        n_targets=1050, n_gammas=2, dtype=dtype, seed=111,
    )
    rng = np.random.RandomState(112)
    perm = rng.permutation(len(runs))
    runs_shuf = runs[perm]
    perm_dev = backend.to_gpu(perm, device=getattr(Ks, "device", None))
    Ks = Ks[:, perm_dev][:, :, perm_dev]
    Y = Y[perm_dev]
    cv = PredefinedSplit(runs_shuf)
    alphas = backend.asarray_like(backend.logspace(-1, 2, 36), Ks)

    out = solve_multiple_kernel_ridge_nested_cv(
        Ks=backend.to_cpu(Ks), Y=backend.to_cpu(Y), n_iter=gammas,
        alphas=alphas, cv=cv, return_predictions=True, split=True,
        Ks_in_cpu=True, Y_in_cpu=True, progress_bar=False,
    )
    ref = _reference_nested_mkr(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=cv, split=True,
    )
    assert_array_almost_equal(out[0], ref["deltas"], decimal=decimal)
    assert_array_almost_equal(out[1], ref["test_scores"], decimal=decimal)
    assert_array_almost_equal(out[2], ref["cv_scores"], decimal=decimal)
    assert_array_almost_equal(out[3], ref["predictions"], decimal=decimal)


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_nested_cv_unpadded_imbalanced_folds(
        backend):
    """Verify exact parity when fold sizes are too imbalanced for zero-padded
    3D batching (use_padded_batch=False)."""
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6

    # n_samples = 134, m_max = 110 -> 4 * 110 = 440 > max(268, 390) = 390.
    _, Ks, Y, gammas, runs = _make_run_dataset(
        backend, n_runs=4, run_sizes=[110, 8, 8, 8], n_featuress=(12, 14),
        n_targets=5, n_gammas=2, demean_within_run=False, dtype=dtype,
        seed=121,
    )
    Y = Y + 2.5
    cv = PredefinedSplit(runs)
    alphas = backend.asarray_like(backend.logspace(-1, 3, 5), Ks)

    for method in ("eigh", "cholesky"):
        for score_fn, cons in (
            (l2_neg_loss, False),
            (r2_score, True),
            (correlation_score, False),
        ):
            out = solve_multiple_kernel_ridge_nested_cv(
                Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=cv,
                fit_intercept=True, score_func=score_fn, conservative=cons,
                diagonalize_method=method, return_predictions=True,
                progress_bar=False,
            )
            ref = _reference_nested_mkr(
                Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=cv,
                fit_intercept=True, score_func=score_fn, conservative=cons,
            )
            assert_array_almost_equal(
                out[2], ref["cv_scores"], decimal=decimal)
            assert_array_almost_equal(
                out[1], ref["test_scores"], decimal=decimal)
            assert_array_almost_equal(
                out[3], ref["predictions"], decimal=decimal)

    # Also test float32 ill-conditioned unpadded_f64 path with fit_intercept.
    rng = np.random.RandomState(122)
    scales = (800.0 * (np.arange(1, 41, dtype=np.float32) ** -1.3))
    X32 = (rng.randn(134, 40).astype(np.float32)) * scales[None, :]
    K32 = backend.asarray((X32 @ X32.T)[None], dtype=backend.float32)
    Y32 = backend.asarray(
        (X32[:, :4] + 2.0 + 0.1 * rng.randn(134, 4)).astype(np.float32),
        dtype=backend.float32,
    )
    a32 = backend.asarray(
        np.array([1e-4, 1.0, 1e2], dtype=np.float32), dtype=backend.float32)
    g32 = backend.ones_like(K32, shape=(1, 1))
    out32 = solve_multiple_kernel_ridge_nested_cv(
        Ks=K32, Y=Y32, n_iter=g32, alphas=a32, cv=cv, fit_intercept=True,
        return_predictions=True, progress_bar=False,
    )
    assert np.all(np.isfinite(backend.to_numpy(out32[1])))
    assert np.all(np.isfinite(backend.to_numpy(out32[3])))


@pytest.mark.parametrize("split_and_dual", [False, True])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_nested_cv_float32_skewed_intercept(
        backend, split_and_dual):
    """Verify float32 small-alpha float64 promotion with fit_intercept=True
    for both in-loop joint OOF capture and post-loop weights/split capture."""
    backend = set_backend(backend)
    rng = np.random.RandomState(131)
    n_runs, m = 4, 20
    n_samples = n_runs * m
    p = 60
    scales = 900.0 * (np.arange(1, p + 1, dtype=np.float64) ** -1.25)
    X64_a = rng.randn(n_samples, p) * scales[None, :]
    X64_b = rng.randn(n_samples, 15) * 2.0
    Y64 = (
        X64_a @ (rng.randn(p, 4) / p)
        + X64_b @ (rng.randn(15, 4) / 15)
        + 3.5
        + 0.05 * rng.randn(n_samples, 4)
    )
    Ks64 = np.stack([X64_a @ X64_a.T, X64_b @ X64_b.T])
    gammas64 = np.array([[0.8, 0.2], [0.3, 0.7]], dtype=np.float64)
    alphas64 = np.array([1e-4, 1e-1, 10.0], dtype=np.float64)

    set_backend("numpy")
    ref64 = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks64, Y=Y64, n_iter=gammas64, alphas=alphas64, cv=n_runs,
        fit_intercept=True, return_predictions=True, split=split_and_dual,
        return_weights="dual" if split_and_dual else None, progress_bar=False,
    )

    backend = set_backend(backend)
    Ks32 = backend.asarray(Ks64.astype(np.float32), dtype=backend.float32)
    Y32 = backend.asarray(Y64.astype(np.float32), dtype=backend.float32)
    g32 = backend.asarray(gammas64.astype(np.float32), dtype=backend.float32)
    a32 = backend.asarray(alphas64.astype(np.float32), dtype=backend.float32)

    out32 = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks32, Y=Y32, n_iter=g32, alphas=a32, cv=n_runs,
        fit_intercept=True, return_predictions=True, split=split_and_dual,
        return_weights="dual" if split_and_dual else None, progress_bar=False,
    )
    np.testing.assert_allclose(
        backend.to_numpy(out32[2]), ref64[2], rtol=5e-2, atol=5e-3)
    np.testing.assert_allclose(
        backend.to_numpy(out32[1]), ref64[1], rtol=5e-2, atol=5e-3)
    np.testing.assert_allclose(
        backend.to_numpy(out32[3]), ref64[3], rtol=5e-2, atol=1e-1)


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_nested_cv_cholesky_asymptotic_skip_fit_and_error_branches(
        backend, monkeypatch):
    """Cover Cholesky shuffled/indefinite fallbacks, asymptotic zero-order
    scoring variants, all-underregularized alphas, HIMALAYA_SKIP_FIT, and
    estimator/solver input validation branches."""
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    decimal = 3 if dtype == "float32" else 6
    np_dtype = np.float32 if dtype == "float32" else np.float64
    b_dtype = backend.float32 if dtype == "float32" else backend.float64

    # 1. Cholesky with fit_intercept=True on shuffled equal & unequal folds,
    # plus indefinite sigmoid fallback to eigh.
    _, Ks_eq, Y_eq, gammas_eq, runs_eq = _make_run_dataset(
        backend, n_runs=4, run_sizes=[9, 9, 9, 9], demean_within_run=False,
        dtype=dtype, seed=141,
    )
    rng = np.random.RandomState(142)
    perm_eq = rng.permutation(len(runs_eq))
    p_eq_d = backend.to_gpu(perm_eq, device=getattr(Ks_eq, "device", None))
    Ks_eq_s = Ks_eq[:, p_eq_d][:, :, p_eq_d]
    Y_eq_s = Y_eq[p_eq_d] + 3.0
    cv_eq_s = PredefinedSplit(runs_eq[perm_eq])
    alphas_c = backend.asarray_like(backend.logspace(-1, 2, 4), Ks_eq)

    out_chol_eq = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks_eq_s, Y=Y_eq_s, n_iter=gammas_eq, alphas=alphas_c, cv=cv_eq_s,
        fit_intercept=True, diagonalize_method="cholesky",
        return_predictions=True, progress_bar=False,
    )
    ref_chol_eq = _reference_nested_mkr(
        Ks=Ks_eq_s, Y=Y_eq_s, n_iter=gammas_eq, alphas=alphas_c, cv=cv_eq_s,
        fit_intercept=True,
    )
    assert_array_almost_equal(
        out_chol_eq[3], ref_chol_eq["predictions"], decimal=decimal)

    _, Ks_ue, Y_ue, gammas_ue, runs_ue = _make_run_dataset(
        backend, n_runs=4, run_sizes=[7, 10, 8, 11], demean_within_run=False,
        dtype=dtype, seed=143,
    )
    perm_ue = rng.permutation(len(runs_ue))
    p_ue_d = backend.to_gpu(perm_ue, device=getattr(Ks_ue, "device", None))
    Ks_ue_s = Ks_ue[:, p_ue_d][:, :, p_ue_d]
    Y_ue_s = Y_ue[p_ue_d] + 1.5
    cv_ue_s = PredefinedSplit(runs_ue[perm_ue])
    out_chol_ue = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks_ue_s, Y=Y_ue_s, n_iter=gammas_ue, alphas=alphas_c, cv=cv_ue_s,
        fit_intercept=True, diagonalize_method="cholesky",
        return_predictions=True, progress_bar=False,
    )
    ref_chol_ue = _reference_nested_mkr(
        Ks=Ks_ue_s, Y=Y_ue_s, n_iter=gammas_ue, alphas=alphas_c, cv=cv_ue_s,
        fit_intercept=True,
    )
    assert_array_almost_equal(
        out_chol_ue[3], ref_chol_ue["predictions"], decimal=decimal)

    # Indefinite kernel with diagonalize_method="cholesky" falls back to eigh;
    # also test all-underregularized alphas (both split=False and split=True).
    X_sig = rng.randn(36, 5).astype(np_dtype)
    K_sig = sklearn.metrics.pairwise.pairwise_kernels(
        X_sig, metric="sigmoid", gamma=1.0, coef0=1.0).astype(np_dtype)
    Ks_sig = backend.asarray(K_sig[None], dtype=b_dtype)
    g_one = backend.ones_like(Ks_sig, shape=(1, 1))
    out_sig_chol = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks_sig, Y=Y_eq[:36], n_iter=g_one,
        alphas=backend.asarray(
            np.array([0.02, 100.0], dtype=np_dtype), dtype=b_dtype),
        cv=4, diagonalize_method="cholesky", conservative=True,
        return_predictions=True, progress_bar=False,
    )
    assert np.all(np.isfinite(backend.to_numpy(out_sig_chol[1])))

    tiny_alphas = backend.asarray(
        np.array([1e-3, 2e-3], dtype=np_dtype), dtype=b_dtype)
    for sp_flag in (False, True):
        out_under = solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_sig, Y=Y_eq[:36], n_iter=g_one, alphas=tiny_alphas, cv=4,
            split=sp_flag, return_predictions=True, progress_bar=False,
        )
        assert np.all(backend.to_numpy(out_under[3]) == 0)

    # 2. In-loop asymptotic huge alpha with split=False, return_weights=None
    # across r2_score/correlation_score, conservative=True, fit_intercept.
    huge_val = 1e12 if dtype == "float32" else 1e20
    alphas_huge = backend.asarray(
        np.array([huge_val], dtype=np_dtype), dtype=b_dtype)
    for fi in (False, True):
        for sf, cons in ((r2_score, True), (correlation_score, False)):
            out_z = solve_multiple_kernel_ridge_nested_cv(
                Ks=Ks_eq, Y=Y_eq + (2.0 if fi else 0.0), n_iter=gammas_eq,
                alphas=alphas_huge, cv=4, fit_intercept=fi, score_func=sf,
                conservative=cons, return_predictions=True,
                progress_bar=False,
            )
            assert np.all(np.isfinite(backend.to_numpy(out_z[3])))

    # Scalar alpha input
    out_scalar = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks_eq, Y=Y_eq, n_iter=gammas_eq, alphas=1.0, cv=4,
        return_predictions=True, progress_bar=False,
    )
    assert out_scalar[3].shape == Y_eq.shape

    # 3. Estimator branches: KernelRidgeNestedCV sample_weight, warn=True,
    # return_predictions=False, refit clearing dual_coef_/intercept_; and
    # MultipleKernelRidgeNestedCV primal weights, 1D y get_primal_coef, etc.
    Xs_small, Ks_small, Y_small, _, _ = _make_run_dataset(
        backend, n_runs=3, run_sizes=[8, 8, 8], n_featuress=(4, 5),
        n_targets=3, dtype=dtype, seed=151,
    )
    sw_small = backend.asarray_like(np.linspace(0.5, 1.5, 24), Ks_small)
    with pytest.warns(UserWarning, match="slower than solving ridge"):
        kr_est = KernelRidgeNestedCV(
            alphas=(0.5, 5.0), kernel="linear", cv=3, fit_intercept=True,
            warn=True, solver_params=dict(return_weights=True),
        ).fit(Xs_small[0], Y_small, sample_weight=sw_small)
    assert hasattr(kr_est, "dual_coef_") and hasattr(kr_est, "intercept_")
    kr_est.set_params(
        fit_intercept=False, warn=False,
        solver_params=dict(return_predictions=False),
    )
    kr_est.fit(Xs_small[0], Y_small)
    assert not hasattr(kr_est, "dual_coef_")
    assert not hasattr(kr_est, "intercept_")
    assert kr_est.oof_predictions_ is None
    with pytest.raises(ValueError, match="return_predictions"):
        kr_est.fit_predict(Xs_small[0], Y_small)

    # MultipleKernelRidgeNestedCV with 1D y, sample_weight, split=True,
    # return_alphas=True, get_primal_coef, and return_weights="primal".
    mkr_1d = MultipleKernelRidgeNestedCV(
        kernels="precomputed", cv=3, fit_intercept=True, random_state=0,
        solver_params=dict(
            n_iter=2, alphas=[0.5, 5.0], split=True, return_weights="dual",
            return_alphas=True, progress_bar=False,
        ),
    ).fit(Ks_small, Y_small[:, 0], sample_weight=sw_small)
    primal_1d = mkr_1d.get_primal_coef(Xs_small)
    assert primal_1d[0].shape == (3, 4)
    mkr_1d.set_params(
        fit_intercept=False,
        solver_params=dict(
            n_iter=2, alphas=[0.5, 5.0], Xs=Xs_small, return_weights="primal",
            progress_bar=False,
        ),
    )
    mkr_1d.fit(Ks_small, Y_small[:, 0])
    assert hasattr(mkr_1d, "coef_") and not hasattr(mkr_1d, "dual_coef_")
    assert not hasattr(mkr_1d, "intercept_")
    with pytest.raises(ValueError, match="Outer-fold dual weights"):
        mkr_1d.predict(Ks_small)
    with pytest.raises(ValueError, match="Outer-fold dual weights"):
        mkr_1d.get_primal_coef(Xs_small)
    mkr_1d.set_params(solver_params=dict(n_iter=2, alphas=[0.5, 5.0]))
    mkr_1d.fit(Ks_small, Y_small[:, 0])
    assert not hasattr(mkr_1d, "coef_")

    mkr_lin = MultipleKernelRidgeNestedCV(
        kernels=("linear", "polynomial"), cv=3, random_state=0,
        solver_params=dict(
            n_iter=2, alphas=[0.5, 5.0], return_weights="dual",
            progress_bar=False,
        ),
    ).fit(Xs_small[0], Y_small)
    with pytest.raises(ValueError, match="precomputed kernels"):
        mkr_lin.get_primal_coef(Xs_small)

    # 4. Input validation errors
    with pytest.raises(ValueError, match="Inconsistent number of samples"):
        KernelRidgeNestedCV(cv=3, warn=False).fit(Xs_small[0], Y_small[:10])
    with pytest.raises(ValueError, match="Inconsistent number of samples"):
        KernelRidgeNestedCV(cv=3, warn=False).fit(
            Xs_small[0], Y_small, sample_weight=sw_small[:5])
    with pytest.raises(ValueError, match="Inconsistent number of samples"):
        MultipleKernelRidgeNestedCV(kernels="precomputed", cv=3).fit(
            Ks_small, Y_small[:10])
    with pytest.raises(ValueError, match="Inconsistent number of samples"):
        MultipleKernelRidgeNestedCV(kernels="precomputed", cv=3).fit(
            Ks_small, Y_small, sample_weight=sw_small[:5])

    with pytest.raises(ValueError, match="columns, expected"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small,
            n_iter=backend.ones_like(Ks_small, shape=(2, 5)), cv=3)
    with pytest.raises(ValueError, match="Unknown parameter n_iter"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small, n_iter="invalid", cv=3)
    with pytest.raises(ValueError, match="Unknown method"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small, n_iter=2, diagonalize_method="bad", cv=3)
    with pytest.raises(ValueError, match="Unknown parameter return_weights"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small, n_iter=2, return_weights="bad", cv=3)
    with pytest.raises(ValueError, match="Xs is needed"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small, n_iter=2, return_weights="primal", cv=3)
    with pytest.raises(NotImplementedError, match="local_alpha=False"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small, n_iter=2, conservative=True,
            local_alpha=False, cv=3)
    with pytest.raises(ValueError, match="Ks must have shape"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small[:, :10, :10], Y=Y_small, n_iter=2, cv=3)

    class _RawSplitter:
        def __init__(self, splits):
            self._splits = splits

        def split(self, X, y=None, groups=None):
            return iter(self._splits)

    bad_2d = _RawSplitter([
        (np.arange(16)[:, None], np.arange(16, 24)),
        (np.arange(8, 24), np.arange(8)),
        (np.concatenate([np.arange(8), np.arange(16, 24)]), np.arange(8, 16)),
    ])
    with pytest.raises(ValueError, match="1D integer arrays"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small, n_iter=2, cv=bad_2d)

    bad_empty = _RawSplitter([
        (np.arange(24), np.array([], dtype=int)),
        (np.arange(16), np.arange(16, 24)),
        (np.arange(8, 24), np.arange(8)),
    ])
    with pytest.raises(ValueError, match="Empty train or test"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small, n_iter=2, cv=bad_empty)

    bad_oob = _RawSplitter([
        (np.arange(16), np.arange(16, 25)),
        (np.arange(16), np.arange(16, 24)),
        (np.arange(8, 24), np.arange(8)),
    ])
    with pytest.raises(ValueError, match="exceed number of samples"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small, n_iter=2, cv=bad_oob)

    bad_overlap = _RawSplitter([
        (np.arange(17), np.arange(16, 23)),
        (np.arange(16), np.arange(16, 24)),
        (np.arange(8, 24), np.arange(8)),
    ])
    with pytest.raises(ValueError, match="overlap"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small, n_iter=2, cv=bad_overlap)

    bad_dup = _RawSplitter([
        (np.zeros(16, dtype=int), np.arange(16, 24)),
        (np.arange(16), np.arange(16, 24)),
        (np.arange(8, 24), np.arange(8)),
    ])
    with pytest.raises(ValueError, match="cover all samples"):
        solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small, n_iter=2, cv=bad_dup)

    # 5. HIMALAYA_SKIP_FIT environment variable support
    monkeypatch.setenv("HIMALAYA_SKIP_FIT", "True")
    with pytest.warns(UserWarning, match="HIMALAYA_SKIP_FIT"):
        skip_out = solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks_small, Y=Y_small, n_iter=2, cv=3, return_predictions=True,
            return_weights="dual", progress_bar=False,
        )
    assert skip_out[3].shape == Y_small.shape


def test_nested_cv_auto_cholesky_heuristic_and_docstrings():
    """Verify _should_try_cholesky_nested CUDA heuristic and docstrings."""
    from himalaya.kernel_ridge._nested_cv import _should_try_cholesky_nested

    a_few = np.array([1.0, 10.0, 100.0])
    a_many = np.logspace(0, 3, 8)
    a_small = np.array([1e-3, 1.0])

    # Explicit method overrides
    assert not _should_try_cholesky_nested(
        "eigh", True, a_few, 100.0, 256, True, "torch_cuda")
    assert not _should_try_cholesky_nested(
        "svd", True, a_few, 100.0, 256, True, "torch_cuda")
    assert not _should_try_cholesky_nested(
        "cholesky", False, a_few, 100.0, 256, True, "torch_cuda")
    assert _should_try_cholesky_nested(
        "cholesky", True, a_many, 1e8, 64, True, "numpy")
    assert not _should_try_cholesky_nested(
        "auto", True, a_small, 1e8, 256, False, "torch_cuda")

    # "auto" selects Cholesky only on CUDA with n >= 128, <= 5 active
    # well-conditioned positive alphas
    assert _should_try_cholesky_nested(
        "auto", True, a_few, 100.0, 256, True, "torch_cuda")
    assert _should_try_cholesky_nested(
        "auto", True, a_few, 100.0, 256, False, "cupy")
    assert _should_try_cholesky_nested(
        "auto", True, np.empty(0), 100.0, 256, True, "torch_cuda")
    assert not _should_try_cholesky_nested(
        "auto", True, a_few, 100.0, 256, True, "numpy")
    assert not _should_try_cholesky_nested(
        "auto", True, a_few, 100.0, 256, True, "torch")
    assert not _should_try_cholesky_nested(
        "auto", True, a_few, 100.0, 256, True, "torch_mps")
    assert not _should_try_cholesky_nested(
        "auto", True, a_few, 100.0, 64, True, "torch_cuda")
    assert not _should_try_cholesky_nested(
        "auto", True, a_many, 100.0, 256, True, "torch_cuda")
    assert not _should_try_cholesky_nested(
        "auto", True, a_small, 100.0, 256, True, "torch_cuda")

    # Docstring consistency for conservative rule (standard deviation, not SE)
    assert "standard deviation" in solve_kernel_ridge_nested_cv.__doc__
    assert "standard-error" not in solve_kernel_ridge_nested_cv.__doc__
    assert "standard deviation" in (
        solve_multiple_kernel_ridge_nested_cv.__doc__
    )


@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize("split_and_dual", [False, True])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_solve_multiple_kernel_ridge_nested_cv_cholesky_float32_stabilization(
        backend, fit_intercept, split_and_dual):
    """Verify float32 Cholesky promotes ill-conditioned small alphas to float64
    across padded/shuffled and unpadded fold layouts, in-loop OOF capture, and
    post-loop weights/split evaluation."""
    backend = set_backend(backend)
    rng = np.random.RandomState(171)
    run_sizes = [22, 26, 24, 24]
    n_samples = sum(run_sizes)
    runs = np.concatenate([
        np.full(sz, r, dtype=int) for r, sz in enumerate(run_sizes)
    ])
    perm = rng.permutation(n_samples)
    runs_shuf = runs[perm]
    cv_shuf = PredefinedSplit(runs_shuf)

    p = 140
    scales = 500.0 * (np.arange(1, p + 1, dtype=np.float64) ** -1.2)
    X64_a = (rng.randn(n_samples, p) * scales[None, :])[perm]
    X64_b = (rng.randn(n_samples, p) * 1.0)[perm]
    Y_sig = (
        X64_a @ (rng.randn(p, 5) / np.sqrt(p))
        + X64_b @ (rng.randn(p, 5) / np.sqrt(p))
        + 0.08 * rng.randn(n_samples, 5)
    )
    # Weak-signal target selects moderate/large alpha (1e5, native float32) and
    # pure-noise target selects asymptotic alpha (1e13).
    Y_weak = (
        0.015 * (X64_b @ (rng.randn(p, 1) / np.sqrt(p)))
        + 1.5 * rng.randn(n_samples, 1)
    )
    Y_noise = 2.0 * rng.randn(n_samples, 1)
    Y64 = np.hstack([Y_sig, Y_weak, Y_noise]) + (2.5 if fit_intercept else 0.0)
    if not fit_intercept:
        for r in range(len(run_sizes)):
            mk = runs_shuf == r
            Y64[mk] -= Y64[mk].mean(0, keepdims=True)
    Ks64 = np.stack([X64_a @ X64_a.T, X64_b @ X64_b.T])
    gammas64 = np.array([[0.8, 0.2], [0.4, 0.6]], dtype=np.float64)
    # Include float64-stabilized small alphas (1e-3, 1e-1), a native
    # well-conditioned large alpha (1e5), and an asymptotic huge alpha (1e13).
    alphas64 = np.array([1e-3, 1e-1, 1e5, 1e13], dtype=np.float64)

    set_backend("numpy")
    ref64 = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks64, Y=Y64, n_iter=gammas64, alphas=alphas64, cv=cv_shuf,
        fit_intercept=fit_intercept, return_predictions=True,
        split=split_and_dual,
        return_weights="dual" if split_and_dual else None,
        diagonalize_method="eigh", progress_bar=False,
    )

    backend = set_backend(backend)
    Ks32 = backend.asarray(Ks64.astype(np.float32), dtype=backend.float32)
    Y32 = backend.asarray(Y64.astype(np.float32), dtype=backend.float32)
    g32 = backend.asarray(gammas64.astype(np.float32), dtype=backend.float32)
    a32 = backend.asarray(alphas64.astype(np.float32), dtype=backend.float32)

    out_chol32 = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks32, Y=Y32, n_iter=g32, alphas=a32, cv=cv_shuf,
        fit_intercept=fit_intercept, return_predictions=True,
        split=split_and_dual,
        return_weights="dual" if split_and_dual else None,
        diagonalize_method="cholesky", progress_bar=False,
    )
    np.testing.assert_allclose(
        backend.to_numpy(out_chol32[2]), ref64[2], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(
        backend.to_numpy(out_chol32[1]), ref64[1], rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(
        backend.to_numpy(out_chol32[3]), ref64[3], rtol=5e-3, atol=1e-2)
    if split_and_dual:
        np.testing.assert_allclose(
            backend.to_numpy(out_chol32[4]), ref64[4], rtol=5e-3, atol=1e-2)

    # Exercise contiguous equal-fold (is_identity_equal) and unpadded_f64
    # Cholesky paths when one fold is much larger (5 * 78 = 390 > 96 + 256).
    if not split_and_dual:
        for cv_extra in (
            4,
            PredefinedSplit(np.concatenate([
                np.zeros(78, dtype=int),
                np.ones(5, dtype=int),
                np.full(5, 2, dtype=int),
                np.full(4, 3, dtype=int),
                np.full(4, 4, dtype=int),
            ])),
        ):
            set_backend("numpy")
            ref_ex = solve_multiple_kernel_ridge_nested_cv(
                Ks=Ks64, Y=Y64[:, :4], n_iter=gammas64[:1],
                alphas=alphas64[:2], cv=cv_extra, fit_intercept=fit_intercept,
                return_predictions=True, diagonalize_method="eigh",
                progress_bar=False,
            )
            backend = set_backend(backend)
            out_ex = solve_multiple_kernel_ridge_nested_cv(
                Ks=Ks32, Y=Y32[:, :4], n_iter=g32[:1], alphas=a32[:2],
                cv=cv_extra, fit_intercept=fit_intercept,
                return_predictions=True, diagonalize_method="cholesky",
                progress_bar=False,
            )
            np.testing.assert_allclose(
                backend.to_numpy(out_ex[3]), ref_ex[3], rtol=5e-3, atol=1e-2)


@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize("has_zero", [False, True])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_nested_cv_estimators_sample_weight_fixes(
        backend, fit_intercept, has_zero):
    """Verify sample_weight intercept unscaling, zero-weight OOF predictions,
    unscaled outer test_scores_, positional fit/fit_predict args, and
    return_weights='primal' scaling."""
    backend = set_backend(backend)
    rng = np.random.RandomState(202)
    n_samples, n_targets = 48, 3
    X1 = rng.randn(n_samples, 30)
    X2 = rng.randn(n_samples, 25)
    K1 = X1 @ X1.T
    K2 = X2 @ X2.T
    Ks_np = np.stack([K1, K2])
    K_np = K1 + K2
    offset = 10.0 if fit_intercept else 0.0
    Y_np = (
        X1 @ (rng.randn(30, n_targets) / np.sqrt(30))
        + X2 @ (rng.randn(25, n_targets) / np.sqrt(25))
        + offset
        + 0.2 * rng.randn(n_samples, n_targets)
    )
    w_np = rng.uniform(0.4, 2.5, size=n_samples)
    if has_zero:
        w_np[0] = 0.0
        w_np[15] = 0.0
        w_np[35] = 0.0

    dtype = np.float32 if backend.name == "torch_mps" else np.float64
    b_dtype = backend.float32 if backend.name == "torch_mps" else backend.float64
    rtol = 2e-3 if dtype == np.float32 else 1e-9
    atol = 2e-2 if dtype == np.float32 else 1e-9

    K_b = backend.asarray(K_np.astype(dtype), dtype=b_dtype)
    Ks_b = backend.asarray(Ks_np.astype(dtype), dtype=b_dtype)
    Y_b = backend.asarray(Y_np.astype(dtype), dtype=b_dtype)
    w_b = backend.asarray(w_np.astype(dtype), dtype=b_dtype)
    alphas = np.array([0.5, 5.0, 50.0], dtype=dtype)
    folds = [test_idx for _, test_idx in KFold(n_splits=4).split(Y_np)]

    # 1. KernelRidgeNestedCV positional sample_weight vs keyword, intercept,
    # zero-weight OOF predictions, and unscaled outer test_scores_.
    kr_kw = KernelRidgeNestedCV(
        alphas=alphas, kernel="precomputed", cv=4, fit_intercept=fit_intercept,
        solver_params=dict(return_weights=True, return_predictions=True),
    ).fit(K_b, Y_b, sample_weight=w_b)
    kr_pos = KernelRidgeNestedCV(
        alphas=alphas, kernel="precomputed", cv=4, fit_intercept=fit_intercept,
        solver_params=dict(return_weights=True, return_predictions=True),
    ).fit(K_b, Y_b, w_b)
    oof_pos = KernelRidgeNestedCV(
        alphas=alphas, kernel="precomputed", cv=4, fit_intercept=fit_intercept,
        solver_params=dict(return_weights=True, return_predictions=True),
    ).fit_predict(K_b, Y_b, w_b)

    oof_kr = backend.to_numpy(kr_kw.oof_predictions_)
    ts_kr = backend.to_numpy(kr_kw.test_scores_)
    dw_kr = backend.to_numpy(kr_kw.dual_coef_)
    np.testing.assert_allclose(
        backend.to_numpy(kr_pos.oof_predictions_), oof_kr, rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        backend.to_numpy(oof_pos), oof_kr, rtol=rtol, atol=atol)

    # Without user return_predictions / return_weights, test_scores_ still
    # matches unscaled predictions and dual_coef_ is not leaked on zero weights.
    kr_nopred = KernelRidgeNestedCV(
        alphas=alphas, kernel="precomputed", cv=4, fit_intercept=fit_intercept,
        solver_params=dict(return_predictions=False, return_weights=False),
    ).fit(K_b, Y_b, sample_weight=w_b)
    assert kr_nopred.oof_predictions_ is None
    assert not hasattr(kr_nopred, "dual_coef_")
    np.testing.assert_allclose(
        backend.to_numpy(kr_nopred.test_scores_), ts_kr, rtol=rtol, atol=atol)

    for i_f, test_idx in enumerate(folds):
        pred_i = K_np[test_idx] @ dw_kr[i_f]
        if fit_intercept:
            pred_i = pred_i + backend.to_numpy(kr_kw.intercept_[i_f])[None, :]
        np.testing.assert_allclose(oof_kr[test_idx], pred_i, rtol=rtol, atol=atol)
        sc_exp = backend.to_numpy(
            r2_score(backend.asarray(Y_np[test_idx].astype(dtype)),
                     backend.asarray(oof_kr[test_idx].astype(dtype)))
        )
        np.testing.assert_allclose(ts_kr[i_f], sc_exp, rtol=rtol, atol=atol)

    # 2. MultipleKernelRidgeNestedCV: non-unit-sum n_iter best_alphas_,
    # split=False/True with sample_weight + fit_intercept, and primal weights.
    gammas = np.array([[2.0, 3.0], [1.0, 0.5]], dtype=dtype)
    for sp_flag in (False, True):
        mkr = MultipleKernelRidgeNestedCV(
            kernels="precomputed", cv=4, fit_intercept=fit_intercept,
            solver_params=dict(
                n_iter=gammas, alphas=alphas, split=sp_flag,
                return_weights="dual", return_predictions=True,
                return_alphas=False, progress_bar=False,
            ),
        ).fit(Ks_b, Y_b, w_b)
        ba_np = backend.to_numpy(mkr.best_alphas_)
        assert np.all(np.isin(np.round(ba_np, 4), np.round(alphas, 4)))

        oof_mkr = backend.to_numpy(mkr.oof_predictions_)
        ts_mkr = backend.to_numpy(mkr.test_scores_)
        dw_mkr = backend.to_numpy(mkr.dual_coef_)
        deltas_mkr = backend.to_numpy(mkr.deltas_)
        for i_f, test_idx in enumerate(folds):
            exp_d = np.exp(deltas_mkr[i_f])
            split_exp = (Ks_np[:, test_idx, :] @ dw_mkr[i_f]) * exp_d[:, None, :]
            if sp_flag:
                np.testing.assert_allclose(
                    oof_mkr[:, test_idx, :], split_exp, rtol=rtol, atol=atol)
                y_eval = Y_np[test_idx]
                if fit_intercept:
                    y_eval = y_eval - backend.to_numpy(
                        mkr.intercept_[i_f])[None, :]
                sc_exp = backend.to_numpy(
                    r2_score_split(
                        backend.asarray(y_eval.astype(dtype)),
                        backend.asarray(oof_mkr[:, test_idx, :].astype(dtype)),
                    )
                )
            else:
                joint_exp = split_exp.sum(0)
                if fit_intercept:
                    joint_exp = (
                        joint_exp
                        + backend.to_numpy(mkr.intercept_[i_f])[None, :]
                    )
                np.testing.assert_allclose(
                    oof_mkr[test_idx], joint_exp, rtol=rtol, atol=atol)
                sc_exp = backend.to_numpy(
                    r2_score(
                        backend.asarray(Y_np[test_idx].astype(dtype)),
                        backend.asarray(oof_mkr[test_idx].astype(dtype)),
                    )
                )
            np.testing.assert_allclose(ts_mkr[i_f], sc_exp, rtol=rtol, atol=atol)

    if not fit_intercept:
        Xs_b = [
            backend.asarray(X1.astype(dtype), dtype=b_dtype),
            backend.asarray(X2.astype(dtype), dtype=b_dtype),
        ]
        mkr_primal = MultipleKernelRidgeNestedCV(
            kernels="precomputed", cv=4, fit_intercept=False,
            solver_params=dict(
                n_iter=gammas, alphas=alphas, return_weights="primal",
                Xs=Xs_b, return_predictions=True, progress_bar=False,
            ),
        ).fit(Ks_b, Y_b, sample_weight=w_b)
        mkr_dual = MultipleKernelRidgeNestedCV(
            kernels="precomputed", cv=4, fit_intercept=False,
            solver_params=dict(
                n_iter=gammas, alphas=alphas, return_weights="dual",
                return_predictions=True, progress_bar=False,
            ),
        ).fit(Ks_b, Y_b, sample_weight=w_b)
        X_cat = np.hstack([X1, X2])
        coef_np = backend.to_numpy(mkr_primal.coef_)
        oof_p = backend.to_numpy(mkr_primal.oof_predictions_)
        primal_ref = mkr_dual.get_primal_coef(Xs_b)
        for i_f, test_idx in enumerate(folds):
            np.testing.assert_allclose(
                X_cat[test_idx] @ coef_np[i_f],
                oof_p[test_idx], rtol=rtol, atol=atol)
            ref_i = np.vstack([backend.to_numpy(p[i_f]) for p in primal_ref])
            np.testing.assert_allclose(
                coef_np[i_f], ref_i, rtol=rtol, atol=atol)


@pytest.mark.parametrize("fit_intercept", [False, True])
@pytest.mark.parametrize("diagonalize_method", ["eigh", "cholesky"])
@pytest.mark.parametrize("return_weights", [False, True])
def test_nested_cv_rank_deficient_small_alpha_direct_fallback(
        fit_intercept, diagonalize_method, return_weights):
    """Verify float64 direct fold fallback keeps ultra-ill-conditioned small
    alphas (down to 1e-14) exact on rank-deficient kernels."""
    set_backend("numpy")
    rng = np.random.RandomState(0)
    n_samples, n_features = 200, 30
    X = rng.randn(n_samples, n_features)
    X[40:, 0] = 0.0  # feature 0 non-zero only in fold 0
    Y = X @ rng.randn(n_features, 4) + 0.05 * rng.randn(n_samples, 4)
    if fit_intercept:
        Y += 5.0
    K = X @ X.T
    alphas = np.array([1e-14, 1e-12, 1e-10, 1e-2, 1.0], dtype=np.float64)
    cv = KFold(n_splits=5, shuffle=False)

    def _primal_ridge_pred(X_train, y_train, X_test, alpha_val):
        if fit_intercept:
            x_mean = X_train.mean(0)
            y_mean = y_train.mean(0)
            X_tr_c = X_train - x_mean
            y_tr_c = y_train - y_mean
            beta = np.linalg.solve(
                X_tr_c.T @ X_tr_c + alpha_val * np.eye(X_train.shape[1]),
                X_tr_c.T @ y_tr_c,
            )
            return (X_test - x_mean) @ beta + y_mean
        beta = np.linalg.solve(
            X_train.T @ X_train + alpha_val * np.eye(X_train.shape[1]),
            X_train.T @ y_train,
        )
        return X_test @ beta

    out = solve_kernel_ridge_nested_cv(
        K=K, Y=Y, alphas=alphas, cv=cv, fit_intercept=fit_intercept,
        return_predictions=True, return_weights=return_weights,
        diagonalize_method=diagonalize_method, progress_bar=False,
    )
    preds = out[3]
    pred_ref = np.zeros_like(Y)
    folds = [test_idx for _, test_idx in cv.split(Y)]
    trains = [train_idx for train_idx, _ in cv.split(Y)]
    for i_f, (train_idx, test_idx) in enumerate(zip(trains, folds)):
        for t in range(Y.shape[1]):
            alpha_t = float(out[0][i_f, t])
            pred_ref[test_idx, t] = _primal_ridge_pred(
                X[train_idx], Y[train_idx, t], X[test_idx], alpha_t)
    np.testing.assert_allclose(preds, pred_ref, rtol=1e-10, atol=1e-10)

    # Also verify single tiny alpha=1e-14 directly (both eigh and cholesky).
    out_14 = solve_kernel_ridge_nested_cv(
        K=K, Y=Y, alphas=np.array([1e-14]), cv=cv,
        fit_intercept=fit_intercept, return_predictions=True,
        return_weights=return_weights, diagonalize_method=diagonalize_method,
        progress_bar=False,
    )
    pred_14_ref = np.zeros_like(Y)
    for i_f, (train_idx, test_idx) in enumerate(zip(trains, folds)):
        pred_14_ref[test_idx] = _primal_ridge_pred(
            X[train_idx], Y[train_idx], X[test_idx], 1e-14)
        if return_weights:
            pred_w = K[np.ix_(test_idx, train_idx)] @ out_14[4][i_f, train_idx]
            if fit_intercept:
                pred_w = pred_w + out_14[5][i_f][None, :]
            np.testing.assert_allclose(
                pred_w, pred_14_ref[test_idx], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(out_14[3], pred_14_ref, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("diagonalize_method", ["eigh", "cholesky"])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_nested_cv_cpd_kernel_with_fit_intercept(backend, diagonalize_method):
    """Verify conditionally positive definite kernel (-D^2 / 2) is validated
    after centering when fit_intercept=True and matches explicit outer loop."""
    from scipy.spatial.distance import cdist

    backend = set_backend(backend)
    rng = np.random.RandomState(303)
    n_samples = 60
    X1 = rng.randn(n_samples, 5) + 2.0
    X2 = rng.randn(n_samples, 4) - 1.5
    K1 = -0.5 * cdist(X1, X1, "sqeuclidean")
    K2 = -0.5 * cdist(X2, X2, "sqeuclidean")
    assert np.linalg.eigvalsh(K1)[0] < -10.0  # strongly negative uncentered
    Ks64 = np.stack([K1, K2])
    Y64 = (
        np.sin(X1[:, :2]) @ rng.randn(2, 3)
        + X2[:, :2] @ rng.randn(2, 3)
        + 10.0
        + 0.1 * rng.randn(n_samples, 3)
    )
    gammas64 = np.array([[0.6, 0.4], [0.2, 0.8]], dtype=np.float64)
    alphas64 = np.logspace(-1, 3, 12)
    cv = KFold(n_splits=4, shuffle=False)

    set_backend("numpy")
    ref = _reference_nested_mkr(
        Ks64, Y64, gammas64, alphas64, cv, fit_intercept=True, split=True)

    backend = set_backend(backend)
    dtype = np.float32 if backend.name == "torch_mps" else np.float64
    b_dtype = backend.float32 if backend.name == "torch_mps" else backend.float64
    rtol = 1e-3 if dtype == np.float32 else 1e-7
    atol = 1e-2 if dtype == np.float32 else 1e-7

    out = solve_multiple_kernel_ridge_nested_cv(
        Ks=backend.asarray(Ks64.astype(dtype), dtype=b_dtype),
        Y=backend.asarray(Y64.astype(dtype), dtype=b_dtype),
        n_iter=backend.asarray(gammas64.astype(dtype), dtype=b_dtype),
        alphas=backend.asarray(alphas64.astype(dtype), dtype=b_dtype),
        cv=cv, fit_intercept=True, return_predictions=True, split=True,
        return_weights="dual", return_alphas=True,
        diagonalize_method=diagonalize_method, progress_bar=False,
    )
    np.testing.assert_allclose(
        backend.to_numpy(out[0]), ref["deltas"], rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        backend.to_numpy(out[1]), ref["test_scores"], rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        backend.to_numpy(out[2]), ref["cv_scores"], rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        backend.to_numpy(out[3]), ref["predictions"], rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        backend.to_numpy(out[4]), ref["dual_weights"], rtol=rtol, atol=atol)
    np.testing.assert_allclose(
        backend.to_numpy(out[6]), ref["intercept"], rtol=rtol, atol=atol)


def test_nested_cv_custom_score_func_centering_and_split_docstrings():
    """Verify fit_intercept=True centers targets for mean-sensitive score_func
    across padded, unpadded, asymptotic, and direct paths, verify multi-tile
    conservative=True streaming parity, and check docstrings document omitted
    intercept when split=True and fit_intercept=True."""
    set_backend("numpy")
    rng = np.random.RandomState(404)
    n_samples = 60
    X = rng.randn(n_samples, 80) * np.logspace(-5, 0, 80)
    Y = X @ rng.randn(80, 4) + 10.0 + 0.05 * rng.randn(n_samples, 4)
    Y_noise = 10.0 + 0.5 * rng.randn(n_samples, 4)
    Ks = (X @ X.T)[None]
    gammas = np.ones((1, 1), dtype=np.float64)
    alphas = np.array([1e-12, 0.5, 5.0, 1e14], dtype=np.float64)
    alphas_noise = np.array([0.5, 5.0, 50.0, 1e14], dtype=np.float64)

    for cv in (
        KFold(n_splits=4, shuffle=False),
        PredefinedSplit(np.concatenate([
            np.zeros(45, dtype=int),
            np.ones(5, dtype=int),
            np.full(5, 2, dtype=int),
            np.full(5, 3, dtype=int),
        ])),
    ):
        ref = _reference_nested_mkr(
            Ks, Y, gammas, alphas, cv, fit_intercept=True,
            score_func=r2_score_split, n_alphas_batch=1)
        out = solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=cv,
            fit_intercept=True, score_func=r2_score_split, return_alphas=True,
            progress_bar=False,
        )
        np.testing.assert_allclose(out[2], ref["cv_scores"], atol=1e-6)
        np.testing.assert_allclose(out[3], ref["best_alphas"], rtol=1e-12)

        ref_noise = _reference_nested_mkr(
            Ks, Y_noise, gammas, alphas_noise, cv, fit_intercept=True,
            score_func=r2_score_split, n_alphas_batch=1)
        out_noise = solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks, Y=Y_noise, n_iter=gammas, alphas=alphas_noise, cv=cv,
            fit_intercept=True, score_func=r2_score_split, return_alphas=True,
            progress_bar=False,
        )
        np.testing.assert_allclose(
            out_noise[2], ref_noise["cv_scores"], atol=1e-6)

    # Multi-tile conservative=True streaming parity (including direct r2_score
    # fallback and asymptotic alpha paths).
    cv_k4 = KFold(n_splits=4, shuffle=False)
    cons_full = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=cv_k4,
        fit_intercept=True, score_func=r2_score, conservative=True,
        n_targets_batch=None, n_alphas_batch=None, return_alphas=True,
        progress_bar=False,
    )
    cons_tile = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=cv_k4,
        fit_intercept=True, score_func=r2_score, conservative=True,
        n_targets_batch=2, n_alphas_batch=2, return_alphas=True,
        progress_bar=False,
    )
    np.testing.assert_allclose(cons_tile[2], cons_full[2], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(cons_tile[3], cons_full[3], rtol=1e-12)

    assert "intercept" in solve_multiple_kernel_ridge_nested_cv.__doc__
    assert "split=True" in solve_multiple_kernel_ridge_nested_cv.__doc__
    assert "intercept" in MultipleKernelRidgeNestedCV.__doc__
    assert "intercept" in MultipleKernelRidgeNestedCV.fit_predict.__doc__


def test_nested_cv_memory_streaming_and_loo_cap():
    """Verify n_alphas_batch=1 reduces peak memory and LOO tile sizing caps
    pair scratch buffers at 1024 targets."""
    import tracemalloc

    set_backend("numpy")
    rng = np.random.RandomState(505)

    # 1. Alpha-batch streaming memory comparison.
    n_s, n_t = 300, 100
    X = rng.randn(n_s, 120)
    K = X @ X.T
    Y = rng.randn(n_s, n_t)
    alphas = np.logspace(-1, 3, 20)

    tracemalloc.start()
    out_full = solve_kernel_ridge_nested_cv(
        K=K, Y=Y, alphas=alphas, cv=10, n_alphas_batch=None,
        return_predictions=True, progress_bar=False)
    _, peak_full = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    out_one = solve_kernel_ridge_nested_cv(
        K=K, Y=Y, alphas=alphas, cv=10, n_alphas_batch=1,
        return_predictions=True, progress_bar=False)
    _, peak_one = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    np.testing.assert_allclose(out_one[3], out_full[3], rtol=1e-10, atol=1e-10)
    assert peak_one * 2.5 < peak_full, (
        f"Expected n_alphas_batch=1 peak ({peak_one / 1e6:.1f} MB) to be "
        f"much smaller than unbatched ({peak_full / 1e6:.1f} MB)."
    )

    # 2. LOO pair buffer cap across 1023 vs 1024 targets.
    from sklearn.model_selection import LeaveOneOut

    n_loo = 120
    K_loo = rng.randn(n_loo, 40)
    K_loo = K_loo @ K_loo.T
    Y_loo = rng.randn(n_loo, 1024)
    alphas_loo = np.array([1.0, 10.0])

    tracemalloc.start()
    solve_kernel_ridge_nested_cv(
        K=K_loo, Y=Y_loo[:, :1023], alphas=alphas_loo, cv=LeaveOneOut(),
        outer_score_func=l2_neg_loss, progress_bar=False)
    _, peak_1023 = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    solve_kernel_ridge_nested_cv(
        K=K_loo, Y=Y_loo, alphas=alphas_loo, cv=LeaveOneOut(),
        outer_score_func=l2_neg_loss, progress_bar=False)
    _, peak_1024 = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak_1024 < 1.2 * peak_1023, (
        f"LOO memory jumped at 1024 targets: "
        f"{peak_1023 / 1e6:.1f} MB -> {peak_1024 / 1e6:.1f} MB"
    )
    assert peak_1024 < 250 * 1024 ** 2, (
        f"Unexpected LOO peak memory: {peak_1024 / 1e6:.1f} MB"
    )


def test_is_work_on_cpu_cupy_mock():
    """Verify _is_work_on_cpu does not access device.type on CuPy arrays."""
    from himalaya.kernel_ridge._nested_cv import _is_work_on_cpu

    class _FakeCuPyDevice:
        id = 0

    class _FakeCuPyArray:
        device = _FakeCuPyDevice()
        __cuda_array_interface__ = {"version": 3}

    assert _is_work_on_cpu(np.zeros(2), "numpy") is True
    assert _is_work_on_cpu(_FakeCuPyArray(), "cupy") is False
    assert _is_work_on_cpu(object(), "cupy") is True


def test_benchmark_backends_cli_cv2_and_preset_equals(tmp_path):
    """Verify benchmark_backends handles --cv 2 and --flag=value overrides."""
    import subprocess
    import sys
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[3]
        / "benchmarks"
        / "benchmark_backends.py"
    )

    # --cv 2 skips nested models when default models are used.
    res_cv2 = subprocess.run(
        [
            sys.executable, str(script), "--fast", "--cv", "2",
            "--backends", "numpy", "--output_dir", str(tmp_path / "cv2"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_cv2.returncode == 0, res_cv2.stderr + res_cv2.stdout
    assert "skipping nested CV models" in res_cv2.stdout

    # Explicit nested model with --cv=2 still raises ValueError.
    res_bad = subprocess.run(
        [
            sys.executable, str(script), "--fast", "--cv=2",
            "--models=KernelRidgeNestedCV", "--backends", "numpy",
            "--output_dir", str(tmp_path / "bad"),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_bad.returncode != 0
    assert "requires --cv >= 3" in res_bad.stderr + res_bad.stdout

    # --flag=value overrides --preset values.
    import json
    out_dir = tmp_path / "eq"
    res_eq = subprocess.run(
        [
            sys.executable, str(script), "--preset", "nested", "--fast",
            "--cv=4", "--n_iter=2", "--models=KernelRidgeNestedCV",
            "--backends", "numpy", "--output_dir", str(out_dir),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_eq.returncode == 0, res_eq.stderr + res_eq.stdout
    json_files = list(out_dir.glob("benchmark_*.json"))
    assert json_files
    payload = json.loads(json_files[0].read_text())
    assert payload["parameters"]["cv"] == 4
    assert payload["parameters"]["n_iter"] == 2


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_cauchy_svd_mixed_target_scales(backend, dtype):
    """Cauchy-SVD operator compression must not drop spectral modes needed by
    unit-scale targets when batched alongside large-scale targets."""
    backend = set_backend(backend)
    if backend.name == "torch_mps" and dtype == "float64":
        pytest.skip("torch_mps does not support float64.")
    np_dtype = np.float32 if dtype == "float32" else np.float64
    b_dtype = backend.float32 if dtype == "float32" else backend.float64

    rng = np.random.RandomState(601)
    n_runs, m = 4, 12
    n_samples = n_runs * m
    X1 = np.zeros((n_samples, 6), dtype=np.float64)
    X1[:, 0] = rng.randn(n_samples) * 10.0
    X1[:, 1:] = rng.randn(n_samples, 5)
    X2 = rng.randn(n_samples, 5)
    for r in range(n_runs):
        sl = slice(r * m, (r + 1) * m)
        X1[sl] -= X1[sl].mean(0)
        X2[sl] -= X2[sl].mean(0)

    y_huge = 1e7 * (X1[:, 0] + 0.05 * rng.randn(n_samples))
    y_unit = (
        X1[:, 1:] @ rng.randn(5)
        + X2 @ rng.randn(5)
        + 0.05 * rng.randn(n_samples)
    )
    for r in range(n_runs):
        sl = slice(r * m, (r + 1) * m)
        y_huge[sl] -= y_huge[sl].mean()
        y_unit[sl] -= y_unit[sl].mean()

    Ks_np = np.stack([X1 @ X1.T, X2 @ X2.T]).astype(np_dtype)
    Y_joint_np = np.column_stack([y_huge, y_unit]).astype(np_dtype)
    Y_solo_np = y_unit[:, None].astype(np_dtype)
    gammas_np = np.array([[0.7, 0.3], [0.2, 0.8]], dtype=np_dtype)
    alphas_np = np.logspace(-1, 3, 16).astype(np_dtype)

    Ks = backend.asarray(Ks_np, dtype=b_dtype)
    Y_joint = backend.asarray(Y_joint_np, dtype=b_dtype)
    Y_solo = backend.asarray(Y_solo_np, dtype=b_dtype)
    gammas = backend.asarray(gammas_np, dtype=b_dtype)
    alphas = backend.asarray(alphas_np, dtype=b_dtype)

    out_joint = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks, Y=Y_joint, n_iter=gammas, alphas=alphas, cv=n_runs,
        return_predictions=True, return_alphas=True, progress_bar=False,
    )
    out_solo = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks, Y=Y_solo, n_iter=gammas, alphas=alphas, cv=n_runs,
        return_predictions=True, return_alphas=True, progress_bar=False,
    )

    rtol = 1e-4 if dtype == "float32" else 1e-11
    atol = 1e-4 if dtype == "float32" else 1e-11
    np.testing.assert_allclose(
        backend.to_numpy(out_joint[2])[:, :, 1],
        backend.to_numpy(out_solo[2])[:, :, 0],
        rtol=rtol, atol=atol,
    )
    np.testing.assert_allclose(
        backend.to_numpy(out_joint[4])[:, 1],
        backend.to_numpy(out_solo[4])[:, 0],
        rtol=rtol, atol=atol,
    )
    np.testing.assert_allclose(
        backend.to_numpy(out_joint[3])[:, 1],
        backend.to_numpy(out_solo[3])[:, 0],
        rtol=rtol, atol=atol,
    )


@pytest.mark.parametrize("fit_intercept", [False, True])
def test_skewed_spectrum_small_signal_eigenvalues(fit_intercept):
    """Direct float64 fold solve must preserve genuine small signal modes on
    rank-deficient skewed-spectrum kernels."""
    from sklearn.linear_model import Ridge

    set_backend("numpy")
    rng = np.random.RandomState(602)
    n_samples, cv = 200, 5
    X_big = rng.randn(n_samples, 1) * 1e3
    X_sig = rng.randn(n_samples, 10) * 1e-4
    X = np.hstack([X_big, X_sig])
    Y = (X_sig @ rng.randn(10, 2)) / 1e-4 + 0.1 * rng.randn(n_samples, 2)
    if fit_intercept:
        Y = Y + 4.0
    else:
        X = X - X.mean(0, keepdims=True)
        Y = Y - Y.mean(0, keepdims=True)

    K = X @ X.T
    alphas = np.array([1e-6, 1e-3, 1.0], dtype=np.float64)

    out_nw = solve_kernel_ridge_nested_cv(
        K=K, Y=Y, alphas=alphas, cv=cv, fit_intercept=fit_intercept,
        return_predictions=True, return_weights=False, progress_bar=False,
    )
    out_w = solve_kernel_ridge_nested_cv(
        K=K, Y=Y, alphas=alphas, cv=cv, fit_intercept=fit_intercept,
        return_predictions=True, return_weights=True, progress_bar=False,
    )
    assert np.all(out_nw[0] == 1e-6)
    assert float(out_nw[1].mean()) > 0.80
    np.testing.assert_allclose(out_nw[1], out_w[1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_nw[3], out_w[3], rtol=1e-12, atol=1e-12)

    primal_scores = []
    for train_idx, test_idx in KFold(n_splits=cv).split(X):
        primal = Ridge(
            alpha=1e-6, fit_intercept=fit_intercept, solver="svd",
        ).fit(X[train_idx], Y[train_idx])
        primal_scores.append(r2_score(Y[test_idx], primal.predict(X[test_idx])))
    primal_scores = np.stack(primal_scores)
    # K = X @ X.T has condition ~2e14 in float64, so dual K retains ~3-4 digits
    # vs primal SVD (without the null_tol fix, outer R^2 collapsed to ~-0.01).
    np.testing.assert_allclose(out_nw[1], primal_scores, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("conservative", [False, True])
def test_predefined_split_always_train_intercept_r2_split(conservative):
    """PredefinedSplit with -1 (always-train) samples must compute training
    means over all n_samples - n_i - n_j training rows."""
    set_backend("numpy")
    rng = np.random.RandomState(603)
    n_samples = 60
    X1 = rng.randn(n_samples, 5)
    X2 = rng.randn(n_samples, 4)
    Y = X1 @ rng.randn(5, 3) + X2 @ rng.randn(4, 3) + 0.1 * rng.randn(60, 3)
    # Shift always-train samples so excluding them from n_samples_tot corrupts
    # mean_tr when fit_intercept=True.
    Y[:24] += 15.0
    Y[24:] -= 5.0
    Ks = np.stack([X1 @ X1.T, X2 @ X2.T])
    gammas = np.array([[0.6, 0.4], [0.25, 0.75]])
    alphas = np.array([1e-1, 1.0, 10.0, 1e18])
    cv = PredefinedSplit([-1] * 24 + [0] * 12 + [1] * 12 + [2] * 12)

    out = solve_multiple_kernel_ridge_nested_cv(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=cv, fit_intercept=True,
        score_func=r2_score_split, conservative=conservative,
        return_alphas=True, progress_bar=False,
    )
    ref = _reference_nested_mkr(
        Ks=Ks, Y=Y, n_iter=gammas, alphas=alphas, cv=cv, fit_intercept=True,
        score_func=r2_score_split, conservative=conservative,
        n_alphas_batch=1,
    )
    np.testing.assert_allclose(out[2], ref["cv_scores"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(out[3], ref["best_alphas"], rtol=1e-12)


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_invalid_and_edge_alphas_tie_break(backend):
    """Non-positive or non-finite alphas (inf, nan, <= 0) must not corrupt
    tie-break selection or produce NaNs."""
    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    np_dtype = np.float32 if dtype == "float32" else np.float64
    b_dtype = backend.float32 if dtype == "float32" else backend.float64

    _, Ks, Y, gammas, _ = _make_run_dataset(
        backend, n_runs=4, run_sizes=[8, 8, 8, 8], n_targets=3, dtype=dtype,
        seed=604,
    )
    Y_with_const = backend.copy(Y)
    Y_with_const[:, 0] = 0.0

    valid_only = backend.asarray(
        np.array([0.1, 0.5], dtype=np_dtype), dtype=b_dtype)
    for bad_val in (np.inf, -1.0, np.nan, 0.0):
        mixed = backend.asarray(
            np.array([bad_val, 0.1, 0.5], dtype=np_dtype), dtype=b_dtype)
        for cons in (False, True):
            # Test zero-std constant target (with split=False so outer r2_score
            # zero-guards sst == 0) as well as split=True on non-zero targets.
            out_const = solve_multiple_kernel_ridge_nested_cv(
                Ks=Ks, Y=Y_with_const, n_iter=gammas, alphas=mixed, cv=4,
                conservative=cons, split=False, return_predictions=True,
                return_alphas=True, progress_bar=False,
            )
            ref_const = solve_multiple_kernel_ridge_nested_cv(
                Ks=Ks, Y=Y_with_const, n_iter=gammas, alphas=valid_only, cv=4,
                conservative=cons, split=False, return_predictions=True,
                return_alphas=True, progress_bar=False,
            )
            ba_c = backend.to_numpy(out_const[4])
            assert np.all(np.isin(ba_c, np.array([0.1, 0.5], dtype=np_dtype)))
            np.testing.assert_allclose(
                ba_c, backend.to_numpy(ref_const[4]), rtol=1e-6)
            for idx_arr in (0, 1, 2, 3):
                assert not np.any(np.isnan(backend.to_numpy(out_const[idx_arr])))

            out_mix = solve_multiple_kernel_ridge_nested_cv(
                Ks=Ks, Y=Y, n_iter=gammas, alphas=mixed, cv=4,
                conservative=cons, split=True, return_predictions=True,
                return_weights="dual", return_alphas=True, progress_bar=False,
            )
            out_ref = solve_multiple_kernel_ridge_nested_cv(
                Ks=Ks, Y=Y, n_iter=gammas, alphas=valid_only, cv=4,
                conservative=cons, split=True, return_predictions=True,
                return_weights="dual", return_alphas=True, progress_bar=False,
            )
            ba_np = backend.to_numpy(out_mix[5])
            assert np.all(np.isin(ba_np, np.array([0.1, 0.5], dtype=np_dtype)))
            np.testing.assert_allclose(
                ba_np, backend.to_numpy(out_ref[5]), rtol=1e-6)
            for idx_arr in (0, 1, 2, 3, 4):
                arr_np = backend.to_numpy(out_mix[idx_arr])
                assert not np.any(np.isnan(arr_np))

        out_global = solve_multiple_kernel_ridge_nested_cv(
            Ks=Ks, Y=Y, n_iter=gammas, alphas=mixed, cv=4, local_alpha=False,
            return_predictions=True, return_alphas=True, progress_bar=False,
        )
        ba_glob = backend.to_numpy(out_global[4])
        assert np.all(np.isin(ba_glob, np.array([0.1, 0.5], dtype=np_dtype)))
        assert not np.any(np.isnan(backend.to_numpy(out_global[2])))

    # All-invalid single-element alpha grids must return finite zero weights
    # and predictions without 0/0 or inf - inf NaNs.
    for solo_bad in (0.0, -1.0, np.inf):
        bad_arr = backend.asarray(
            np.array([solo_bad], dtype=np_dtype), dtype=b_dtype)
        for cons in (False, True):
            out_mkr = solve_multiple_kernel_ridge_nested_cv(
                Ks=Ks, Y=Y, n_iter=gammas, alphas=bad_arr, cv=4,
                conservative=cons, split=True, return_predictions=True,
                return_weights="dual", return_alphas=True, progress_bar=False,
            )
            for idx_arr in (0, 1, 2, 3, 4):
                assert not np.any(np.isnan(backend.to_numpy(out_mkr[idx_arr])))
            assert np.all(backend.to_numpy(out_mkr[3]) == 0)
            assert np.all(backend.to_numpy(out_mkr[4]) == 0)

            out_kr = solve_kernel_ridge_nested_cv(
                K=Ks[0], Y=Y, alphas=bad_arr, cv=4, conservative=cons,
                return_predictions=True, return_weights=True,
                progress_bar=False,
            )
            for idx_arr in (1, 2, 3, 4):
                assert not np.any(np.isnan(backend.to_numpy(out_kr[idx_arr])))
            assert np.all(backend.to_numpy(out_kr[3]) == 0)
            assert np.all(backend.to_numpy(out_kr[4]) == 0)


def test_multi_tile_conservative_operator_caching(monkeypatch):
    """Multi-tile conservative=True must reuse direct eigensystems, Cauchy-SVD
    factors, and M specs across target tiles rather than recomputing per tile."""
    import himalaya.kernel_ridge._nested_cv as ncv_mod

    set_backend("numpy")
    rng = np.random.RandomState(605)
    n_runs, m, n_targets = 4, 12, 20
    n_samples = n_runs * m
    X = rng.randn(n_samples, 10)
    for r in range(n_runs):
        sl = slice(r * m, (r + 1) * m)
        X[sl] -= X[sl].mean(0)
    K = X @ X.T
    Y = X @ rng.randn(10, n_targets) + 0.1 * rng.randn(n_samples, n_targets)
    for r in range(n_runs):
        sl = slice(r * m, (r + 1) * m)
        Y[sl] -= Y[sl].mean(0)

    # 1. eigh path with 1 direct alpha (1e-12) and 10 native alphas (Cauchy-SVD).
    alphas_eigh = np.concatenate([[1e-12], np.logspace(-1, 2, 10)])
    direct_calls = []
    orig_direct = ncv_mod._compute_direct_pair_eigensystem

    def _spy_direct(*args, **kwargs):
        direct_calls.append(1)
        return orig_direct(*args, **kwargs)

    cauchy_calls = []
    orig_cauchy = ncv_mod._try_compress_residual_filters

    def _spy_cauchy(*args, **kwargs):
        cauchy_calls.append(1)
        return orig_cauchy(*args, **kwargs)

    monkeypatch.setattr(
        ncv_mod, "_compute_direct_pair_eigensystem", _spy_direct)
    monkeypatch.setattr(
        ncv_mod, "_try_compress_residual_filters", _spy_cauchy)

    out_tiled = solve_kernel_ridge_nested_cv(
        K=K, Y=Y, alphas=alphas_eigh, cv=n_runs, conservative=True,
        diagonalize_method="eigh", n_targets_batch=4, return_predictions=True,
        progress_bar=False,
    )
    # 4 folds -> 6 pairs once (not 5 tiles * 6 = 30), and 1 Cauchy-SVD factor.
    assert len(direct_calls) == 6
    assert len(cauchy_calls) == 1

    out_full = solve_kernel_ridge_nested_cv(
        K=K, Y=Y, alphas=alphas_eigh, cv=n_runs, conservative=True,
        diagonalize_method="eigh", n_targets_batch=None,
        return_predictions=True, progress_bar=False,
    )
    np.testing.assert_allclose(out_tiled[0], out_full[0], rtol=1e-12)
    np.testing.assert_allclose(out_tiled[3], out_full[3], rtol=1e-10, atol=1e-10)

    # 2. float32 Cholesky path with both native and float64-stabilized alphas.
    K_full = (K + 0.5 * np.eye(n_samples)).astype(np.float32)
    Y_32 = Y.astype(np.float32)
    alphas_chol = np.array([1e-3, 1.0, 10.0], dtype=np.float32)
    chol_calls = []
    orig_chol = ncv_mod._build_cholesky_M_dict

    def _spy_chol(*args, **kwargs):
        chol_calls.append(len(args[1]))
        return orig_chol(*args, **kwargs)

    monkeypatch.setattr(ncv_mod, "_build_cholesky_M_dict", _spy_chol)
    out_c_tiled = solve_kernel_ridge_nested_cv(
        K=K_full, Y=Y_32, alphas=alphas_chol, cv=n_runs, conservative=True,
        diagonalize_method="cholesky", n_targets_batch=4,
        return_predictions=True, progress_bar=False,
    )
    # 1 call for native alphas + 1 call for stab64 alphas + at most 1 in OOF
    # capture, instead of 5 tiles * 2 = 10 calls during scoring.
    assert len(chol_calls) <= 3
    out_c_full = solve_kernel_ridge_nested_cv(
        K=K_full, Y=Y_32, alphas=alphas_chol, cv=n_runs, conservative=True,
        diagonalize_method="cholesky", n_targets_batch=None,
        return_predictions=True, progress_bar=False,
    )
    np.testing.assert_allclose(out_c_tiled[0], out_c_full[0], rtol=1e-6)
    np.testing.assert_allclose(
        out_c_tiled[3], out_c_full[3], rtol=1e-5, atol=1e-5)


def test_sample_weight_single_cv_split_generators_and_shuffled():
    """Estimators with sample_weight must invoke cv.split only once, supporting
    one-shot generators and unseeded shuffled splitters."""
    set_backend("numpy")
    rng = np.random.RandomState(606)
    n_samples = 36
    X1 = rng.randn(n_samples, 5)
    X2 = rng.randn(n_samples, 4)
    K1 = X1 @ X1.T
    Ks = np.stack([K1, X2 @ X2.T])
    Y = X1 @ rng.randn(5, 2) + X2 @ rng.randn(4, 2) + 1.5
    sw = np.linspace(0.5, 1.5, n_samples)
    sw[0] = 0.0

    base_splits = list(KFold(n_splits=4, shuffle=False).split(X1, Y))

    # 1. One-shot generator cv
    kr_gen = KernelRidgeNestedCV(
        alphas=(0.5, 5.0), kernel="precomputed", fit_intercept=True,
        cv=(pair for pair in base_splits),
    ).fit(K1, Y, sample_weight=sw)
    kr_list = KernelRidgeNestedCV(
        alphas=(0.5, 5.0), kernel="precomputed", fit_intercept=True,
        cv=base_splits,
    ).fit(K1, Y, sample_weight=sw)
    np.testing.assert_allclose(
        kr_gen.oof_predictions_, kr_list.oof_predictions_, rtol=1e-12)
    np.testing.assert_allclose(
        kr_gen.test_scores_, kr_list.test_scores_, rtol=1e-12)

    mkr_gen = MultipleKernelRidgeNestedCV(
        kernels="precomputed", fit_intercept=True, random_state=0,
        cv=(pair for pair in base_splits),
        solver_params=dict(n_iter=3, alphas=[0.5, 5.0], progress_bar=False),
    ).fit(Ks, Y, sample_weight=sw)
    mkr_list = MultipleKernelRidgeNestedCV(
        kernels="precomputed", fit_intercept=True, random_state=0,
        cv=base_splits,
        solver_params=dict(n_iter=3, alphas=[0.5, 5.0], progress_bar=False),
    ).fit(Ks, Y, sample_weight=sw)
    np.testing.assert_allclose(
        mkr_gen.oof_predictions_, mkr_list.oof_predictions_, rtol=1e-12)
    np.testing.assert_allclose(
        mkr_gen.test_scores_, mkr_list.test_scores_, rtol=1e-12)

    # 2. Unseeded shuffled KFold & stateful splitter call-count check
    class _CountingShuffledSplitter:
        def __init__(self, seed):
            self._rng = np.random.RandomState(seed)
            self.split_calls = 0
            self.last_folds = None

        def split(self, X, y=None, groups=None):
            self.split_calls += 1
            perm = self._rng.permutation(len(X))
            folds = np.array_split(perm, 4)
            self.last_folds = folds
            all_idx = np.arange(len(X))
            for fold_idx in folds:
                train_idx = np.setdiff1d(all_idx, fold_idx)
                yield train_idx, fold_idx

    sp_kr = _CountingShuffledSplitter(701)
    kr_shuf = KernelRidgeNestedCV(
        alphas=(0.5, 5.0), kernel="precomputed", fit_intercept=True, cv=sp_kr,
        solver_params=dict(return_weights=True),
    ).fit(K1, Y, sample_weight=sw)
    assert sp_kr.split_calls == 1
    for i_f, test_idx in enumerate(sp_kr.last_folds):
        expected_i = (
            K1[test_idx] @ kr_shuf.dual_coef_[i_f]
            + kr_shuf.intercept_[i_f][None, :]
        )
        np.testing.assert_allclose(
            kr_shuf.oof_predictions_[test_idx], expected_i,
            rtol=1e-10, atol=1e-10)

    sp_mkr = _CountingShuffledSplitter(702)
    mkr_shuf = MultipleKernelRidgeNestedCV(
        kernels="precomputed", fit_intercept=True, random_state=0, cv=sp_mkr,
        solver_params=dict(
            n_iter=3, alphas=[0.5, 5.0], return_weights="dual",
            progress_bar=False,
        ),
    ).fit(Ks, Y, sample_weight=sw)
    assert sp_mkr.split_calls == 1
    for i_f, test_idx in enumerate(sp_mkr.last_folds):
        expected_i = predict_weighted_kernel_ridge(
            Ks=Ks[:, test_idx, :],
            dual_weights=mkr_shuf.dual_coef_[i_f],
            deltas=mkr_shuf.deltas_[i_f],
            intercept=mkr_shuf.intercept_[i_f],
        )
        np.testing.assert_allclose(
            mkr_shuf.oof_predictions_[test_idx], expected_i,
            rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("backend", ALL_BACKENDS)
def test_get_primal_coef_sparse_and_numpy_across_backends(backend):
    """get_primal_coef must accept scipy.sparse matrices and NumPy arrays on
    all backends (including torch and cupy)."""
    from scipy.sparse import csr_matrix

    backend = set_backend(backend)
    dtype = "float32" if backend.name == "torch_mps" else "float64"
    np_dtype = np.float32 if dtype == "float32" else np.float64
    b_dtype = backend.float32 if dtype == "float32" else backend.float64
    rtol = 1e-4 if dtype == "float32" else 1e-10

    rng = np.random.RandomState(607)
    X1_np = rng.randn(24, 5).astype(np_dtype)
    X2_np = rng.randn(24, 4).astype(np_dtype)
    X1_np[np.abs(X1_np) < 0.5] = 0.0
    X2_np[np.abs(X2_np) < 0.5] = 0.0
    X1_sp = csr_matrix(X1_np)
    X2_sp = csr_matrix(X2_np)
    Y_np = (X1_np @ rng.randn(5, 2) + X2_np @ rng.randn(4, 2)).astype(np_dtype)

    X1_b = backend.asarray(X1_np, dtype=b_dtype)
    Y_b = backend.asarray(Y_np, dtype=b_dtype)
    K1_b = backend.asarray((X1_np @ X1_np.T).astype(np_dtype), dtype=b_dtype)
    Ks_b = backend.asarray(
        np.stack([X1_np @ X1_np.T, X2_np @ X2_np.T]).astype(np_dtype),
        dtype=b_dtype,
    )

    for y_in in (Y_b, Y_b[:, 0]):
        kr_dense = KernelRidgeNestedCV(
            alphas=(0.5, 5.0), kernel="linear", cv=3, warn=False,
            solver_params=dict(return_weights=True),
        ).fit(X1_b, y_in)
        kr_sparse = KernelRidgeNestedCV(
            alphas=(0.5, 5.0), kernel="linear", cv=3, warn=False,
            solver_params=dict(return_weights=True),
        ).fit(X1_sp, y_in)
        kr_pre = KernelRidgeNestedCV(
            alphas=(0.5, 5.0), kernel="precomputed", cv=3, warn=False,
            solver_params=dict(return_weights=True),
        ).fit(K1_b, y_in)

        w_dense = backend.to_numpy(kr_dense.get_primal_coef())
        w_sparse = backend.to_numpy(kr_sparse.get_primal_coef())
        w_pre_np = backend.to_numpy(kr_pre.get_primal_coef(X1_np))
        w_pre_sp = backend.to_numpy(kr_pre.get_primal_coef(X1_sp))
        np.testing.assert_allclose(w_sparse, w_dense, rtol=rtol, atol=rtol)
        np.testing.assert_allclose(w_pre_np, w_dense, rtol=rtol, atol=rtol)
        np.testing.assert_allclose(w_pre_sp, w_dense, rtol=rtol, atol=rtol)

        mkr_dual = MultipleKernelRidgeNestedCV(
            kernels="precomputed", cv=3, random_state=0,
            solver_params=dict(
                n_iter=2, alphas=[0.5, 5.0], return_weights="dual",
                progress_bar=False,
            ),
        ).fit(Ks_b, y_in)
        mkr_primal = MultipleKernelRidgeNestedCV(
            kernels="precomputed", cv=3, random_state=0,
            solver_params=dict(
                n_iter=2, alphas=[0.5, 5.0], return_weights="primal",
                Xs=[
                    backend.asarray(X1_np, dtype=b_dtype),
                    backend.asarray(X2_np, dtype=b_dtype),
                ],
                progress_bar=False,
            ),
        ).fit(Ks_b, y_in)
        p_from_np = mkr_dual.get_primal_coef([X1_np, X2_np])
        p_from_sp = mkr_dual.get_primal_coef([X1_sp, X2_sp])
        coef_ref = backend.to_numpy(mkr_primal.coef_)
        cat_np = np.concatenate(
            [backend.to_numpy(p) for p in p_from_np], axis=1)
        cat_sp = np.concatenate(
            [backend.to_numpy(p) for p in p_from_sp], axis=1)
        np.testing.assert_allclose(cat_np, coef_ref, rtol=rtol, atol=rtol)
        np.testing.assert_allclose(cat_sp, coef_ref, rtol=rtol, atol=rtol)


def test_benchmark_standard_nested_forwards_diagonalize_method():
    """_run_kernelridgenestedcv_standard must forward diagonalize_method
    directly instead of overriding 'auto' or 'cholesky' to 'eigh'."""
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    bench_dir = str(Path(__file__).resolve().parents[3] / "benchmarks")
    code = textwrap.dedent(f"""
        import sys
        import numpy as np
        sys.path.insert(0, {bench_dir!r})
        import benchmark_backends as bb
        import himalaya.kernel_ridge as kr_pkg

        seen = []
        orig = kr_pkg.solve_kernel_ridge_cv_eigenvalues

        def spy(*args, **kwargs):
            seen.append(kwargs.get("diagonalize_method"))
            return orig(*args, **kwargs)

        kr_pkg.solve_kernel_ridge_cv_eigenvalues = spy
        rng = np.random.RandomState(608)
        X = rng.randn(24, 6).astype(np.float32)
        Y = rng.randn(24, 3).astype(np.float32)
        runs = np.repeat(np.arange(3), 8)
        for r in range(3):
            X[runs == r] -= X[runs == r].mean(0)
            Y[runs == r] -= Y[runs == r].mean(0)
        data = {{"K_single": X @ X.T, "Y": Y, "runs": runs}}
        alphas = np.array([0.1, 1.0, 10.0], dtype=np.float32)
        for method in ("auto", "cholesky", "svd", "eigh"):
            seen.clear()
            bb._run_kernelridgenestedcv_standard(
                data, alphas, "numpy", diagonalize_method=method)
            assert seen == [method] * 3, (method, seen)
    """)
    res = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
