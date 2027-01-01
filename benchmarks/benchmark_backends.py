#!/usr/bin/env python
"""Benchmark himalaya backends and git refs: speed and numerical equivalence of
RidgeCV, KernelRidgeCV, GroupRidgeCV, MultipleKernelRidgeCV,
KernelRidgeNestedCV, and MultipleKernelRidgeNestedCV across numpy, torch (CPU),
torch_cuda, torch_mps, and cupy.

Usage
-----
    # Benchmark current checkout across all available backends:
    python benchmarks/benchmark_backends.py [OPTIONS]

    # Benchmark closed-form vs. standard outer-loop nested CV on any machine:
    python benchmarks/benchmark_backends.py --preset nested
    python benchmarks/benchmark_backends.py --preset brief_small
    python benchmarks/benchmark_backends.py --preset brief_large
    python benchmarks/benchmark_backends.py --preset nested_whole_brain

    # Compare current checkout head-to-head against another git ref (e.g. main):
    python benchmarks/benchmark_backends.py --compare_ref main --n_repetitions 3

    # Compare two saved JSON benchmark files (across refs or machines):
    python benchmarks/benchmark_backends.py --compare_json machine_a.json machine_b.json

Options
-------
    --preset NAME          Preconfigured nested-CV workload: nested, brief_small,
                           brief_large, or nested_whole_brain
    --n_samples INT        Number of samples (default: 3000)
    --n_features INT       Number of features (default: 1000)
    --n_targets INT        Number of targets (default: 30000)
    --n_groups INT         Number of feature groups for GroupRidgeCV (default: 5)
    --n_kernels INT        Number of linear feature bands for nested MKR (default: 3)
    --n_alphas INT         Number of alpha values (default: 20)
    --alpha_min FLOAT      Lower bound for logspace alphas, 10^alpha_min (default: -3)
    --alpha_max FLOAT      Upper bound for logspace alphas, 10^alpha_max (default: 20)
    --cv INT               Number of CV folds / runs (default: 3)
    --n_iter INT           Random-search iterations for MKR / GroupRidge (default: 5)
    --split                Evaluate split R^2 across kernels in nested MKR benchmarks
    --n_repetitions INT    Repetitions per benchmark (default: 10)
    --seed INT             Random seed (default: 42)
    --backends STR,...     Comma-separated backends (default: auto-detect available)
    --models STR,...       Comma-separated models to run (default: standard + nested CV)
    --output_dir DIR       Directory for result files
                           (default: benchmarks/benchmark_results)
    --float64              Use float64 input instead of the default float32
    --fast                 Use small dimensions for a quick smoke test
    --warmup INT           Untimed warmup iterations for GPU backends (default: 1)
    --n_targets_batch INT  Target batch size for CV (default: 5000; 0 for None)
    --diagonalize_method   Diagonalization method for kernel solvers:
                           auto, eigh, svd, or cholesky (default: auto)
    --compare_ref REF      Compare current checkout against git ref REF via a
                           temporary git worktree (e.g. --compare_ref main)
    --compare_json P [P2]  Compare current run against saved JSON P, or pass two
                           JSON paths (P P2) to print a comparison report directly

The script generates (datetime-stamped so successive runs don't overwrite):
    <output_dir>/benchmark_<YYYYMMDD_HHMMSS>.json   Full results with metadata
    <output_dir>/benchmark_<YYYYMMDD_HHMMSS>.csv    Flat table for spreadsheets
    <output_dir>/benchmark_<YYYYMMDD_HHMMSS>.md     GitHub-flavored Markdown report
    <output_dir>/benchmark_<YYYYMMDD_HHMMSS>.png    Bar chart (if matplotlib installed)
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone

import numpy as np


def _activate_repo_root(repo_root):
    """Ensure ``import himalaya`` loads from ``repo_root`` even with PEP 660
    editable installs active in the environment."""
    if not repo_root:
        return
    repo_root = os.path.realpath(repo_root)
    sys.meta_path = [
        finder for finder in sys.meta_path
        if "editable" not in type(finder).__name__.lower()
    ]
    for mod_name in list(sys.modules):
        if mod_name == "himalaya" or mod_name.startswith("himalaya."):
            del sys.modules[mod_name]
    if repo_root in sys.path:
        sys.path.remove(repo_root)
    sys.path.insert(0, repo_root)
    import himalaya
    loaded = os.path.realpath(himalaya.__file__)
    if not loaded.startswith(repo_root + os.sep):
        raise RuntimeError(
            f"Expected himalaya from {repo_root}, but loaded {loaded}"
        )


def _detect_cpu_name():
    """Return a human-readable CPU / Apple Silicon name when available."""
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL, text=True,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _get_git_info(repo_dir):
    """Return short commit SHA and branch/ref label for ``repo_dir``."""
    info = {}
    if not repo_dir:
        return info
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir, stderr=subprocess.DEVNULL, text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo_dir, stderr=subprocess.DEVNULL, text=True,
        ).strip()
        info["git_sha"] = sha
        info["git_branch"] = branch
    except Exception:
        pass
    return info


def _get_system_info(repo_dir=None):
    """Collect system, hardware, git, and package metadata."""
    info = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "processor": _detect_cpu_name(),
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
    }
    info.update(_get_git_info(repo_dir))
    try:
        import himalaya
        info["himalaya_version"] = himalaya.__version__
        info["himalaya_path"] = os.path.realpath(himalaya.__file__)
    except Exception:
        info["himalaya_version"] = "unknown"
    try:
        info["numpy_version"] = np.__version__
    except Exception:
        info["numpy_version"] = "unknown"
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
        info["mps_available"] = (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
    except ImportError:
        info["torch_version"] = "not installed"
        info["cuda_available"] = False
        info["mps_available"] = False
    try:
        import cupy
        info["cupy_version"] = cupy.__version__
        info["cupy_available"] = cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        info["cupy_available"] = False
    return info


def _detect_backends():
    """Return list of backends that are available on this machine."""
    available = ["numpy"]
    try:
        import torch
        available.append("torch")
        try:
            if torch.cuda.is_available():
                available.append("torch_cuda")
        except Exception:
            pass
        try:
            if (hasattr(torch.backends, "mps")
                    and torch.backends.mps.is_available()):
                available.append("torch_mps")
        except Exception:
            pass
    except ImportError:
        pass
    try:
        import cupy
        if cupy.cuda.runtime.getDeviceCount() > 0:
            available.append("cupy")
    except Exception:
        pass
    return available


def _to_numpy(arr):
    """Convert any backend array to a numpy float64 array for comparison."""
    try:
        return np.asarray(arr.detach().cpu(), dtype=np.float64)
    except Exception:
        pass
    try:
        import cupy
        if isinstance(arr, cupy.ndarray):
            return np.asarray(cupy.asnumpy(arr), dtype=np.float64)
    except Exception:
        pass
    try:
        return np.asarray(arr, dtype=np.float64)
    except Exception:
        return np.array(arr, dtype=np.float64)


def _sync_backend(backend_name):
    """Synchronize GPU/MPS stream to get accurate wall-clock timings."""
    if backend_name == "torch_cuda":
        import torch
        torch.cuda.synchronize()
    elif backend_name == "torch_mps":
        import torch
        if hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
    elif backend_name == "cupy":
        import cupy
        cupy.cuda.Stream.null.synchronize()


def _compare_arrays(ref, test, label):
    """Compare two arrays and return a dict of numerical-difference metrics."""
    ref = _to_numpy(ref).ravel()
    test = _to_numpy(test).ravel()
    if ref.shape != test.shape:
        return {
            "label": label,
            "error": f"shape mismatch: {ref.shape} vs {test.shape}",
        }
    abs_diff = np.abs(ref - test)
    rel_diff = abs_diff / (np.abs(ref) + 1e-30)
    if ref.size > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            corr = float(np.corrcoef(ref, test)[0, 1])
        if np.isnan(corr):
            corr = None
    else:
        corr = None
    return {
        "label": label,
        "max_abs_diff": float(np.max(abs_diff)),
        "mean_abs_diff": float(np.mean(abs_diff)),
        "max_rel_diff": float(np.max(rel_diff)),
        "mean_rel_diff": float(np.mean(rel_diff)),
        "correlation": corr,
    }


# ---------------------------------------------------------------------------
# Benchmark helpers – each returns (fitted_model, predictions, time_fit,
# time_predict, extra_outputs) where extra_outputs is a dict of arrays that
# should be compared across backends.
# ---------------------------------------------------------------------------

def _run_ridgecv(X_train, Y_train, X_test, alphas, cv, backend_name,
                 n_targets_batch=None, **kwargs):
    from himalaya.backend import get_backend, set_backend
    from himalaya.ridge import RidgeCV

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        set_backend(backend_name)

    backend = get_backend()
    X_tr = backend.asarray(X_train)
    Y_tr = backend.asarray(Y_train)
    X_te = backend.asarray(X_test)

    solver_params = {"warn": False}
    if n_targets_batch is not None:
        solver_params["n_targets_batch"] = n_targets_batch
    model = RidgeCV(alphas=alphas, cv=cv, solver_params=solver_params)

    _sync_backend(backend_name)
    t0 = time.perf_counter()
    model.fit(X_tr, Y_tr)
    _sync_backend(backend_name)
    t_fit = time.perf_counter() - t0

    _sync_backend(backend_name)
    t0 = time.perf_counter()
    preds = model.predict(X_te)
    _sync_backend(backend_name)
    t_pred = time.perf_counter() - t0

    extra = {
        "coef": model.coef_,
        "best_alphas": model.best_alphas_,
        "cv_scores": model.cv_scores_,
    }
    return model, preds, t_fit, t_pred, extra


def _run_kernelridgecv(X_train, Y_train, X_test, alphas, cv, backend_name,
                       n_targets_batch=None, diagonalize_method="auto",
                       **kwargs):
    from himalaya.backend import get_backend, set_backend
    from himalaya.kernel_ridge import KernelRidgeCV

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        set_backend(backend_name)

    backend = get_backend()
    X_tr = backend.asarray(X_train)
    Y_tr = backend.asarray(Y_train)
    X_te = backend.asarray(X_test)

    solver_params = {}
    if diagonalize_method != "auto":
        solver_params["diagonalize_method"] = diagonalize_method
    if n_targets_batch is not None:
        solver_params["n_targets_batch"] = n_targets_batch
    model = KernelRidgeCV(
        alphas=alphas, kernel="linear", cv=cv, warn=False,
        solver_params=solver_params or None,
    )

    _sync_backend(backend_name)
    t0 = time.perf_counter()
    model.fit(X_tr, Y_tr)
    _sync_backend(backend_name)
    t_fit = time.perf_counter() - t0

    _sync_backend(backend_name)
    t0 = time.perf_counter()
    preds = model.predict(X_te)
    _sync_backend(backend_name)
    t_pred = time.perf_counter() - t0

    extra = {
        "dual_coef": model.dual_coef_,
        "best_alphas": model.best_alphas_,
        "cv_scores": model.cv_scores_,
    }
    return model, preds, t_fit, t_pred, extra


def _run_groupridgecv(X_train, Y_train, X_test, alphas, cv, backend_name,
                      n_iter=5, random_state=42, n_groups=5,
                      n_targets_batch=None, **kwargs):
    from himalaya.backend import get_backend, set_backend
    from himalaya.ridge import GroupRidgeCV

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        set_backend(backend_name)

    backend = get_backend()
    X_tr = backend.asarray(X_train)
    Y_tr = backend.asarray(Y_train)
    X_te = backend.asarray(X_test)

    n_features = X_train.shape[1]
    n_groups_eff = max(1, min(n_groups, n_features))
    groups = (np.arange(n_features) * n_groups_eff // n_features).tolist()

    solver_params = dict(
        n_iter=n_iter, alphas=alphas, progress_bar=False, warn=False,
    )
    if n_targets_batch is not None:
        solver_params["n_targets_batch"] = n_targets_batch
    model = GroupRidgeCV(
        groups=groups,
        solver="random_search",
        solver_params=solver_params,
        cv=cv,
        random_state=random_state,
    )

    _sync_backend(backend_name)
    t0 = time.perf_counter()
    model.fit(X_tr, Y_tr)
    _sync_backend(backend_name)
    t_fit = time.perf_counter() - t0

    _sync_backend(backend_name)
    t0 = time.perf_counter()
    preds = model.predict(X_te)
    _sync_backend(backend_name)
    t_pred = time.perf_counter() - t0

    extra = {
        "coef": model.coef_,
        "deltas": model.deltas_,
        "best_alphas": model.best_alphas_,
        "cv_scores": model.cv_scores_,
    }
    return model, preds, t_fit, t_pred, extra


def _run_multiplekernelridgecv(X_train, Y_train, X_test, alphas, cv,
                               backend_name, n_iter=5, random_state=42,
                               n_targets_batch=None,
                               diagonalize_method="auto", **kwargs):
    from himalaya.backend import get_backend, set_backend
    from himalaya.kernel_ridge import MultipleKernelRidgeCV

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        set_backend(backend_name)

    backend = get_backend()
    X_tr = backend.asarray(X_train)
    Y_tr = backend.asarray(Y_train)
    X_te = backend.asarray(X_test)

    solver_params = dict(
        n_iter=n_iter,
        alphas=alphas,
        progress_bar=False,
    )
    if diagonalize_method != "auto":
        solver_params["diagonalize_method"] = diagonalize_method
    if n_targets_batch is not None:
        solver_params["n_targets_batch"] = n_targets_batch
    model = MultipleKernelRidgeCV(
        kernels=["linear", "polynomial"],
        solver="random_search",
        solver_params=solver_params,
        cv=cv,
        random_state=random_state,
    )

    _sync_backend(backend_name)
    t0 = time.perf_counter()
    model.fit(X_tr, Y_tr)
    _sync_backend(backend_name)
    t_fit = time.perf_counter() - t0

    _sync_backend(backend_name)
    t0 = time.perf_counter()
    preds = model.predict(X_te)
    _sync_backend(backend_name)
    t_pred = time.perf_counter() - t0

    extra = {
        "dual_coef": model.dual_coef_,
        "deltas": model.deltas_,
        "best_alphas": model.best_alphas_,
        "cv_scores": model.cv_scores_,
    }
    return model, preds, t_fit, t_pred, extra


def _build_nested_encoding_data(X, Y, cv, n_kernels):
    """Build within-run demeaned linear band kernels and targets for nested
    leave-one-run-out cross-validation benchmarks."""
    if cv < 3:
        raise ValueError(
            f"Nested cross-validation requires --cv >= 3 (got {cv})."
        )
    n_samples, n_features = X.shape
    fold_indices = np.array_split(np.arange(n_samples), cv)
    runs = np.empty(n_samples, dtype=np.int64)
    X_dm = X.copy()
    Y_dm = Y.copy()
    for r, idx in enumerate(fold_indices):
        runs[idx] = r
        X_dm[idx] -= X_dm[idx].mean(0, keepdims=True)
        Y_dm[idx] -= Y_dm[idx].mean(0, keepdims=True)

    n_k = max(1, min(int(n_kernels), n_features))
    col_splits = np.array_split(np.arange(n_features), n_k)
    Ks = np.stack([X_dm[:, cols] @ X_dm[:, cols].T for cols in col_splits])
    K_single = Ks.sum(0)
    return {
        "Ks": Ks,
        "K_single": K_single,
        "Y": Y_dm,
        "runs": runs,
        "fold_indices": fold_indices,
    }


def _run_kernelridgenestedcv(nested_data, alphas, backend_name,
                             n_targets_batch=None, diagonalize_method="auto",
                             **kwargs):
    from sklearn.model_selection import PredefinedSplit

    from himalaya.backend import get_backend, set_backend
    from himalaya.kernel_ridge import KernelRidgeNestedCV

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        set_backend(backend_name)

    backend = get_backend()
    K = backend.asarray(nested_data["K_single"])
    Y = backend.asarray(nested_data["Y"])
    cv_split = PredefinedSplit(nested_data["runs"])

    solver_params = {"return_predictions": True}
    if diagonalize_method != "auto":
        solver_params["diagonalize_method"] = diagonalize_method
    if n_targets_batch is not None:
        solver_params["n_targets_batch"] = n_targets_batch

    model = KernelRidgeNestedCV(
        alphas=alphas, kernel="precomputed", cv=cv_split, warn=False,
        solver_params=solver_params,
    )

    _sync_backend(backend_name)
    t0 = time.perf_counter()
    model.fit(K, Y)
    _sync_backend(backend_name)
    t_fit = time.perf_counter() - t0

    preds = model.oof_predictions_
    extra = {
        "best_alphas": model.best_alphas_,
        "test_scores": model.test_scores_,
        "cv_scores": model.cv_scores_,
    }
    return model, preds, t_fit, 0.0, extra


def _run_kernelridgenestedcv_standard(nested_data, alphas, backend_name,
                                      n_targets_batch=None,
                                      diagonalize_method="auto", **kwargs):
    from sklearn.model_selection import PredefinedSplit

    from himalaya.backend import get_backend, set_backend
    from himalaya.kernel_ridge import solve_kernel_ridge_cv_eigenvalues
    from himalaya.scoring import r2_score

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        set_backend(backend_name)

    backend = get_backend()
    K = backend.asarray(nested_data["K_single"])
    Y = backend.asarray(nested_data["Y"])
    alphas_b = backend.asarray_like(alphas, K)
    outer_cv = PredefinedSplit(nested_data["runs"])
    splits = list(outer_cv.split(Y))
    n_samples, n_targets = Y.shape

    _sync_backend(backend_name)
    t0 = time.perf_counter()

    oof_preds = backend.zeros_like(Y)
    best_alphas_list = []
    test_scores_list = []
    cv_scores_list = []

    for i_f, (tr_np, te_np) in enumerate(splits):
        pos = np.full(n_samples, -1, dtype=np.int64)
        pos[tr_np] = np.arange(len(tr_np), dtype=np.int64)
        inner_fold = np.empty(len(tr_np), dtype=np.int64)
        code = 0
        for j_f, (_, j_te) in enumerate(splits):
            if j_f == i_f:
                continue
            inner_fold[pos[j_te]] = code
            code += 1
        inner_cv = PredefinedSplit(inner_fold)

        device = getattr(K, "device", None)
        tr_d = backend.to_gpu(tr_np, device=device)
        te_d = backend.to_gpu(te_np, device=device)
        a_i, w_i, cv_i = solve_kernel_ridge_cv_eigenvalues(
            K=K[tr_d][:, tr_d], Y=Y[tr_d], alphas=alphas_b, cv=inner_cv,
            n_targets_batch=n_targets_batch,
            diagonalize_method=(
                "svd" if diagonalize_method == "svd" else "eigh"
            ),
        )[:3]
        # solve_kernel_ridge_cv_eigenvalues always returns dual weights on CPU.
        K_te = K[te_d][:, tr_d]
        if n_targets_batch is not None and n_targets_batch < n_targets:
            pred_i = backend.zeros_like(Y, shape=(len(te_np), n_targets))
            for start in range(0, n_targets, n_targets_batch):
                batch = slice(start, start + n_targets_batch)
                w_b = backend.to_gpu(w_i[:, batch], device=device)
                pred_i[:, batch] = backend.matmul(K_te, w_b)
        else:
            pred_i = backend.matmul(K_te, backend.to_gpu(w_i, device=device))
        oof_preds[te_d] = pred_i
        test_scores_list.append(r2_score(Y[te_d], pred_i))
        best_alphas_list.append(a_i)
        cv_scores_list.append(backend.to_numpy(cv_i).max(0))

    best_alphas_all = backend.stack(best_alphas_list)
    test_scores_all = backend.stack(test_scores_list)
    cv_scores_all = np.stack(cv_scores_list)

    _sync_backend(backend_name)
    t_fit = time.perf_counter() - t0

    extra = {
        "best_alphas": best_alphas_all,
        "test_scores": test_scores_all,
        "cv_scores": cv_scores_all,
    }
    return None, oof_preds, t_fit, 0.0, extra


def _run_multiplekernelridgenestedcv(nested_data, alphas, backend_name,
                                     n_iter=5, random_state=42,
                                     n_targets_batch=None,
                                     diagonalize_method="auto",
                                     nested_split=False, **kwargs):
    from sklearn.model_selection import PredefinedSplit

    from himalaya.backend import get_backend, set_backend
    from himalaya.kernel_ridge import MultipleKernelRidgeNestedCV

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        set_backend(backend_name)

    backend = get_backend()
    Ks = backend.asarray(nested_data["Ks"])
    Y = backend.asarray(nested_data["Y"])
    cv_split = PredefinedSplit(nested_data["runs"])

    solver_params = dict(
        n_iter=n_iter,
        alphas=alphas,
        split=nested_split,
        return_predictions=True,
        progress_bar=False,
    )
    if diagonalize_method != "auto":
        solver_params["diagonalize_method"] = diagonalize_method
    if n_targets_batch is not None:
        solver_params["n_targets_batch"] = n_targets_batch

    model = MultipleKernelRidgeNestedCV(
        kernels="precomputed",
        solver="random_search",
        solver_params=solver_params,
        cv=cv_split,
        random_state=random_state,
    )

    _sync_backend(backend_name)
    t0 = time.perf_counter()
    model.fit(Ks, Y)
    _sync_backend(backend_name)
    t_fit = time.perf_counter() - t0

    preds = model.oof_predictions_
    extra = {
        "deltas": model.deltas_,
        "best_alphas": model.best_alphas_,
        "test_scores": model.test_scores_,
        "cv_scores": model.cv_scores_,
    }
    return model, preds, t_fit, 0.0, extra


def _run_multiplekernelridgenestedcv_standard(
        nested_data, alphas, backend_name, n_iter=5, random_state=42,
        n_targets_batch=None, diagonalize_method="auto", nested_split=False,
        **kwargs):
    from sklearn.model_selection import PredefinedSplit

    from himalaya.backend import get_backend, set_backend
    from himalaya.kernel_ridge import (
        generate_dirichlet_samples,
        predict_and_score_weighted_kernel_ridge,
        predict_weighted_kernel_ridge,
        solve_multiple_kernel_ridge_random_search,
    )
    from himalaya.scoring import r2_score, r2_score_split

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        set_backend(backend_name)

    backend = get_backend()
    Ks = backend.asarray(nested_data["Ks"])
    Y = backend.asarray(nested_data["Y"])
    alphas_b = backend.asarray_like(alphas, Ks)
    outer_cv = PredefinedSplit(nested_data["runs"])
    splits = list(outer_cv.split(Y))
    n_kernels, n_samples, _ = Ks.shape
    n_targets = Y.shape[1]
    outer_score_fn = r2_score_split if nested_split else r2_score

    _sync_backend(backend_name)
    t0 = time.perf_counter()

    gammas = generate_dirichlet_samples(
        n_samples=n_iter, n_kernels=n_kernels, random_state=random_state)
    gammas[0] = 1.0 / n_kernels
    gammas = backend.asarray(gammas, dtype=Ks.dtype)

    pred_shape = (
        (n_kernels, n_samples, n_targets) if nested_split
        else (n_samples, n_targets)
    )
    oof_preds = backend.zeros_like(Y, shape=pred_shape)
    deltas_list = []
    best_alphas_list = []
    test_scores_list = []
    cv_scores_list = []

    for i_f, (tr_np, te_np) in enumerate(splits):
        pos = np.full(n_samples, -1, dtype=np.int64)
        pos[tr_np] = np.arange(len(tr_np), dtype=np.int64)
        inner_fold = np.empty(len(tr_np), dtype=np.int64)
        code = 0
        for j_f, (_, j_te) in enumerate(splits):
            if j_f == i_f:
                continue
            inner_fold[pos[j_te]] = code
            code += 1
        inner_cv = PredefinedSplit(inner_fold)

        tr_d = backend.to_gpu(tr_np, device=getattr(Ks, "device", None))
        te_d = backend.to_gpu(te_np, device=getattr(Ks, "device", None))
        Ks_tr = Ks[:, tr_d][:, :, tr_d]
        Ks_te = Ks[:, te_d][:, :, tr_d]
        Y_tr = Y[tr_d]
        Y_te = Y[te_d]

        d_i, w_tr, cv_i = solve_multiple_kernel_ridge_random_search(
            Ks=Ks_tr, Y=Y_tr, n_iter=gammas, alphas=alphas_b, cv=inner_cv,
            return_weights="dual", n_targets_batch=n_targets_batch,
            progress_bar=False, diagonalize_method=diagonalize_method,
        )[:3]
        deltas_list.append(d_i)
        cv_scores_list.append(cv_i)
        best_alphas_list.append(1.0 / backend.exp(d_i).sum(0))

        sc_i = predict_and_score_weighted_kernel_ridge(
            Ks=Ks_te, dual_weights=w_tr, deltas=d_i, Y=Y_te,
            score_func=outer_score_fn, split=nested_split,
            n_targets_batch=n_targets_batch,
        )
        test_scores_list.append(sc_i)

        pred_i = predict_weighted_kernel_ridge(
            Ks=Ks_te, dual_weights=w_tr, deltas=d_i, split=nested_split,
            n_targets_batch=n_targets_batch,
        )
        if nested_split:
            oof_preds[:, te_d, :] = pred_i
        else:
            oof_preds[te_d, :] = pred_i

    deltas_all = backend.stack(deltas_list)
    best_alphas_all = backend.stack(best_alphas_list)
    test_scores_all = backend.stack(test_scores_list)
    cv_scores_all = backend.stack(cv_scores_list)

    _sync_backend(backend_name)
    t_fit = time.perf_counter() - t0

    extra = {
        "deltas": deltas_all,
        "best_alphas": best_alphas_all,
        "test_scores": test_scores_all,
        "cv_scores": cv_scores_all,
    }
    return None, oof_preds, t_fit, 0.0, extra


# ---------------------------------------------------------------------------
# Main benchmark logic
# ---------------------------------------------------------------------------

MODEL_RUNNERS = {
    "RidgeCV": _run_ridgecv,
    "KernelRidgeCV": _run_kernelridgecv,
    "GroupRidgeCV": _run_groupridgecv,
    "MultipleKernelRidgeCV": _run_multiplekernelridgecv,
    "KernelRidgeNestedCV": _run_kernelridgenestedcv,
    "KernelRidgeNestedCV_Standard": _run_kernelridgenestedcv_standard,
    "MultipleKernelRidgeNestedCV": _run_multiplekernelridgenestedcv,
    "MultipleKernelRidgeNestedCV_Standard": (
        _run_multiplekernelridgenestedcv_standard
    ),
}

DEFAULT_MODELS = [
    "RidgeCV",
    "KernelRidgeCV",
    "GroupRidgeCV",
    "MultipleKernelRidgeCV",
    "KernelRidgeNestedCV",
    "MultipleKernelRidgeNestedCV",
]

NESTED_MODEL_PAIRS = [
    ("KernelRidgeNestedCV_Standard", "KernelRidgeNestedCV"),
    ("MultipleKernelRidgeNestedCV_Standard", "MultipleKernelRidgeNestedCV"),
]

NESTED_MODELS = {
    "KernelRidgeNestedCV",
    "KernelRidgeNestedCV_Standard",
    "MultipleKernelRidgeNestedCV",
    "MultipleKernelRidgeNestedCV_Standard",
}

BENCHMARK_PRESETS = {
    "nested": {
        "n_samples": 900,
        "n_features": 600,
        "n_targets": 2000,
        "n_kernels": 3,
        "n_alphas": 20,
        "alpha_min": -2.0,
        "alpha_max": 7.0,
        "cv": 9,
        "n_iter": 10,
        "n_repetitions": 3,
        "models": [
            "KernelRidgeNestedCV_Standard",
            "KernelRidgeNestedCV",
            "MultipleKernelRidgeNestedCV_Standard",
            "MultipleKernelRidgeNestedCV",
        ],
    },
    "brief_small": {
        "n_samples": 720,
        "n_features": 600,
        "n_targets": 1500,
        "n_kernels": 3,
        "n_alphas": 20,
        "alpha_min": -2.0,
        "alpha_max": 7.0,
        "cv": 9,
        "n_iter": 25,
        "n_repetitions": 1,
        "models": [
            "MultipleKernelRidgeNestedCV_Standard",
            "MultipleKernelRidgeNestedCV",
        ],
    },
    "brief_large": {
        "n_samples": 1350,
        "n_features": 900,
        "n_targets": 10000,
        "n_kernels": 3,
        "n_alphas": 20,
        "alpha_min": -2.0,
        "alpha_max": 7.0,
        "cv": 9,
        "n_iter": 3,
        "n_repetitions": 1,
        "models": [
            "MultipleKernelRidgeNestedCV_Standard",
            "MultipleKernelRidgeNestedCV",
        ],
    },
    "nested_whole_brain": {
        "n_samples": 1800,
        "n_features": 1500,
        "n_targets": 80000,
        "n_kernels": 3,
        "n_alphas": 20,
        "alpha_min": -2.0,
        "alpha_max": 7.0,
        "cv": 9,
        "n_iter": 20,
        "n_targets_batch": 10000,
        "n_repetitions": 3,
        "models": [
            "MultipleKernelRidgeNestedCV_Standard",
            "MultipleKernelRidgeNestedCV",
        ],
    },
}

GPU_BACKENDS = ("torch_cuda", "torch_mps", "cupy")


def run_benchmarks(args, save_preds_path=None):
    rng = np.random.RandomState(args.seed)

    # Generate synthetic data once (float32 by default, float64 if requested)
    dtype = np.float64 if args.float64 else np.float32
    X = rng.randn(args.n_samples, args.n_features).astype(dtype)
    W_true = (
        rng.randn(args.n_features, args.n_targets) / np.sqrt(args.n_features)
    ).astype(dtype)
    Y = (X @ W_true
         + 0.5 * rng.randn(args.n_samples, args.n_targets).astype(dtype))

    split = int(0.8 * args.n_samples)
    X_train, X_test = X[:split], X[split:]
    Y_train = Y[:split]

    alphas = np.logspace(
        args.alpha_min, args.alpha_max, args.n_alphas, dtype=dtype)

    backends = args.backends
    models = args.models
    n_tb = args.n_targets_batch

    has_nested = any("Nested" in m for m in models)
    nested_data = (
        _build_nested_encoding_data(X, Y, args.cv, args.n_kernels)
        if has_nested else None
    )

    print(f"Models to benchmark:   {models}")
    print(f"Backends to benchmark: {backends}")
    print(
        f"Data: n_samples={args.n_samples} (train={split}, "
        f"test={args.n_samples - split}), n_features={args.n_features}, "
        f"n_targets={args.n_targets}, n_alphas={args.n_alphas}, "
        f"dtype={dtype.__name__}"
    )
    print(
        f"CV: folds={args.cv}, n_iter={args.n_iter}, "
        f"n_groups={args.n_groups}, n_kernels={args.n_kernels}, "
        f"split={args.split}, n_targets_batch={n_tb}, "
        f"repetitions={args.n_repetitions}"
    )
    if args.preset:
        print(f"Preset: {args.preset}")
    if args.warmup > 0:
        print(f"Warmup iterations for GPU backends: {args.warmup}")
    if args.diagonalize_method != "auto":
        print(f"Kernel diagonalize method: {args.diagonalize_method}")
    print()

    all_results = []
    saved_preds = {}
    nested_artifacts = {}

    for model_name in models:
        runner = MODEL_RUNNERS[model_name]
        print(f"{'=' * 60}")
        print(f"Model: {model_name}")
        print(f"{'=' * 60}")

        ref_preds = None
        ref_extras = None
        ref_backend = None

        run_kwargs = dict(
            X_train=X_train,
            Y_train=Y_train,
            X_test=X_test,
            nested_data=nested_data,
            alphas=alphas,
            cv=args.cv,
            n_iter=args.n_iter,
            random_state=args.seed,
            n_groups=args.n_groups,
            n_targets_batch=n_tb,
            diagonalize_method=args.diagonalize_method,
            nested_split=args.split,
        )

        for backend_name in backends:
            timings_fit = []
            timings_pred = []
            last_preds = None
            last_extras = None
            error_msg = None

            try:
                n_warmup = (
                    args.warmup if backend_name in GPU_BACKENDS else 0
                )
                for _ in range(n_warmup):
                    runner(backend_name=backend_name, **run_kwargs)

                for _ in range(args.n_repetitions):
                    _, preds, t_fit, t_pred, extras = runner(
                        backend_name=backend_name, **run_kwargs
                    )
                    timings_fit.append(t_fit)
                    timings_pred.append(t_pred)
                    last_preds = preds
                    last_extras = extras
            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {exc}"
                print(f"  [{backend_name}] ERROR: {error_msg}", flush=True)

            record = {
                "model": model_name,
                "backend": backend_name,
                "n_samples": args.n_samples,
                "n_features": args.n_features,
                "n_targets": args.n_targets,
                "n_groups": args.n_groups,
                "n_kernels": args.n_kernels,
                "n_alphas": args.n_alphas,
                "cv": args.cv,
                "n_iter": args.n_iter,
                "split": args.split,
                "n_targets_batch": n_tb,
                "input_dtype": dtype.__name__,
                "n_repetitions": args.n_repetitions,
            }

            if error_msg:
                record["status"] = "error"
                record["error"] = error_msg
                for k in (
                    "fit_time_mean", "fit_time_std", "fit_time_min",
                    "predict_time_mean", "predict_time_std",
                    "predict_time_min", "total_time_mean", "total_time_std",
                    "total_time_min",
                ):
                    record[k] = None
                all_results.append(record)
                continue

            record["status"] = "ok"
            record["fit_time_mean"] = float(np.mean(timings_fit))
            record["fit_time_std"] = float(np.std(timings_fit))
            record["fit_time_min"] = float(np.min(timings_fit))
            record["predict_time_mean"] = float(np.mean(timings_pred))
            record["predict_time_std"] = float(np.std(timings_pred))
            record["predict_time_min"] = float(np.min(timings_pred))
            timings_total = [
                f + p for f, p in zip(timings_fit, timings_pred)
            ]
            record["total_time_mean"] = float(np.mean(timings_total))
            record["total_time_std"] = float(np.std(timings_total))
            record["total_time_min"] = float(np.min(timings_total))

            if save_preds_path is not None and last_preds is not None:
                saved_preds[f"{model_name}::{backend_name}"] = (
                    _to_numpy(last_preds).astype(np.float32)
                )
            if "Nested" in model_name:
                nested_artifacts[(model_name, backend_name)] = {
                    "preds": last_preds,
                    "extras": last_extras,
                }

            print(
                f"  [{backend_name:12s}] fit: {record['fit_time_mean']:.4f}s "
                f"(+/- {record['fit_time_std']:.4f}s, "
                f"min {record['fit_time_min']:.4f}s), "
                f"predict: {record['predict_time_mean']:.4f}s "
                f"(+/- {record['predict_time_std']:.4f}s)",
                flush=True,
            )

            if ref_preds is None:
                ref_preds = last_preds
                ref_extras = last_extras
                ref_backend = backend_name
                record["reference_backend"] = None
                record["predictions_max_abs_diff"] = 0.0
                record["predictions_mean_abs_diff"] = 0.0
                record["predictions_max_rel_diff"] = 0.0
                record["predictions_correlation"] = 1.0
                record["attribute_diffs"] = {}
            else:
                record["reference_backend"] = ref_backend
                pred_cmp = _compare_arrays(
                    ref_preds, last_preds, "predictions"
                )
                record["predictions_max_abs_diff"] = pred_cmp.get(
                    "max_abs_diff"
                )
                record["predictions_mean_abs_diff"] = pred_cmp.get(
                    "mean_abs_diff"
                )
                record["predictions_max_rel_diff"] = pred_cmp.get(
                    "max_rel_diff"
                )
                record["predictions_correlation"] = pred_cmp.get(
                    "correlation"
                )

                attr_diffs = {}
                if ref_extras and last_extras:
                    for key in ref_extras:
                        if key in last_extras:
                            attr_diffs[key] = _compare_arrays(
                                ref_extras[key], last_extras[key], key
                            )
                record["attribute_diffs"] = attr_diffs

                corr = record["predictions_correlation"]
                corr_str = f"{corr:.8f}" if corr is not None else "N/A"
                print(
                    f"               vs {ref_backend}: "
                    f"max_abs_diff={record['predictions_max_abs_diff']:.2e}, "
                    f"mean_abs_diff={record['predictions_mean_abs_diff']:.2e},"
                    f" correlation={corr_str}",
                    flush=True,
                )

            all_results.append(record)

        print()

    if save_preds_path is not None:
        np.savez(save_preds_path, **saved_preds)

    nested_comparisons = _compute_nested_cv_comparisons(
        all_results, nested_artifacts)
    return all_results, nested_comparisons


def _compute_nested_cv_comparisons(results, nested_artifacts):
    """Compare closed-form NestedCV models head-to-head against their standard
    outer-loop himalaya counterparts on each backend."""
    rec_map = {
        (r["model"], r["backend"]): r
        for r in results if r.get("status") == "ok"
    }
    comparisons = []
    for std_model, fast_model in NESTED_MODEL_PAIRS:
        seen_backends = []
        for r in results:
            if (r["model"] in (std_model, fast_model)
                    and r["backend"] not in seen_backends):
                seen_backends.append(r["backend"])
        for b_name in seen_backends:
            r_std = rec_map.get((std_model, b_name))
            r_fast = rec_map.get((fast_model, b_name))
            if r_std is None or r_fast is None:
                continue
            std_fit = r_std["fit_time_mean"]
            fast_fit = r_fast["fit_time_mean"]
            std_min = r_std["fit_time_min"]
            fast_min = r_fast["fit_time_min"]
            entry = {
                "model": fast_model,
                "standard_model": std_model,
                "backend": b_name,
                "standard_fit_mean": std_fit,
                "standard_fit_std": r_std["fit_time_std"],
                "standard_fit_min": std_min,
                "closed_form_fit_mean": fast_fit,
                "closed_form_fit_std": r_fast["fit_time_std"],
                "closed_form_fit_min": fast_min,
                "speedup_mean": (
                    float(std_fit / fast_fit) if fast_fit > 0 else None
                ),
                "speedup_min": (
                    float(std_min / fast_min) if fast_min > 0 else None
                ),
            }
            art_std = nested_artifacts.get((std_model, b_name))
            art_fast = nested_artifacts.get((fast_model, b_name))
            if art_std and art_fast:
                oof_cmp = _compare_arrays(
                    art_std["preds"], art_fast["preds"], "oof_predictions")
                entry["oof_max_abs_diff"] = oof_cmp.get("max_abs_diff")
                entry["oof_mean_abs_diff"] = oof_cmp.get("mean_abs_diff")
                entry["oof_correlation"] = oof_cmp.get("correlation")
                ex_s = art_std.get("extras") or {}
                ex_f = art_fast.get("extras") or {}
                if "test_scores" in ex_s and "test_scores" in ex_f:
                    ts_cmp = _compare_arrays(
                        ex_s["test_scores"], ex_f["test_scores"],
                        "test_scores",
                    )
                    entry["test_scores_max_abs_diff"] = ts_cmp.get(
                        "max_abs_diff")
                    entry["test_scores_mean_real_r2"] = float(
                        np.mean(_to_numpy(ex_f["test_scores"])))
                hp_key = "deltas" if "deltas" in ex_f else "best_alphas"
                if hp_key in ex_s and hp_key in ex_f:
                    hp_s = _to_numpy(ex_s[hp_key])
                    hp_f = _to_numpy(ex_f[hp_key])
                    agree = np.isclose(hp_s, hp_f, rtol=1e-4, atol=1e-5)
                    entry["hyperparam_agreement"] = float(np.mean(agree))
            comparisons.append(entry)
    return comparisons


# ---------------------------------------------------------------------------
# Serialization & Markdown formatting
# ---------------------------------------------------------------------------

def _build_json_payload(results, system_info, args, nested_comparisons=None):
    payload = {
        "system_info": system_info,
        "parameters": {
            "preset": args.preset,
            "n_samples": args.n_samples,
            "n_features": args.n_features,
            "n_targets": args.n_targets,
            "n_groups": args.n_groups,
            "n_kernels": args.n_kernels,
            "n_alphas": args.n_alphas,
            "alpha_min": args.alpha_min,
            "alpha_max": args.alpha_max,
            "cv": args.cv,
            "n_iter": args.n_iter,
            "split": args.split,
            "n_targets_batch": args.n_targets_batch,
            "diagonalize_method": args.diagonalize_method,
            "n_repetitions": args.n_repetitions,
            "warmup": args.warmup,
            "seed": args.seed,
            "float64": args.float64,
            "backends": args.backends,
            "models": args.models,
        },
        "results": results,
    }
    if nested_comparisons:
        payload["nested_cv_comparisons"] = nested_comparisons
    return payload


def write_json(results, system_info, args, path, nested_comparisons=None):
    """Write full results with metadata to JSON."""
    output = _build_json_payload(
        results, system_info, args, nested_comparisons=nested_comparisons)
    with open(path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"JSON results written to {path}")


def write_csv(results, path):
    """Write a flat CSV table with the key columns."""
    columns = [
        "model",
        "backend",
        "status",
        "n_samples",
        "n_features",
        "n_targets",
        "input_dtype",
        "n_repetitions",
        "fit_time_mean",
        "fit_time_std",
        "fit_time_min",
        "predict_time_mean",
        "predict_time_std",
        "predict_time_min",
        "total_time_mean",
        "total_time_std",
        "total_time_min",
        "reference_backend",
        "predictions_max_abs_diff",
        "predictions_mean_abs_diff",
        "predictions_max_rel_diff",
        "predictions_correlation",
    ]
    with open(path, "w") as f:
        f.write(",".join(columns) + "\n")
        for row in results:
            vals = [
                "" if row.get(col) is None else str(row.get(col, ""))
                for col in columns
            ]
            f.write(",".join(vals) + "\n")
    print(f"CSV results written to {path}")


def _render_gfm_table(headers, alignments, rows):
    """Render a clean, aligned GitHub-Flavored Markdown table."""
    safe_headers = [h.replace("|", "/") for h in headers]
    safe_rows = [
        [str(cell).replace("|", "/") for cell in row] for row in rows
    ]
    widths = [max(3, len(h)) for h in safe_headers]
    for row in safe_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _pad(text, width, align):
        return text.rjust(width) if align == "r" else text.ljust(width)

    header_line = (
        "| "
        + " | ".join(
            _pad(h, w, a)
            for h, w, a in zip(safe_headers, widths, alignments)
        )
        + " |"
    )
    sep_cells = []
    for w, a in zip(widths, alignments):
        if a == "r":
            sep_cells.append("-" * (w - 1) + ":")
        else:
            sep_cells.append(":" + "-" * (w - 1))
    sep_line = "| " + " | ".join(sep_cells) + " |"

    body_lines = [
        "| "
        + " | ".join(
            _pad(c, w, a) for c, w, a in zip(row, widths, alignments)
        )
        + " |"
        for row in safe_rows
    ]
    return "\n".join([header_line, sep_line] + body_lines)


def _format_metadata_markdown(system_info, params, title="Himalaya Benchmark"):
    """Format concise Markdown header summarizing hardware & workload."""
    hw_parts = [system_info.get("processor", "unknown CPU")]
    if system_info.get("cpu_count"):
        hw_parts[0] += f" ({system_info['cpu_count']} cores)"
    if system_info.get("cuda_device"):
        hw_parts.append(f"CUDA: {system_info['cuda_device']}")
    if system_info.get("mps_available"):
        hw_parts.append("Apple MPS")

    pkg_parts = [f"Python {system_info.get('python_version', '?')}"]
    if system_info.get("numpy_version"):
        pkg_parts.append(f"NumPy {system_info['numpy_version']}")
    if system_info.get("torch_version") not in (None, "not installed"):
        pkg_parts.append(f"PyTorch {system_info['torch_version']}")
    if system_info.get("cupy_version"):
        pkg_parts.append(f"CuPy {system_info['cupy_version']}")

    git_str = ""
    if system_info.get("git_sha"):
        branch = system_info.get("git_branch", "")
        if branch and branch != "HEAD":
            git_str = f" (`{branch}` @ `{system_info['git_sha']}`)"
        else:
            git_str = f" (`{system_info['git_sha']}`)"

    dtype_name = "float64" if params.get("float64") else "float32"
    lines = [
        f"### {title}{git_str}",
        "",
        f"- **Hardware:** {' / '.join(hw_parts)} — "
        f"`{system_info.get('platform', '')}`",
        f"- **Stack:** {', '.join(pkg_parts)}",
    ]
    if params:
        lines.append(
            f"- **Dataset:** `n_samples={params.get('n_samples')}`, "
            f"`n_features={params.get('n_features')}`, "
            f"`n_targets={params.get('n_targets')}`, "
            f"`n_alphas={params.get('n_alphas')}`, "
            f"`cv={params.get('cv')}`, `n_iter={params.get('n_iter')}`, "
            f"`n_groups={params.get('n_groups', 5)}`, "
            f"`n_targets_batch={params.get('n_targets_batch')}`, "
            f"`dtype={dtype_name}`, "
            f"`n_repetitions={params.get('n_repetitions')}`"
        )
    return "\n".join(lines)


def format_backend_markdown_table(results):
    """Build a GitHub-Flavored Markdown table comparing backends."""
    ref_times = {}
    for rec in results:
        if rec.get("reference_backend") is None and rec.get("status") == "ok":
            ref_times[rec["model"]] = (
                rec["fit_time_mean"],
                rec["predict_time_mean"],
                rec["total_time_mean"],
            )

    def _speedup(rec, idx, key):
        ref = ref_times.get(rec.get("model"))
        cur_t = rec.get(key)
        if ref is None or ref[idx] is None or cur_t is None or cur_t == 0:
            return "-"
        ratio = ref[idx] / cur_t
        if rec.get("reference_backend") is None:
            return "1.00x"
        return f"**{ratio:.2f}x**" if ratio >= 1.05 else f"{ratio:.2f}x"

    def _fmt_mean_std(rec, mean_key, std_key):
        m = rec.get(mean_key)
        s = rec.get(std_key)
        if m is None:
            return "ERROR"
        if s is not None and rec.get("n_repetitions", 1) > 1:
            return f"{m:.4f}s ± {s:.4f}s"
        return f"{m:.4f}s"

    headers = [
        "Model",
        "Backend",
        "Fit (mean ± std)",
        "Fit (min)",
        "Fit vs Ref",
        "Predict",
        "Total",
        "Total vs Ref",
        "Max Abs Diff",
        "Correlation",
    ]
    alignments = ["l", "l", "r", "r", "r", "r", "r", "r", "r", "r"]
    rows = []
    for r in results:
        if r.get("status") != "ok":
            err = (r.get("error") or "error")[:40]
            rows.append([
                f"`{r.get('model', '')}`",
                f"`{r.get('backend', '')}`",
                err, "-", "-", "-", "-", "-", "-", "-",
            ])
            continue
        is_ref = r.get("reference_backend") is None
        max_diff = (
            "-"
            if is_ref or r.get("predictions_max_abs_diff") is None
            else f"`{r['predictions_max_abs_diff']:.2e}`"
        )
        corr = (
            "-"
            if is_ref or r.get("predictions_correlation") is None
            else f"`{r['predictions_correlation']:.8f}`"
        )
        rows.append([
            f"`{r.get('model', '')}`",
            f"`{r.get('backend', '')}`",
            _fmt_mean_std(r, "fit_time_mean", "fit_time_std"),
            f"{r['fit_time_min']:.4f}s",
            _speedup(r, 0, "fit_time_mean"),
            f"{r['predict_time_mean']:.4f}s",
            f"{r['total_time_mean']:.4f}s",
            _speedup(r, 2, "total_time_mean"),
            max_diff,
            corr,
        ])
    return _render_gfm_table(headers, alignments, rows)


def format_nested_cv_markdown_table(nested_comparisons):
    """Build a GitHub-Flavored Markdown table comparing closed-form NestedCV
    against standard outer-loop himalaya nested CV."""
    headers = [
        "Model",
        "Backend",
        "Standard Nested CV",
        "Closed-Form Nested CV",
        "Speedup (mean)",
        "Speedup (min)",
        "OOF Max Diff",
        "OOF Corr",
        "Test R2 Max Diff",
        "HP Match",
    ]
    alignments = ["l", "l", "r", "r", "r", "r", "r", "r", "r", "r"]
    rows = []
    for c in nested_comparisons:
        sp_m = c.get("speedup_mean")
        sp_min = c.get("speedup_min")
        sp_m_str = (
            f"**{sp_m:.2f}x**" if sp_m and sp_m >= 1.05
            else (f"{sp_m:.2f}x" if sp_m else "-")
        )
        sp_min_str = (
            f"**{sp_min:.2f}x**" if sp_min and sp_min >= 1.05
            else (f"{sp_min:.2f}x" if sp_min else "-")
        )
        oof_diff = (
            f"`{c['oof_max_abs_diff']:.2e}`"
            if c.get("oof_max_abs_diff") is not None else "-"
        )
        oof_corr = (
            f"`{c['oof_correlation']:.8f}`"
            if c.get("oof_correlation") is not None else "-"
        )
        ts_diff = (
            f"`{c['test_scores_max_abs_diff']:.2e}`"
            if c.get("test_scores_max_abs_diff") is not None else "-"
        )
        hp_agree = (
            f"{100.0 * c['hyperparam_agreement']:.2f}%"
            if c.get("hyperparam_agreement") is not None else "-"
        )
        rows.append([
            f"`{c['model']}`",
            f"`{c['backend']}`",
            f"{c['standard_fit_mean']:.4f}s",
            f"**{c['closed_form_fit_mean']:.4f}s**",
            sp_m_str,
            sp_min_str,
            oof_diff,
            oof_corr,
            ts_diff,
            hp_agree,
        ])
    return _render_gfm_table(headers, alignments, rows)


def _format_failure_status(record):
    err = str(record.get("error", "")).lower()
    if "out of memory" in err:
        if "cuda" in err or record.get("backend") in ("torch_cuda", "cupy"):
            return "CUDA OOM"
        return "OOM"
    return "ERROR"


def format_comparison_markdown_table(
    base_payload, new_payload, base_label="Baseline", new_label="Current",
    cross_diffs=None,
):
    """Build a GitHub-Flavored Markdown table comparing two benchmark runs
    (across git refs or across different machines/backends)."""
    base_results = base_payload.get("results", [])
    base_map = {(r["model"], r["backend"]): r for r in base_results}
    best_base_per_model = {}
    for r in base_results:
        if r.get("status") != "ok" or r.get("total_time_mean") is None:
            continue
        m = r["model"]
        if (m not in best_base_per_model
                or r["total_time_mean"]
                < best_base_per_model[m]["total_time_mean"]):
            best_base_per_model[m] = r

    new_results = new_payload.get("results", [])

    has_diffs = bool(cross_diffs)
    headers = [
        "Model",
        "Backend",
        f"Fit ({base_label})",
        f"Fit ({new_label})",
        "Fit Speedup",
        f"Predict ({base_label})",
        f"Predict ({new_label})",
        "Total Speedup",
    ]
    alignments = ["l", "l", "r", "r", "r", "r", "r", "r"]
    if has_diffs:
        headers.extend(["Max Abs Diff", "Correlation"])
        alignments.extend(["r", "r"])

    rows = []
    for r_new in new_results:
        key = (r_new.get("model"), r_new.get("backend"))
        r_base = base_map.get(key)
        backend_cell = f"`{key[1]}`"
        if r_base is None:
            # Cross-machine fallback: compare unmatched backend (e.g.
            # torch_cuda or torch_mps) against baseline's fastest backend.
            r_base = best_base_per_model.get(key[0])
            if r_base is None:
                continue
            backend_cell = f"`{key[1]}` (vs `{r_base['backend']}`)"

        base_ok = r_base.get("status") == "ok"
        new_ok = r_new.get("status") == "ok"
        if not base_ok or not new_ok:
            bf_str = (f"{r_base['fit_time_mean']:.4f}s"
                      if base_ok else _format_failure_status(r_base))
            nf_str = (f"**{r_new['fit_time_mean']:.4f}s**"
                      if new_ok else _format_failure_status(r_new))
            bp_str = (f"{r_base['predict_time_mean']:.4f}s"
                      if base_ok else "—")
            np_str = (f"{r_new['predict_time_mean']:.4f}s"
                      if new_ok else "—")
            row = [
                f"`{key[0]}`",
                backend_cell,
                bf_str,
                nf_str,
                "—",
                bp_str,
                np_str,
                "—",
            ]
            if has_diffs:
                row.extend(["—", "—"])
            rows.append(row)
            continue

        bf = r_base["fit_time_mean"]
        nf = r_new["fit_time_mean"]
        bp = r_base["predict_time_mean"]
        np_t = r_new["predict_time_mean"]
        bt = r_base["total_time_mean"]
        nt = r_new["total_time_mean"]

        fit_sp = bf / nf if nf > 0 else 0.0
        tot_sp = bt / nt if nt > 0 else 0.0
        fit_sp_str = f"**{fit_sp:.2f}x**" if fit_sp >= 1.05 else f"{fit_sp:.2f}x"
        tot_sp_str = f"**{tot_sp:.2f}x**" if tot_sp >= 1.05 else f"{tot_sp:.2f}x"

        row = [
            f"`{key[0]}`",
            backend_cell,
            f"{bf:.4f}s",
            f"**{nf:.4f}s**" if fit_sp >= 1.05 else f"{nf:.4f}s",
            fit_sp_str,
            f"{bp:.4f}s",
            f"{np_t:.4f}s",
            tot_sp_str,
        ]
        if has_diffs:
            cmp = cross_diffs.get(f"{key[0]}::{key[1]}")
            if cmp and "max_abs_diff" in cmp:
                corr = cmp.get("correlation")
                corr_str = f"`{corr:.8f}`" if corr is not None else "N/A"
                row.extend([f"`{cmp['max_abs_diff']:.2e}`", corr_str])
            else:
                row.extend(["-", "-"])
        rows.append(row)

    return _render_gfm_table(headers, alignments, rows)


def print_summary_table(results, system_info=None, params=None, md_path=None,
                        extra_sections=None):
    """Print a complete GitHub-Flavored Markdown report and optionally save it."""
    sections = []
    if system_info is not None:
        sections.append(_format_metadata_markdown(system_info, params or {}))
    if extra_sections:
        sections.extend(extra_sections)
    sections.append("#### Cross-Backend Summary\n\n"
                    + format_backend_markdown_table(results))

    report = "\n\n".join(sections) + "\n"
    print("\n" + report)
    if md_path is not None:
        with open(md_path, "w") as f:
            f.write(report)
        print(f"Markdown report written to {md_path}")


def plot_results(results, output_dir, stamp):
    """Plot a grouped bar chart of total computation time by model and backend."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, skipping plot.")
        return

    ok_results = [r for r in results if r.get("status") == "ok"]
    if not ok_results:
        return

    models = []
    for r in ok_results:
        if r["model"] not in models:
            models.append(r["model"])
    backends = []
    for r in ok_results:
        if r["backend"] not in backends:
            backends.append(r["backend"])

    data = {
        (r["model"], r["backend"]): (
            r["total_time_mean"], r["total_time_std"]
        )
        for r in ok_results
    }

    x = np.arange(len(models))
    n_backends = len(backends)
    width = 0.8 / n_backends

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 2.8), 5))
    for i, backend in enumerate(backends):
        means = [data.get((m, backend), (0, 0))[0] for m in models]
        stds = [data.get((m, backend), (0, 0))[1] for m in models]
        offset = (i - (n_backends - 1) / 2) * width
        ax.bar(
            x + offset, means, width, yerr=stds, label=backend, capsize=3
        )

    ax.set_ylabel("Total time (s)")
    ax.set_title("Benchmark: Total Computation Time (fit + predict)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=12 if len(models) > 4 else 0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    plot_path = os.path.join(output_dir, f"benchmark_{stamp}.png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {plot_path}")


# ---------------------------------------------------------------------------
# Git worktree comparison driver
# ---------------------------------------------------------------------------

def _find_git_root(start_dir):
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=start_dir, stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return None


def _build_worker_cmd(script_path, args, repo_root, json_out, preds_out):
    cmd = [
        sys.executable,
        "-u",
        script_path,
        "--_worker_repo", repo_root,
        "--_worker_json", json_out,
        "--_worker_preds", preds_out,
        "--n_samples", str(args.n_samples),
        "--n_features", str(args.n_features),
        "--n_targets", str(args.n_targets),
        "--n_groups", str(args.n_groups),
        "--n_kernels", str(args.n_kernels),
        "--n_alphas", str(args.n_alphas),
        "--alpha_min", str(args.alpha_min),
        "--alpha_max", str(args.alpha_max),
        "--cv", str(args.cv),
        "--n_iter", str(args.n_iter),
        "--n_repetitions", str(args.n_repetitions),
        "--seed", str(args.seed),
        "--warmup", str(args.warmup),
        "--n_targets_batch",
        "0" if args.n_targets_batch is None else str(args.n_targets_batch),
        "--diagonalize_method", args.diagonalize_method,
        "--backends", ",".join(args.backends),
        "--models", ",".join(args.models),
    ]
    if args.split:
        cmd.append("--split")
    if args.float64:
        cmd.append("--float64")
    return cmd


def _run_git_ref_comparison(args, repo_root, script_path):
    """Benchmark current checkout against ``args.compare_ref`` in a clean
    temporary git worktree and write full outputs + Markdown report."""
    base_ref = args.compare_ref
    base_sha = subprocess.check_output(
        ["git", "rev-parse", "--short", base_ref],
        cwd=repo_root, text=True,
    ).strip()
    cur_info = _get_git_info(repo_root)
    cur_sha = cur_info.get("git_sha", "HEAD")
    cur_branch = cur_info.get("git_branch", "HEAD")
    cur_label = (
        f"{cur_branch}@{cur_sha}"
        if cur_branch and cur_branch != "HEAD" else cur_sha
    )
    base_label = f"{base_ref}@{base_sha}" if base_ref != base_sha else base_sha

    subprocess.run(["git", "worktree", "prune"], cwd=repo_root, check=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        base_wt = os.path.join(tmpdir, "base_wt")
        cur_json = os.path.join(tmpdir, "cur.json")
        base_json = os.path.join(tmpdir, "base.json")
        cur_preds_npz = os.path.join(tmpdir, "cur_preds.npz")
        base_preds_npz = os.path.join(tmpdir, "base_preds.npz")

        subprocess.run(
            ["git", "worktree", "add", "--detach", base_wt, base_ref],
            cwd=repo_root, check=True,
        )
        try:
            print(f"\n[1/2] Benchmarking Current ({cur_label})...", flush=True)
            subprocess.run(
                _build_worker_cmd(
                    script_path, args, repo_root, cur_json, cur_preds_npz
                ),
                check=True,
            )

            print(
                f"\n[2/2] Benchmarking Baseline ({base_label})...", flush=True
            )
            subprocess.run(
                _build_worker_cmd(
                    script_path, args, base_wt, base_json, base_preds_npz
                ),
                check=True,
            )
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", base_wt],
                cwd=repo_root, check=False,
            )
            subprocess.run(
                ["git", "worktree", "prune"], cwd=repo_root, check=False
            )

        with open(cur_json) as f:
            cur_payload = json.load(f)
        with open(base_json) as f:
            base_payload = json.load(f)

        cross_diffs = {}
        if os.path.exists(cur_preds_npz) and os.path.exists(base_preds_npz):
            with np.load(cur_preds_npz) as cp, np.load(base_preds_npz) as bp:
                for key in cp.files:
                    if key in bp.files:
                        cross_diffs[key] = _compare_arrays(
                            bp[key], cp[key], key
                        )

    os.makedirs(args.output_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(args.output_dir, f"benchmark_{stamp}.json")
    base_json_out = os.path.join(
        args.output_dir, f"benchmark_{stamp}_baseline_{base_sha}.json"
    )
    csv_path = os.path.join(args.output_dir, f"benchmark_{stamp}.csv")
    md_path = os.path.join(args.output_dir, f"benchmark_{stamp}.md")

    cur_payload["baseline_comparison"] = {
        "baseline_ref": base_ref,
        "baseline_sha": base_sha,
        "baseline_json": os.path.basename(base_json_out),
        "prediction_diffs_vs_baseline": cross_diffs,
    }
    with open(json_path, "w") as f:
        json.dump(cur_payload, f, indent=2, default=str)
    with open(base_json_out, "w") as f:
        json.dump(base_payload, f, indent=2, default=str)
    print(f"JSON results written to {json_path} (and {base_json_out})")

    write_csv(cur_payload["results"], csv_path)
    plot_results(cur_payload["results"], args.output_dir, stamp)

    extra_sections = []
    if cur_payload.get("nested_cv_comparisons"):
        extra_sections.append(
            "#### Nested CV Speedup (Closed-Form vs. Standard Outer-Loop)\n\n"
            + format_nested_cv_markdown_table(
                cur_payload["nested_cv_comparisons"])
        )
    extra_sections.append(
        f"#### Speedup vs. `{base_label}`\n\n"
        + format_comparison_markdown_table(
            base_payload,
            cur_payload,
            base_label=base_label,
            new_label=cur_label,
            cross_diffs=cross_diffs,
        )
    )
    print_summary_table(
        cur_payload["results"],
        system_info=cur_payload.get("system_info"),
        params=cur_payload.get("parameters"),
        md_path=md_path,
        extra_sections=extra_sections,
    )


def _describe_machine_label(payload, fallback):
    sys_info = payload.get("system_info", {})
    if sys_info.get("cuda_device"):
        return sys_info["cuda_device"]
    if sys_info.get("mps_available"):
        return f"{sys_info.get('processor', 'Apple Silicon')} (MPS)"
    if sys_info.get("processor"):
        return sys_info["processor"]
    return sys_info.get("git_sha") or fallback


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark himalaya backends and git refs for speed "
        "and numerical equivalence."
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=list(BENCHMARK_PRESETS),
        help="Preconfigured nested-CV workload for cross-machine benchmarking "
        f"({list(BENCHMARK_PRESETS)}). Explicit CLI flags override preset "
        "values.",
    )
    parser.add_argument("--n_samples", type=int, default=3000)
    parser.add_argument("--n_features", type=int, default=1000)
    parser.add_argument("--n_targets", type=int, default=30000)
    parser.add_argument(
        "--n_groups", type=int, default=5,
        help="Number of feature groups for GroupRidgeCV (default: 5).",
    )
    parser.add_argument(
        "--n_kernels", type=int, default=3,
        help="Number of linear feature bands for nested MKR benchmarks "
        "(default: 3).",
    )
    parser.add_argument("--n_alphas", type=int, default=20)
    parser.add_argument(
        "--alpha_min", type=float, default=-3.0,
        help="Lower bound for logspace alphas, 10^alpha_min (default: -3).",
    )
    parser.add_argument(
        "--alpha_max", type=float, default=20.0,
        help="Upper bound for logspace alphas, 10^alpha_max (default: 20).",
    )
    parser.add_argument("--cv", type=int, default=3)
    parser.add_argument("--n_iter", type=int, default=5)
    parser.add_argument(
        "--split", action="store_true",
        help="Evaluate split R^2 across kernels in nested MKR benchmarks.",
    )
    parser.add_argument(
        "--n_repetitions", type=int, default=10,
        help="Repetitions per benchmark (default: 10).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--backends",
        type=str,
        default=None,
        help="Comma-separated backends, e.g. 'torch,torch_mps' or "
        "'torch,torch_cuda'. Default: auto-detect.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated models from "
        f"{list(MODEL_RUNNERS)} (default: {DEFAULT_MODELS}).",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Directory for result files. Default: "
        "benchmarks/benchmark_results (relative to script).",
    )
    parser.add_argument(
        "--float64", action="store_true",
        help="Use float64 input instead of the default float32.",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Quick smoke test with small dimensions "
        "(n_samples=200, n_features=100, n_targets=50, n_alphas=5, "
        "n_repetitions=3).",
    )
    parser.add_argument(
        "--warmup", type=int, default=1,
        help="Number of untimed warmup iterations for GPU backends "
        "(torch_cuda, torch_mps, cupy). Default: 1.",
    )
    parser.add_argument(
        "--n_targets_batch", type=int, default=5000,
        help="Size of target batches during cross-validation (pass 0 for "
        "None / unbatched). Default: 5000.",
    )
    parser.add_argument(
        "--diagonalize_method", type=str, default="auto",
        choices=["auto", "eigh", "svd", "cholesky"],
        help="Method for kernel matrix diagonalization/factorization in "
        "KernelRidgeCV / MultipleKernelRidgeCV / NestedCV. Default: auto.",
    )
    parser.add_argument(
        "--compare_ref", type=str, default=None,
        help="Git ref (e.g. 'main' or 'upstream/main') to benchmark against "
        "the current checkout using a temporary git worktree.",
    )
    parser.add_argument(
        "--compare_json", nargs="+", default=None,
        metavar="JSON_PATH",
        help="Compare against a saved benchmark JSON file, or pass two JSON "
        "files (baseline.json current.json) to print a Markdown comparison "
        "without running new benchmarks.",
    )
    # Internal flags used by --compare_ref worker subprocesses
    parser.add_argument("--_worker_repo", type=str, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--_worker_json", type=str, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--_worker_preds", type=str, default=None,
                        help=argparse.SUPPRESS)
    pre_args = parser.parse_args()

    # Pure offline JSON-to-JSON comparison mode (no benchmarks executed)
    if pre_args.compare_json and len(pre_args.compare_json) == 2:
        args = pre_args
        with open(args.compare_json[0]) as f:
            base_payload = json.load(f)
        with open(args.compare_json[1]) as f:
            new_payload = json.load(f)
        same_hw = (
            base_payload.get("system_info", {}).get("processor")
            == new_payload.get("system_info", {}).get("processor")
            and base_payload.get("system_info", {}).get("cuda_device")
            == new_payload.get("system_info", {}).get("cuda_device")
        )
        if same_hw:
            base_lbl = (
                base_payload.get("system_info", {}).get("git_sha")
                or os.path.basename(args.compare_json[0])
            )
            new_lbl = (
                new_payload.get("system_info", {}).get("git_sha")
                or os.path.basename(args.compare_json[1])
            )
        else:
            base_lbl = _describe_machine_label(
                base_payload, os.path.basename(args.compare_json[0]))
            new_lbl = _describe_machine_label(
                new_payload, os.path.basename(args.compare_json[1]))
        stored_diffs = (
            new_payload.get("baseline_comparison", {})
            .get("prediction_diffs_vs_baseline")
        )
        extra_secs = []
        if not same_hw and base_payload.get("system_info"):
            base_fname = os.path.basename(args.compare_json[0])
            extra_secs.append(
                _format_metadata_markdown(
                    base_payload["system_info"],
                    base_payload.get("parameters", {}),
                    title=f"Baseline Machine (`{base_fname}`)",
                )
            )
        if new_payload.get("nested_cv_comparisons"):
            extra_secs.append(
                "#### Nested CV Speedup (Closed-Form vs. Standard Outer-Loop)\n\n"
                + format_nested_cv_markdown_table(
                    new_payload["nested_cv_comparisons"])
            )
        extra_secs.append(
            f"#### Speedup (`{base_lbl}` vs. `{new_lbl}`)\n\n"
            + format_comparison_markdown_table(
                base_payload, new_payload,
                base_label=base_lbl, new_label=new_lbl,
                cross_diffs=stored_diffs,
            )
        )
        print_summary_table(
            new_payload.get("results", []),
            system_info=new_payload.get("system_info"),
            params=new_payload.get("parameters"),
            extra_sections=extra_secs,
        )
        return
    elif pre_args.compare_json and len(pre_args.compare_json) > 2:
        parser.error("--compare_json accepts 1 or 2 JSON paths.")

    models_from_default = (pre_args.preset is None and pre_args.models is None)
    defaults_override = {}
    if pre_args.preset is not None:
        for key, val in BENCHMARK_PRESETS[pre_args.preset].items():
            if key == "models" and isinstance(val, (list, tuple)):
                defaults_override[key] = ",".join(val)
            else:
                defaults_override[key] = val
    if pre_args.fast:
        defaults_override.update({
            "n_samples": 180, "n_features": 90, "n_targets": 48,
            "n_alphas": 5, "alpha_max": 3, "n_repetitions": 2,
        })
    if defaults_override:
        parser.set_defaults(**defaults_override)
    args = parser.parse_args()

    if args.n_targets_batch == 0:
        args.n_targets_batch = None

    script_path = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_path)
    repo_root = args._worker_repo or _find_git_root(script_dir)
    if repo_root:
        _activate_repo_root(repo_root)

    if args.output_dir is None:
        args.output_dir = os.path.join(script_dir, "benchmark_results")

    if args.backends is None:
        args.backends = _detect_backends()
    else:
        args.backends = [
            b.strip() for b in args.backends.split(",") if b.strip()
        ]

    if args.models is None:
        args.models = list(DEFAULT_MODELS)
    else:
        args.models = [
            m.strip() for m in args.models.split(",") if m.strip()
        ]
        unknown = [m for m in args.models if m not in MODEL_RUNNERS]
        if unknown:
            parser.error(
                f"Unknown model(s) {unknown}; choose from {list(MODEL_RUNNERS)}"
            )

    if args.cv < 3:
        nested_in_models = [m for m in args.models if m in NESTED_MODELS]
        if nested_in_models:
            if models_from_default:
                args.models = [
                    m for m in args.models if m not in NESTED_MODELS
                ]
                print(
                    f"Note: skipping nested CV models {nested_in_models} "
                    f"because --cv={args.cv} < 3."
                )
            else:
                raise ValueError(
                    "Nested cross-validation requires --cv >= 3 "
                    f"(got {args.cv})."
                )

    # Subprocess worker mode for --compare_ref
    if args._worker_json:
        system_info = _get_system_info(repo_root)
        print("System information:")
        for k, v in system_info.items():
            print(f"  {k}: {v}")
        print()
        results, nested_comparisons = run_benchmarks(
            args, save_preds_path=args._worker_preds)
        payload = _build_json_payload(
            results, system_info, args, nested_comparisons=nested_comparisons)
        with open(args._worker_json, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        return

    # Head-to-head git worktree comparison mode
    if args.compare_ref:
        if not repo_root:
            parser.error("--compare_ref requires running inside a git repo.")
        _run_git_ref_comparison(args, repo_root, script_path)
        print("Done.")
        return

    # Standard single-checkout benchmark mode
    system_info = _get_system_info(repo_root)
    print("System information:")
    for k, v in system_info.items():
        print(f"  {k}: {v}")
    print()

    results, nested_comparisons = run_benchmarks(args)

    os.makedirs(args.output_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(args.output_dir, f"benchmark_{stamp}.json")
    csv_path = os.path.join(args.output_dir, f"benchmark_{stamp}.csv")
    md_path = os.path.join(args.output_dir, f"benchmark_{stamp}.md")
    write_json(
        results, system_info, args, json_path,
        nested_comparisons=nested_comparisons,
    )
    write_csv(results, csv_path)
    plot_results(results, args.output_dir, stamp)

    extra_sections = []
    if nested_comparisons:
        extra_sections.append(
            "#### Nested CV Speedup (Closed-Form vs. Standard Outer-Loop)\n\n"
            + format_nested_cv_markdown_table(nested_comparisons)
        )
    if args.compare_json and len(args.compare_json) == 1:
        with open(args.compare_json[0]) as f:
            base_payload = json.load(f)
        new_payload = _build_json_payload(
            results, system_info, args, nested_comparisons=nested_comparisons)
        base_lbl = (
            base_payload.get("system_info", {}).get("git_sha")
            or os.path.basename(args.compare_json[0])
        )
        new_lbl = system_info.get("git_sha", "Current")
        extra_sections.append(
            f"#### Speedup vs. `{base_lbl}`\n\n"
            + format_comparison_markdown_table(
                base_payload, new_payload,
                base_label=base_lbl, new_label=new_lbl,
            )
        )

    print_summary_table(
        results,
        system_info=system_info,
        params=_build_json_payload(
            results, system_info, args, nested_comparisons=nested_comparisons
        )["parameters"],
        md_path=md_path,
        extra_sections=extra_sections,
    )

    print("Done.")


if __name__ == "__main__":
    main()
