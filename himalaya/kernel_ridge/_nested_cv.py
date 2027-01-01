import numbers
import os
import warnings
from functools import partial

import numpy as np
from sklearn.model_selection import check_cv as check_cv_sklearn

from ..backend import get_backend
from ..backend._utils import _array_itemsize, _dtype_to_str
from ..progress_bar import bar
from ..scoring import l2_neg_loss, r2_score, r2_score_split
from ..validation import check_random_state
from ._random_search import (
    _AUTO_CHOLESKY_MIN_SAMPLES,
    _CAUCHY_SVD_COST_RATIO,
    _CAUCHY_SVD_MIN_ALPHAS,
    _CAUCHY_SVD_MIN_RANK,
    _CAUCHY_SVD_SKINNY_GEMM_WEIGHT,
    _CPU_MAX_OPERATOR_BYTES,
    _GPU_MAX_OPERATOR_BYTES,
    _NEUMANN_THRESHOLD_FACTOR,
    _PSD_ROUNDOFF_EPS_FACTOR,
    _UNDERREGULARIZED_SCORE,
    generate_dirichlet_samples,
)
from ._solvers import (
    _default_gpu_refit_batch,
    _demean_finite_columns,
    _eigh_from_svd,
    _make_cholesky_workspace,
    _safe_frobenius_norm,
)

# Condition-number threshold above which float32 M = alpha * (K + alpha * I)^-1
# loses top-eigenspace weights underneath float32 GEMM roundoff. Alphas above
# this condition number promote M formation and (m, m) Schur solves to float64.
_FLOAT32_STABILIZE_KAPPA = 1e6

# Direct Cholesky inversion (K + alpha * I)^-1 accumulates O(kappa * eps32)
# forward error without an orthogonal basis U, so float32 Cholesky switches to
# float64 at a tighter Frobenius-norm ratio threshold.
_FLOAT32_CHOLESKY_STABILIZE_KAPPA = 1e4

# Condition-number threshold above which forming M = alpha * (K + alpha * I)^-1
# and inverting M_SS loses accuracy even in float64 (e.g. rank-deficient
# kernels at very small alpha). Such alphas fall back to direct float64 solves
# on each shared training pair.
_FLOAT64_DIRECT_SOLVE_KAPPA = 1e8

# Maximum number of non-asymptotic positive alphas for which
# diagonalize_method="auto" prefers Cholesky over eigh on CUDA GPUs (kept below
# _CAUCHY_SVD_MIN_ALPHAS = 8 so Cauchy-SVD alpha compression is never bypassed).
_AUTO_CHOLESKY_NESTED_CUDA_MAX_SOLVES = 5

# Working-memory targets and hard pair-buffer caps for batched Schur tiles.
_NESTED_CPU_PAIR_WORK_BYTES = 64 * 1024 ** 2
_NESTED_CPU_MAX_PAIR_BYTES = 64 * 1024 ** 2
_NESTED_GPU_PAIR_WORK_BYTES = 256 * 1024 ** 2
_NESTED_DEFAULT_TILE = 1024
_NESTED_MIN_TILE = 64


def _is_work_on_cpu(arr, backend_name):
    """Return True when work tensor ``arr`` resides in CPU memory."""
    if backend_name == "numpy":
        return True
    if backend_name == "cupy":
        return not hasattr(arr, "__cuda_array_interface__")
    dev = getattr(arr, "device", None)
    return dev is None or getattr(dev, "type", dev) == "cpu"


def _check_nested_cv_splits(cv, Y, groups=None):
    """Validate and extract disjoint outer/inner folds for nested LORO CV.

    Closed-form and shared-pair nested cross-validation require ``V >= 3``
    mutually disjoint test folds ``F_0, ..., F_{V-1}`` such that for each outer
    fold ``i``, its training set is ``{0, ..., n_samples - 1} \\ F_i``.
    """
    n_samples = Y.shape[0]
    cv_obj = check_cv_sklearn(cv)
    if groups is not None:
        raw_splits = list(cv_obj.split(Y, Y, groups=groups))
    else:
        raw_splits = list(cv_obj.split(Y))

    n_splits = len(raw_splits)
    if n_splits < 3:
        raise ValueError(
            f"Nested cross-validation requires at least 3 folds, got "
            f"{n_splits}."
        )

    folds = []
    trains = []
    seen_test = np.zeros(n_samples, dtype=bool)
    all_idx_mask = np.zeros(n_samples, dtype=bool)

    for train, test in raw_splits:
        train_np = np.asarray(train, dtype=np.int64)
        test_np = np.asarray(test, dtype=np.int64)
        if train_np.ndim != 1 or test_np.ndim != 1:
            raise ValueError("CV split indices must be 1D integer arrays.")
        if len(test_np) == 0 or len(train_np) == 0:
            raise ValueError(
                "Empty train or test set. Check that `cv` is correctly "
                "defined."
            )
        if (train_np.min() < 0 or test_np.min() < 0
                or train_np.max() >= n_samples or test_np.max() >= n_samples):
            raise ValueError("Indices in cv exceed number of samples.")

        if len(train_np) + len(test_np) != n_samples:
            raise ValueError(
                "Nested cross-validation requires each outer training and "
                "test split to partition all samples (e.g. KFold, GroupKFold, "
                "LeaveOneGroupOut, or PredefinedSplit)."
            )
        all_idx_mask[:] = False
        all_idx_mask[train_np] = True
        if np.any(all_idx_mask[test_np]):
            raise ValueError(
                "Train and test indices overlap in `cv` split."
            )
        all_idx_mask[test_np] = True
        if not np.all(all_idx_mask):
            raise ValueError(
                "Nested cross-validation requires each split's train and test "
                "sets to cover all samples without duplicates."
            )
        if np.any(seen_test[test_np]):
            raise ValueError(
                "Nested cross-validation requires mutually disjoint outer "
                "test folds."
            )
        seen_test[test_np] = True
        folds.append(test_np)
        trains.append(train_np)

    return folds, trains


def _is_contiguous_range(idx_np):
    """Return slice if idx_np is a contiguous ascending range, else None."""
    if len(idx_np) == 0:
        return None
    start = int(idx_np[0])
    stop = start + len(idx_np)
    if int(idx_np[-1]) == stop - 1 and (
            len(idx_np) == 1 or bool(np.all(np.diff(idx_np) == 1))):
        return slice(start, stop)
    return None


def _build_fold_layout(folds, trains, n_samples, device, Y_in_cpu, backend):
    """Precompute index layout and optional zero-padded batched block map."""
    n_splits = len(folds)
    fold_sizes = np.array([len(f) for f in folds], dtype=np.int64)
    m_max = int(fold_sizes.max())
    n_active = int(fold_sizes.sum())
    perm_np = np.concatenate(folds)

    all_equal = bool(np.all(fold_sizes == m_max))
    is_identity_equal = bool(
        all_equal
        and n_active == n_samples
        and np.array_equal(perm_np, np.arange(n_samples))
    )
    use_padded_batch = bool(
        n_splits * m_max <= max(2 * n_samples, n_samples + 256)
    )

    folds_dev = []
    folds_y = []
    trains_dev = []
    for f_np, tr_np in zip(folds, trains):
        sl = _is_contiguous_range(f_np)
        if sl is not None:
            folds_dev.append(sl)
            folds_y.append(sl)
        else:
            f_dev = backend.to_gpu(f_np, device=device)
            folds_dev.append(f_dev)
            folds_y.append(f_np if Y_in_cpu else f_dev)

        tr_sl = _is_contiguous_range(tr_np)
        if tr_sl is not None:
            trains_dev.append(tr_sl)
        else:
            trains_dev.append(backend.to_gpu(tr_np, device=device))

    pairs_i_list = []
    pairs_j_list = []
    pair_counts = []
    for i in range(n_splits - 1):
        ki = n_splits - 1 - i
        pair_counts.append(ki)
        pairs_i_list.extend([i] * ki)
        pairs_j_list.extend(range(i + 1, n_splits))

    pairs_i_np = np.array(pairs_i_list, dtype=np.int64)
    pairs_j_np = np.array(pairs_j_list, dtype=np.int64)
    pair_offsets = np.concatenate([[0], np.cumsum(pair_counts)])
    n_pairs = len(pairs_i_np)

    layout = {
        "n_splits": n_splits,
        "n_samples": int(n_samples),
        "folds_np": folds,
        "trains_np": trains,
        "folds_dev": folds_dev,
        "folds_y": folds_y,
        "trains_dev": trains_dev,
        "fold_sizes": fold_sizes,
        "m_max": m_max,
        "n_active": n_active,
        "perm_np": perm_np,
        "all_equal": all_equal,
        "is_identity_equal": is_identity_equal,
        "use_padded_batch": use_padded_batch,
        "pairs_i_np": pairs_i_np,
        "pairs_j_np": pairs_j_np,
        "pair_offsets": pair_offsets,
        "n_pairs": n_pairs,
    }

    if use_padded_batch:
        n_pad_total = n_splits * m_max
        dst_chunks = [
            i * m_max + np.arange(int(sz), dtype=np.int64)
            for i, sz in enumerate(fold_sizes)
        ]
        dst_idx_np = np.concatenate(dst_chunks)
        pad_mask = np.ones(n_pad_total, dtype=bool)
        pad_mask[dst_idx_np] = False
        pad_diag_np = np.flatnonzero(pad_mask)

        layout["n_pad_total"] = n_pad_total
        layout["dst_idx_np"] = dst_idx_np
        layout["pad_diag_np"] = pad_diag_np
        layout["perm_dev"] = backend.to_gpu(perm_np, device=device)
        layout["dst_idx_dev"] = backend.to_gpu(dst_idx_np, device=device)
        layout["pad_diag_dev"] = (
            backend.to_gpu(pad_diag_np, device=device)
            if len(pad_diag_np) > 0 else None
        )
        layout["v_arange_dev"] = backend.to_gpu(
            np.arange(n_splits, dtype=np.int64), device=device)
        layout["pairs_i_dev"] = backend.to_gpu(pairs_i_np, device=device)
        layout["pairs_j_dev"] = backend.to_gpu(pairs_j_np, device=device)

    return layout


def _batched_spd_or_sym_inv(A, backend_name):
    """Invert a 2D or 3D batch of symmetric matrices on the active tensor type.

    Uses fast batched Cholesky inversion when positive definite and falls back
    to general LU matrix inversion for indefinite kernels (e.g. sigmoid).
    """
    if backend_name == "numpy":
        return np.linalg.inv(A)

    if backend_name in ("torch", "torch_cuda"):
        import torch
        L, info = torch.linalg.cholesky_ex(A, check_errors=False)
        if not bool(torch.any(info != 0)):
            return torch.cholesky_inverse(L)
        return torch.linalg.inv(A)

    if backend_name == "torch_mps":  # pragma: no cover
        import torch
        A_cpu = A.cpu()
        L, info = torch.linalg.cholesky_ex(A_cpu, check_errors=False)
        if not bool(torch.any(info != 0)):
            inv_cpu = torch.cholesky_inverse(L)
        else:
            inv_cpu = torch.linalg.inv(A_cpu)
        return inv_cpu.to(device=A.device)

    if backend_name == "cupy":  # pragma: no cover
        import cupy
        return cupy.linalg.inv(A)

    raise NotImplementedError(
        f"Unsupported backend {backend_name!r}.")  # pragma: no cover


def _to_float64_work(arr, backend):
    """Promote array to float64 working tensor (on CPU if backend is MPS)."""
    if backend.name == "numpy":
        return np.asarray(arr, dtype=np.float64)
    if backend.name in ("torch", "torch_cuda"):
        import torch
        return arr.to(dtype=torch.float64)
    if backend.name == "torch_mps":  # pragma: no cover
        import torch
        return arr.cpu().to(dtype=torch.float64)
    if backend.name == "cupy":  # pragma: no cover
        import cupy
        return arr.astype(cupy.float64, copy=False)
    raise NotImplementedError(
        f"Unsupported backend {backend.name!r}.")  # pragma: no cover


def _work_matmul(A, B, backend_name, out=None):
    """Execute matmul on native or float64-promoted work tensors."""
    if backend_name == "numpy":
        return np.matmul(A, B, out=out)
    if backend_name in ("torch", "torch_cuda", "torch_mps"):
        import torch
        if out is not None:
            return torch.matmul(A, B, out=out)
        return torch.matmul(A, B)
    if backend_name == "cupy":  # pragma: no cover
        import cupy
        return cupy.matmul(A, B, out=out)
    raise NotImplementedError(
        f"Unsupported backend {backend_name!r}.")  # pragma: no cover


def _ascontiguous_work(A, backend_name):
    """Return contiguous view/copy of work tensor A."""
    if backend_name == "numpy":
        return np.ascontiguousarray(A)
    if backend_name in ("torch", "torch_cuda", "torch_mps"):
        return A.contiguous()
    if backend_name == "cupy":  # pragma: no cover
        import cupy
        return cupy.ascontiguousarray(A)
    return A  # pragma: no cover


def _empty_work_like(ref, shape, backend_name):
    """Allocate uninitialized scratch tensor matching ref's device and dtype."""
    if backend_name == "numpy":
        return np.empty(shape, dtype=ref.dtype)
    if backend_name in ("torch", "torch_cuda", "torch_mps"):
        import torch
        return torch.empty(shape, dtype=ref.dtype, device=ref.device)
    if backend_name == "cupy":  # pragma: no cover
        import cupy
        return cupy.empty(shape, dtype=ref.dtype)
    raise NotImplementedError(
        f"Unsupported backend {backend_name!r}.")  # pragma: no cover


def _zeros_work_like(ref, shape, backend_name):
    """Allocate zeroed scratch tensor matching ref's device and dtype."""
    if backend_name == "numpy":
        return np.zeros(shape, dtype=ref.dtype)
    if backend_name in ("torch", "torch_cuda", "torch_mps"):
        import torch
        return torch.zeros(shape, dtype=ref.dtype, device=ref.device)
    if backend_name == "cupy":  # pragma: no cover
        import cupy
        return cupy.zeros(shape, dtype=ref.dtype)
    raise NotImplementedError(
        f"Unsupported backend {backend_name!r}.")  # pragma: no cover


def _build_u_pad(U, layout, backend_name):
    """Build fold-ordered (and optionally zero-padded) eigenvector matrix."""
    if layout["is_identity_equal"]:
        return U
    n_samples = U.shape[1]
    on_cpu = _is_work_on_cpu(U, backend_name)
    if layout["all_equal"] and layout["n_active"] == n_samples:
        perm_idx = layout["perm_np"] if on_cpu else layout["perm_dev"]
        return _ascontiguous_work(U[perm_idx], backend_name)

    U_pad = _zeros_work_like(
        U, (layout["n_pad_total"], n_samples), backend_name)
    perm_idx = layout["perm_np"] if on_cpu else layout["perm_dev"]
    dst_idx = layout["dst_idx_np"] if on_cpu else layout["dst_idx_dev"]
    U_pad[dst_idx] = U[perm_idx]
    return U_pad


def _center_kernel_for_intercept(K_raw, dtype, device, backend):
    """Center kernel ``K_raw`` in float64 for unpenalized intercept fitting."""
    K_64 = _to_float64_work(K_raw, backend)
    r_64 = K_64.mean(1)
    r_bar_64 = r_64.mean()
    r_c_64 = r_64 - r_bar_64
    K_c_64 = K_64 - r_64[:, None] - r_64[None, :] + r_bar_64
    K_c_64 = 0.5 * (K_c_64 + K_c_64.T)
    K_c = backend.asarray(K_c_64, dtype=dtype, device=device)
    r_c = backend.asarray(r_c_64, dtype=dtype, device=device)
    return K_c, r_c, r_c_64


def _eigh_work_64(A_64, backend_name, eps=None, filter_nullspace=False):
    """Eigendecompose symmetric float64 work matrix and clip PSD roundoff."""
    if backend_name == "numpy":
        ev_64, V_64 = np.linalg.eigh(A_64)
        ev_np = np.asarray(ev_64, dtype=np.float64)
    elif backend_name in ("torch", "torch_cuda", "torch_mps"):
        import torch
        ev_64, V_64 = torch.linalg.eigh(A_64)
        ev_np = ev_64.detach().cpu().numpy().astype(np.float64, copy=False)
    elif backend_name == "cupy":  # pragma: no cover
        import cupy
        ev_64, V_64 = cupy.linalg.eigh(A_64)
        ev_np = cupy.asnumpy(ev_64).astype(np.float64, copy=False)
    else:  # pragma: no cover
        raise NotImplementedError(f"Unsupported backend {backend_name!r}.")

    eff_eps = float(np.finfo(np.float64).eps) if eps is None else float(eps)
    max_ev = float(np.max(np.abs(ev_np))) if len(ev_np) > 0 else 0.0
    min_ev_before_clip = float(ev_np[0]) if len(ev_np) > 0 else 0.0
    min_ev_raw = min_ev_before_clip
    psd_tol = _PSD_ROUNDOFF_EPS_FACTOR * eff_eps * max_ev
    if min_ev_raw < 0.0 and min_ev_raw >= -psd_tol:
        if backend_name == "numpy":
            ev_64 = np.clip(ev_64, 0.0, None)
        elif backend_name in ("torch", "torch_cuda", "torch_mps"):
            ev_64 = ev_64.clamp_min(0.0)
        else:  # pragma: no cover
            import cupy
            ev_64 = cupy.clip(ev_64, 0.0, None)
        min_ev_raw = 0.0
    if filter_nullspace:
        ev_64, V_64 = _filter_direct_eigh_64(
            ev_64, min_ev_raw, V_64, backend_name,
            min_ev_before_clip=min_ev_before_clip)
    return ev_64, min_ev_raw, V_64


def _filter_direct_eigh_64(
        ev_64, min_ev_raw, V_64, backend_name, min_ev_before_clip=0.0):
    """Drop float64 numerical-nullspace modes from PSD fold eigensystems."""
    if min_ev_raw < 0.0 or len(ev_64) == 0:
        return ev_64, V_64
    if backend_name == "numpy":
        max_ev = float(ev_64[-1])
    elif backend_name in ("torch", "torch_cuda", "torch_mps"):
        max_ev = float(ev_64[-1].item())
    else:  # pragma: no cover
        max_ev = float(ev_64[-1].get())
    max_ev = max(max_ev, 0.0)
    eps64 = float(np.finfo(np.float64).eps)
    psd_tol_64 = _PSD_ROUNDOFF_EPS_FACTOR * eps64 * max_ev
    neg_floor = (
        abs(min(float(min_ev_before_clip), 0.0))
        if float(min_ev_before_clip) >= -psd_tol_64 else 0.0
    )
    null_tol = max(2.0 * neg_floor, 8.0 * eps64 * max_ev)
    keep = ev_64 > null_tol
    return ev_64[keep], V_64[:, keep]


class _CholeskyFallback(Exception):
    """Internal signal to fall back from streamed Cholesky to eigh."""


def _diagonalize_kernel(K, diagonalize_method, eps, backend):
    """Diagonalize full kernel K and certify PSD roundoff vs indefiniteness."""
    if diagonalize_method == "svd":
        ev, U = _eigh_from_svd(K)
    else:
        ev, U = backend.eigh(K)

    ev_np = np.asarray(backend.to_numpy(ev), dtype=np.float64)
    max_ev = float(np.max(np.abs(ev_np))) if len(ev_np) > 0 else 0.0
    min_ev = float(ev_np[0]) if len(ev_np) > 0 else 0.0
    psd_tol = _PSD_ROUNDOFF_EPS_FACTOR * eps * max_ev

    too_small_thresh = None
    if min_ev < 0.0:
        if min_ev >= -psd_tol:
            ev = backend.clip(ev, 0, None)
            ev_np = np.clip(ev_np, 0.0, None)
        else:
            too_small_thresh = -2.0 * min_ev

    return ev, ev_np, U, too_small_thresh


def _should_try_cholesky_nested(
        diagonalize_method, alphas_positive, active_alphas_np, s_K,
        n_samples, is_float32, backend_name):
    """Decide whether to attempt Cholesky instead of eigendecomposition."""
    if not alphas_positive or diagonalize_method in ("eigh", "svd"):
        return False
    if diagonalize_method == "cholesky":
        return True
    n_active = len(active_alphas_np)
    if n_active > 0 and s_K > 0.0:
        min_a = float(np.min(active_alphas_np))
        if (s_K + min_a) / min_a > _FLOAT64_DIRECT_SOLVE_KAPPA:
            return False
    # diagonalize_method == "auto": on CUDA with n >= 128 and fewer active
    # alphas than Cauchy-SVD compression (_CAUCHY_SVD_MIN_ALPHAS = 8),
    # Cholesky avoids GPU syevd overhead without losing alpha compression.
    if (backend_name not in ("torch_cuda", "cupy")
            or n_samples < _AUTO_CHOLESKY_MIN_SAMPLES):
        return False
    if n_active > _AUTO_CHOLESKY_NESTED_CUDA_MAX_SOLVES:
        return False
    if is_float32 and n_active > 0 and s_K > 0.0:
        min_a = float(np.min(active_alphas_np))
        if (s_K + min_a) / min_a > _FLOAT32_CHOLESKY_STABILIZE_KAPPA:
            return False
    return True


def _check_cholesky_psd_64(K_64, shift, backend_name):
    """Check whether ``K_64 + shift * I`` is SPD in float64."""
    n = K_64.shape[0]
    if backend_name == "numpy":
        import scipy.linalg as scipy_linalg
        A = K_64.copy()
        if shift != 0.0:
            A.ravel()[::n + 1] += float(shift)
        try:
            scipy_linalg.cho_factor(
                A, lower=True, overwrite_a=True, check_finite=False)
            return True
        except scipy_linalg.LinAlgError:
            return False
    if backend_name in ("torch", "torch_cuda", "torch_mps"):
        import torch
        A = K_64.clone()
        if shift != 0.0:
            A.diagonal().add_(float(shift))
        _, info = torch.linalg.cholesky_ex(A, check_errors=False)
        return int(info.item()) == 0
    if backend_name == "cupy":  # pragma: no cover
        import cupy
        import cupyx
        A = K_64.copy()
        if shift != 0.0:
            A.ravel()[::n + 1] += float(shift)
        try:
            with cupyx.errstate(linalg="raise"):
                L = cupy.linalg.cholesky(A)
        except cupy.linalg.LinAlgError:
            return False
        return bool(cupy.all(cupy.isfinite(L)))
    raise NotImplementedError(
        f"Unsupported backend {backend_name!r}.")  # pragma: no cover


def _solve_cholesky_M_64(K_64, alpha_f, backend_name):
    """Compute ``M = alpha * (K_64 + alpha * I)^-1`` in float64 via Cholesky."""
    n = K_64.shape[0]
    alpha_f = float(alpha_f)
    if backend_name == "numpy":
        import scipy.linalg as scipy_linalg
        A = K_64.copy()
        A.ravel()[::n + 1] += alpha_f
        try:
            c_and_lower = scipy_linalg.cho_factor(
                A, lower=True, overwrite_a=True, check_finite=False)
        except scipy_linalg.LinAlgError:
            return None
        eye64 = np.eye(n, dtype=np.float64) * alpha_f
        M_64 = scipy_linalg.cho_solve(c_and_lower, eye64, check_finite=False)
        return 0.5 * (M_64 + M_64.T)
    if backend_name in ("torch", "torch_cuda", "torch_mps"):
        import torch
        A = K_64.clone()
        A.diagonal().add_(alpha_f)
        L, info = torch.linalg.cholesky_ex(A, check_errors=False)
        if int(info.item()) != 0:
            return None
        M_64 = torch.cholesky_inverse(L).mul_(alpha_f)
        return 0.5 * (M_64 + M_64.T)
    if backend_name == "cupy":  # pragma: no cover
        import cupy
        import cupyx
        import cupyx.scipy.linalg as cupy_scipy_linalg
        A = K_64.copy()
        A.ravel()[::n + 1] += alpha_f
        try:
            with cupyx.errstate(linalg="raise"):
                L = cupy.linalg.cholesky(A)
        except cupy.linalg.LinAlgError:
            return None
        if not bool(cupy.all(cupy.isfinite(L))):
            return None
        L = cupy.asfortranarray(L)
        eye64 = cupy.eye(n, dtype=cupy.float64) * alpha_f
        tmp = cupy_scipy_linalg.solve_triangular(
            L, eye64, lower=True, check_finite=False)
        M_64 = cupy_scipy_linalg.solve_triangular(
            L, tmp, lower=True, trans="T", check_finite=False)
        return 0.5 * (M_64 + M_64.T)
    raise NotImplementedError(
        f"Unsupported backend {backend_name!r}.")  # pragma: no cover


def _center_M_matrix(M_mat):
    """Apply double centering ``P M P`` to annihilate the constant mode."""
    r_m = M_mat.mean(1)
    M_c = M_mat - r_m[:, None] - r_m[None, :] + r_m.mean()
    return 0.5 * (M_c + M_c.T)


def _build_cholesky_M_dict(
        K, unique_active_alphas_np, s_K, is_float32, dtype, device, backend,
        center_M=False, check_psd=True, K_64_cached=None, ws_cached=None,
        eye_n_cached=None, already_gauged=False):
    """Build ``{alpha_f: (M_mat, is_f64)}`` via Cholesky, or None if not SPD.

    Promotes ill-conditioned ``float32`` shifts (``(s_K + alpha) / alpha >
    _FLOAT32_CHOLESKY_STABILIZE_KAPPA``) to ``float64`` Cholesky so direct
    matrix inversion matches the ``float64`` stabilization accuracy of
    ``"eigh"``.
    """
    if len(unique_active_alphas_np) == 0:
        return {}

    n_samples = K.shape[0]
    gauge = (
        (float(s_K) / float(n_samples))
        if (center_M and not already_gauged and s_K > 0.0)
        else 0.0
    )
    K_g = K + gauge if gauge != 0.0 else K
    min_a = float(np.min(unique_active_alphas_np))
    need_cond_64 = bool(
        s_K > 0.0
        and (s_K + min_a) / min_a > _FLOAT64_DIRECT_SOLVE_KAPPA
    )
    any_f64 = bool(
        is_float32
        and s_K > 0.0
        and (s_K + min_a) / min_a > _FLOAT32_CHOLESKY_STABILIZE_KAPPA
    )
    K_64 = (
        K_64_cached if K_64_cached is not None
        else (_to_float64_work(K_g, backend)
              if (any_f64 or (check_psd and need_cond_64)) else None)
    )
    ws = ws_cached

    if check_psd:
        if need_cond_64:
            cond_shift = min_a - (s_K + min_a) / _FLOAT64_DIRECT_SOLVE_KAPPA
            if not _check_cholesky_psd_64(K_64, cond_shift, backend.name):
                return None
        elif any_f64:
            if not _check_cholesky_psd_64(K_64, 0.5 * min_a, backend.name):
                return None
        else:
            if ws is None:
                ws = _make_cholesky_workspace(K_g, backend)
            if ws is None or not ws["check_psd"](K_g, 0.5 * min_a):
                return None

    eye_n = eye_n_cached
    out = {}
    for alpha_val in unique_active_alphas_np:
        alpha_f = float(alpha_val)
        use_f64 = bool(
            is_float32
            and s_K > 0.0
            and (s_K + alpha_f) / alpha_f > _FLOAT32_CHOLESKY_STABILIZE_KAPPA
        )
        if use_f64:
            if K_64 is None:
                K_64 = _to_float64_work(K_g, backend)
            M_64 = _solve_cholesky_M_64(K_64, alpha_f, backend.name)
            if M_64 is None:  # pragma: no cover
                return None
            if center_M:
                M_64 = _center_M_matrix(M_64)
            out[alpha_f] = (M_64, True)
        else:
            if ws is None:
                ws = _make_cholesky_workspace(K_g, backend)
                if ws is None:  # pragma: no cover
                    return None
            if eye_n is None:
                eye_n = backend.to_gpu(
                    backend.eye(n_samples, dtype=dtype), device=device)
            ws["reset"]()
            ws["factor"](K_g, alpha_f)
            if not ws["succeeded"]():
                return None
            M_a = ws["solve"](eye_n * alpha_f)
            M_a = 0.5 * (M_a + M_a.T)
            if center_M:
                M_a = _center_M_matrix(M_a)
            out[alpha_f] = (M_a, False)

    return out


def _try_compress_residual_filters(d_mat_64, u_norms_64, n_alphas_sub, rank,
                                   tau, ref_tensor, backend):
    """Compress D[a, r] = alpha_a / (alpha_a + ev_r) via Cauchy-SVD."""
    if n_alphas_sub < _CAUCHY_SVD_MIN_ALPHAS or rank < _CAUCHY_SVD_MIN_RANK:
        return None
    WC = d_mat_64 * u_norms_64[None, :]
    if not np.all(np.isfinite(WC)):
        return None
    r_norms = np.linalg.norm(WC, axis=1, keepdims=True)
    if r_norms.max() == 0.0:
        return None
    r_safe = np.where(r_norms > 0.0, r_norms, 1.0)
    try:
        Uw, sw, Vtw = np.linalg.svd(WC / r_safe, full_matrices=False)
    except np.linalg.LinAlgError:
        return None

    k = int((sw > tau * sw[0]).sum())
    skinny_cost = k * (rank + _CAUCHY_SVD_SKINNY_GEMM_WEIGHT * n_alphas_sub)
    if k == 0 or skinny_cost >= _CAUCHY_SVD_COST_RATIO * n_alphas_sub * rank:
        return None

    u_safe = np.where(u_norms_64 > 0.0, u_norms_64, 1.0)
    L_np = r_norms * (Uw[:, :k] * sw[:k])
    B_np = Vtw[:k, :] / u_safe[None, :]
    L_op = backend.asarray_like(L_np, ref_tensor)
    B_op = backend.asarray_like(B_np, ref_tensor)
    return L_op, B_op, k


def _build_schur_spec_from_M_pad(M_pad, layout, backend_name):
    """Precompute 2x2 block-Schur inverse operators from M_pad."""
    V = layout["n_splits"]
    m = layout["m_max"]
    on_cpu = _is_work_on_cpu(M_pad, backend_name)

    pad_diag = (
        layout["pad_diag_np"] if on_cpu else layout["pad_diag_dev"]
    )
    if len(layout["pad_diag_np"]) > 0:
        M_pad[pad_diag, pad_diag] = 1.0

    if backend_name in ("torch", "torch_cuda", "torch_mps"):
        M_blk = M_pad.reshape(V, m, V, m).permute(0, 2, 1, 3)
    else:
        M_blk = np.transpose(
            M_pad.reshape(V, m, V, m), (0, 2, 1, 3)
        ) if backend_name == "numpy" else M_pad.reshape(
            V, m, V, m).transpose(0, 2, 1, 3)

    v_idx = np.arange(V, dtype=np.int64) if on_cpu else layout["v_arange_dev"]
    pi_idx = layout["pairs_i_np"] if on_cpu else layout["pairs_i_dev"]
    pj_idx = layout["pairs_j_np"] if on_cpu else layout["pairs_j_dev"]

    M_ii = _ascontiguous_work(M_blk[v_idx, v_idx], backend_name)
    M_ii_inv = _batched_spd_or_sym_inv(M_ii, backend_name)

    M_ji = _ascontiguous_work(M_blk[pj_idx, pi_idx], backend_name)
    if backend_name in ("torch", "torch_cuda", "torch_mps"):
        M_ij = M_ji.transpose(-1, -2)
    else:
        M_ij = M_ji.transpose(0, 2, 1)

    A_all = _work_matmul(M_ii_inv[pi_idx], M_ij, backend_name)
    S_all = M_ii[pj_idx] - _work_matmul(M_ji, A_all, backend_name)
    S_inv_all = _batched_spd_or_sym_inv(S_all, backend_name)

    M_below_list = [
        _ascontiguous_work(
            M_pad[(i + 1) * m:V * m, i * m:(i + 1) * m], backend_name)
        for i in range(V - 1)
    ]
    return M_ii_inv, M_below_list, S_inv_all, A_all


def _build_unpadded_pair_specs(M_full, layout, backend_name):
    """Fallback pair inverses for highly unbalanced fold sizes."""
    V = layout["n_splits"]
    folds_np = layout["folds_np"]
    on_cpu = _is_work_on_cpu(M_full, backend_name)
    folds_idx = folds_np if on_cpu else layout["folds_dev"]

    M_ii_inv_list = []
    for i in range(V):
        fi = folds_idx[i]
        M_ii = M_full[fi, fi] if isinstance(fi, slice) else M_full[fi][:, fi]
        M_ii_inv_list.append(_batched_spd_or_sym_inv(M_ii, backend_name))

    pair_specs = []
    for i in range(V - 1):
        fi = folds_idx[i]
        for j in range(i + 1, V):
            fj = folds_idx[j]
            if isinstance(fj, slice) and isinstance(fi, slice):
                M_ji = M_full[fj, fi]
            elif isinstance(fj, slice):
                M_ji = M_full[fj][:, fi]
            elif isinstance(fi, slice):
                M_ji = M_full[fj, fi]
            else:
                M_ji = M_full[fj][:, fi]
            M_ji = _ascontiguous_work(M_ji, backend_name)
            M_ij = M_ji.T
            M_jj = (
                M_full[fj, fj] if isinstance(fj, slice) else M_full[fj][:, fj]
            )
            A_ij = _work_matmul(M_ii_inv_list[i], M_ij, backend_name)
            S_ji = M_jj - _work_matmul(M_ji, A_ij, backend_name)
            S_inv = _batched_spd_or_sym_inv(S_ji, backend_name)
            pair_specs.append((i, j, M_ji, S_inv, A_ij))
    return M_ii_inv_list, pair_specs


def _compute_nested_tile_size(n_targets, n_targets_batch, n_pairs, m_max,
                              max_e_rows, itemsize, on_gpu, n_splits=0,
                              conservative=False, n_alphas=1,
                              has_stab64=False):
    """Choose cache/VRAM-friendly target tile width capped by byte budget."""
    max_batch = min(n_targets, n_targets_batch)
    itemsize = max(1, int(itemsize))
    item_work = max(itemsize, 8) if has_stab64 else itemsize
    pair_work = (
        _NESTED_GPU_PAIR_WORK_BYTES if on_gpu else _NESTED_CPU_PAIR_WORK_BYTES
    )
    max_pair_bytes = (
        _NESTED_GPU_PAIR_WORK_BYTES if on_gpu else _NESTED_CPU_MAX_PAIR_BYTES
    )
    max_op = _GPU_MAX_OPERATOR_BYTES if on_gpu else _CPU_MAX_OPERATOR_BYTES

    # Scratch buffers: T_buf, Rj_buf, Ri_buf of shape (n_pairs, m_max, w) plus
    # R_single_buf of shape (V, m_max, w), and inner_scores_tile when
    # conservative=True.
    rows_scratch = max(1, (3 * int(n_pairs) + int(n_splits)) * int(m_max))
    if conservative:
        rows_scratch += (
            int(n_splits) * max(1, int(n_splits) - 1) * max(1, int(n_alphas))
        )
    by_pair_cap = max(1, (max_pair_bytes // item_work) // rows_scratch)
    by_pair_cache = max(1, (pair_work // item_work) // rows_scratch)
    by_e_cap = max(1, (max_op // itemsize) // max(1, int(max_e_rows)))
    hard_cap = min(max_batch, by_pair_cap, by_e_cap)
    ideal = min(_NESTED_DEFAULT_TILE, hard_cap)
    width = max(min(ideal, by_pair_cache), min(_NESTED_MIN_TILE, hard_cap))
    if not on_gpu and max_batch >= _NESTED_DEFAULT_TILE:
        # Widen for multi-threaded BLAS only within the fixed pair byte cap.
        width = max(width, min(_NESTED_DEFAULT_TILE, hard_cap))
    return min(hard_cap, width)


def _accumulate_pair_scores(
        Rj_buf, Ri_buf, T_Y_folds, a_out_idx, col_slice, layout, is_l2, is_r2,
        conservative, score_func, l2_scale_j, l2_scale_i, r2_inv_var_j,
        r2_inv_var_i, r2_mask_j, r2_mask_i, scores_mean_acc, inner_scores_tile,
        inner_pos_j_for_i, inner_pos_i_for_j, device, backend,
        fit_intercept=False, y_tot_sum=None, f_sums=None):
    """Convert pair residuals Rj^{(-ij)}, Ri^{(-ij)} into inner CV scores."""
    V = layout["n_splits"]
    pair_offsets = layout["pair_offsets"]
    fold_sizes = layout["fold_sizes"]
    n_samples_tot = int(layout["n_samples"])

    if not (is_l2 or is_r2):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            for p_idx in range(layout["n_pairs"]):
                i = int(layout["pairs_i_np"][p_idx])
                j = int(layout["pairs_j_np"][p_idx])
                ni = int(fold_sizes[i])
                nj = int(fold_sizes[j])
                Yj = T_Y_folds[j]
                Yi = T_Y_folds[i]
                Rj_sub = backend.asarray(
                    Rj_buf[p_idx, :nj], dtype=Yj.dtype, device=device)
                Ri_sub = backend.asarray(
                    Ri_buf[p_idx, :ni], dtype=Yi.dtype, device=device)
                if fit_intercept and y_tot_sum is not None and f_sums is not None:
                    n_tr_p = float(n_samples_tot - ni - nj)
                    mean_tr = (y_tot_sum - f_sums[i] - f_sums[j]) / n_tr_p
                    Yj_eval = Yj - mean_tr[None, :]
                    Yi_eval = Yi - mean_tr[None, :]
                else:
                    Yj_eval = Yj
                    Yi_eval = Yi
                sc_j = score_func(Yj_eval, Yj_eval - Rj_sub)
                sc_i = score_func(Yi_eval, Yi_eval - Ri_sub)
                if conservative:
                    inner_scores_tile[
                        i, inner_pos_j_for_i[p_idx], a_out_idx] = sc_j
                    inner_scores_tile[
                        j, inner_pos_i_for_j[p_idx], a_out_idx] = sc_i
                else:
                    scores_mean_acc[i, a_out_idx, col_slice] += (
                        sc_j / (V - 1))
                    scores_mean_acc[j, a_out_idx, col_slice] += (
                        sc_i / (V - 1))
        return

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sse_j = (Rj_buf * Rj_buf).sum(1)
        sse_i = (Ri_buf * Ri_buf).sum(1)
        tot = sse_j.sum() + sse_i.sum()

    if hasattr(tot, "item"):
        tot_val = float(tot.item())
    else:
        tot_val = float(tot)

    if not np.isfinite(tot_val):
        # Overflow/NaN fallback through score_func's _check_finite handling.
        _accumulate_pair_scores(
            Rj_buf=Rj_buf, Ri_buf=Ri_buf, T_Y_folds=T_Y_folds,
            a_out_idx=a_out_idx, col_slice=col_slice, layout=layout,
            is_l2=False, is_r2=False, conservative=conservative,
            score_func=score_func, l2_scale_j=None, l2_scale_i=None,
            r2_inv_var_j=None, r2_inv_var_i=None, r2_mask_j=None,
            r2_mask_i=None, scores_mean_acc=scores_mean_acc,
            inner_scores_tile=inner_scores_tile,
            inner_pos_j_for_i=inner_pos_j_for_i,
            inner_pos_i_for_j=inner_pos_i_for_j,
            device=device, backend=backend,
            fit_intercept=fit_intercept, y_tot_sum=y_tot_sum, f_sums=f_sums)
        return

    sse_j_dev = backend.asarray(
        sse_j, dtype=scores_mean_acc.dtype, device=device)
    sse_i_dev = backend.asarray(
        sse_i, dtype=scores_mean_acc.dtype, device=device)

    if is_l2:
        if conservative:
            sc_j_all = sse_j_dev * (l2_scale_j * (V - 1))
            sc_i_all = sse_i_dev * (l2_scale_i * (V - 1))
        else:
            sc_j_all = sse_j_dev * l2_scale_j
            sc_i_all = sse_i_dev * l2_scale_i
    else:
        inv_vm1 = 1.0 if conservative else (1.0 / (V - 1))
        sc_j_all = ((1.0 - sse_j_dev * r2_inv_var_j)
                    * r2_mask_j * inv_vm1)
        sc_i_all = ((1.0 - sse_i_dev * r2_inv_var_i)
                    * r2_mask_i * inv_vm1)

    if conservative:
        for p_idx in range(layout["n_pairs"]):
            i = int(layout["pairs_i_np"][p_idx])
            j = int(layout["pairs_j_np"][p_idx])
            inner_scores_tile[
                i, inner_pos_j_for_i[p_idx], a_out_idx] = sc_j_all[p_idx]
            inner_scores_tile[
                j, inner_pos_i_for_j[p_idx], a_out_idx] = sc_i_all[p_idx]
    else:
        for i in range(V - 1):
            p0 = int(pair_offsets[i])
            p1 = int(pair_offsets[i + 1])
            scores_mean_acc[i, a_out_idx, col_slice] += sc_j_all[p0:p1].sum(0)
            scores_mean_acc[i + 1:, a_out_idx, col_slice] += sc_i_all[p0:p1]


def _compute_direct_pair_eigensystem(
        K_raw_64, on_cpu_64, dev_64, all_idx_np, f_i, f_j, ni, fit_intercept,
        backend, eps):
    """Build float64 training eigensystem for one held-out fold pair (i, j)."""
    te_np = np.concatenate([f_i, f_j])
    tr_np = np.setdiff1d(all_idx_np, te_np, assume_unique=True)
    tr_idx = tr_np if on_cpu_64 else backend.to_gpu(tr_np, device=dev_64)
    te_idx = te_np if on_cpu_64 else backend.to_gpu(te_np, device=dev_64)
    K_tt = K_raw_64[tr_idx][:, tr_idx]
    K_st = K_raw_64[te_idx][:, tr_idx]
    if fit_intercept:
        r_tr = K_tt.mean(0)
        r_all = r_tr.mean()
        K_tt = K_tt - r_tr[:, None] - r_tr[None, :] + r_all
        K_tt = 0.5 * (K_tt + K_tt.T)
        K_st = K_st - K_st.mean(1)[:, None] - r_tr[None, :] + r_all
    ev_tt, min_ev_raw, V_tt = _eigh_work_64(
        K_tt, backend.name, eps=eps, filter_nullspace=True)
    if fit_intercept:
        V_tt = V_tt - V_tt.mean(0)[None, :]
    C_st = _work_matmul(K_st, V_tt, backend.name)
    return (tr_idx, te_idx, ni, ev_tt, min_ev_raw, V_tt, C_st)


def _prepare_direct_pair_cache(K_raw, layout, fit_intercept, backend, eps=None):
    """Precompute float64 pair eigensystems when pair operators fit in memory."""
    n_samples = K_raw.shape[0]
    if (layout["n_pairs"] * (n_samples ** 2) * 8
            > _CPU_MAX_OPERATOR_BYTES):
        return None
    folds_np = layout["folds_np"]
    fold_sizes = layout["fold_sizes"]
    pairs_i_np = layout["pairs_i_np"]
    pairs_j_np = layout["pairs_j_np"]
    K_raw_64 = _to_float64_work(K_raw, backend)
    on_cpu_64 = _is_work_on_cpu(K_raw_64, backend.name)
    dev_64 = getattr(K_raw_64, "device", None)
    all_idx_np = np.arange(n_samples, dtype=np.int64)
    return [
        _compute_direct_pair_eigensystem(
            K_raw_64, on_cpu_64, dev_64, all_idx_np,
            folds_np[int(pairs_i_np[p_idx])],
            folds_np[int(pairs_j_np[p_idx])],
            int(fold_sizes[int(pairs_i_np[p_idx])]),
            fit_intercept, backend, eps,
        )
        for p_idx in range(layout["n_pairs"])
    ]


def _score_direct_fold_alphas(
        K_raw, direct_indices, alphas_np, Y, layout, fit_intercept, is_l2,
        is_r2, conservative, score_func, scores_mean_acc, t_tile,
        inner_pos_j_for_i, inner_pos_i_for_j, col_range_start, col_range_stop,
        n_targets_batch, Y_in_cpu, device, backend, eps=None, pair_cache=None):
    """Score ultra-ill-conditioned alphas via direct float64 pair solves."""
    if len(direct_indices) == 0:
        return
    V = layout["n_splits"]
    n_samples = K_raw.shape[0]
    folds_np = layout["folds_np"]
    fold_sizes = layout["fold_sizes"]
    pairs_i_np = layout["pairs_i_np"]
    pairs_j_np = layout["pairs_j_np"]
    K_raw_64 = _to_float64_work(K_raw, backend) if pair_cache is None else None
    on_cpu_64 = (
        _is_work_on_cpu(K_raw_64, backend.name) if pair_cache is None else True
    )
    all_idx_np = (
        np.arange(n_samples, dtype=np.int64) if pair_cache is None else None
    )
    a_direct_np = alphas_np[direct_indices]
    acc_dtype = scores_mean_acc.dtype
    y_dtype = Y.dtype
    dev_64 = getattr(K_raw_64, "device", None) if pair_cache is None else None

    for p_idx in range(layout["n_pairs"]):
        i_p = int(pairs_i_np[p_idx])
        j_p = int(pairs_j_np[p_idx])
        if pair_cache is not None:
            (tr_idx, te_idx, ni, ev_tt, min_ev_raw,
             V_tt, C_st) = pair_cache[p_idx]
        else:
            (tr_idx, te_idx, ni, ev_tt, min_ev_raw, V_tt, C_st) = (
                _compute_direct_pair_eigensystem(
                    K_raw_64, on_cpu_64, dev_64, all_idx_np,
                    folds_np[i_p], folds_np[j_p], int(fold_sizes[i_p]),
                    fit_intercept, backend, eps,
                )
            )

        for start in range(col_range_start, col_range_stop, n_targets_batch):
            stop = min(start + n_targets_batch, col_range_stop)
            b_sl = slice(start, stop)
            t_local = slice(start - col_range_start, stop - col_range_start)
            Y_b_64 = _to_float64_work(
                backend.to_gpu(Y[:, b_sl], device=device), backend)
            Y_tr = Y_b_64[tr_idx]
            Y_i = Y_b_64[te_idx[:ni]]
            Y_j = Y_b_64[te_idx[ni:]]
            if fit_intercept:
                y_tr_mean = Y_tr.mean(0)
                Y_tr = Y_tr - y_tr_mean[None, :]
                Y_i = Y_i - y_tr_mean[None, :]
                Y_j = Y_j - y_tr_mean[None, :]
            VtY = _work_matmul(V_tt.T, Y_tr, backend.name)

            if is_r2:
                var_i = ((Y_i - Y_i.mean(0)) ** 2).sum(0)
                var_j = ((Y_j - Y_j.mean(0)) ** 2).sum(0)
                nz_i = backend.asarray(
                    var_i != 0, dtype=acc_dtype, device=device)
                nz_j = backend.asarray(
                    var_j != 0, dtype=acc_dtype, device=device)
                safe_vi = backend.asarray(
                    var_i + (var_i == 0), dtype=acc_dtype, device=device)
                safe_vj = backend.asarray(
                    var_j + (var_j == 0), dtype=acc_dtype, device=device)

            for a_pos, a_int in enumerate(direct_indices):
                a_out = int(a_int)
                alpha_f = float(a_direct_np[a_pos])
                if min_ev_raw < 0.0 and alpha_f < -2.0 * min_ev_raw:
                    if conservative:
                        t_tile[
                            i_p, inner_pos_j_for_i[p_idx], a_out, t_local
                        ] = _UNDERREGULARIZED_SCORE
                        t_tile[
                            j_p, inner_pos_i_for_j[p_idx], a_out, t_local
                        ] = _UNDERREGULARIZED_SCORE
                    else:
                        scores_mean_acc[i_p, a_out, b_sl] += (
                            _UNDERREGULARIZED_SCORE / (V - 1)
                        )
                        scores_mean_acc[j_p, a_out, b_sl] += (
                            _UNDERREGULARIZED_SCORE / (V - 1)
                        )
                    continue
                inv_d = 1.0 / (alpha_f + ev_tt)
                pred_te = _work_matmul(
                    C_st, inv_d[:, None] * VtY, backend.name)
                pred_i = pred_te[:ni]
                pred_j = pred_te[ni:]
                if is_l2:
                    Ri_d = Y_i - pred_i
                    Rj_d = Y_j - pred_j
                    sc_j = -backend.asarray(
                        (Rj_d * Rj_d).mean(0), dtype=acc_dtype, device=device)
                    sc_i = -backend.asarray(
                        (Ri_d * Ri_d).mean(0), dtype=acc_dtype, device=device)
                elif is_r2:
                    Ri_d = Y_i - pred_i
                    Rj_d = Y_j - pred_j
                    sse_j = backend.asarray(
                        (Rj_d * Rj_d).sum(0), dtype=acc_dtype, device=device)
                    sse_i = backend.asarray(
                        (Ri_d * Ri_d).sum(0), dtype=acc_dtype, device=device)
                    sc_j = (1.0 - sse_j / safe_vj) * nz_j
                    sc_i = (1.0 - sse_i / safe_vi) * nz_i
                else:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", category=UserWarning)
                        sc_j = score_func(
                            backend.asarray(
                                Y_j, dtype=y_dtype, device=device),
                            backend.asarray(
                                pred_j, dtype=y_dtype, device=device),
                        )
                        sc_i = score_func(
                            backend.asarray(
                                Y_i, dtype=y_dtype, device=device),
                            backend.asarray(
                                pred_i, dtype=y_dtype, device=device),
                        )
                if conservative:
                    t_tile[
                        i_p, inner_pos_j_for_i[p_idx], a_out, t_local
                    ] = sc_j
                    t_tile[
                        j_p, inner_pos_i_for_j[p_idx], a_out, t_local
                    ] = sc_i
                else:
                    scores_mean_acc[i_p, a_out, b_sl] += sc_j / (V - 1)
                    scores_mean_acc[j_p, a_out, b_sl] += sc_i / (V - 1)


def _slice_y_rows(Y, row_idx, col_slice, device, backend):
    """Extract (len(row_idx), width) target block onto device."""
    if isinstance(row_idx, slice):
        sub = Y[row_idx, col_slice]
    elif col_slice.start == 0 and col_slice.stop >= Y.shape[1]:
        sub = Y[row_idx]
    else:
        sub = Y[:, col_slice][row_idx]
    return backend.to_gpu(sub, device=device)


def solve_multiple_kernel_ridge_nested_cv(
        Ks, Y, n_iter=100, concentration=[0.1, 1.0], alphas=1.0,
        score_func=l2_neg_loss, cv=5, groups=None, fit_intercept=False,
        return_predictions=False, split=False, outer_score_func=None,
        return_weights=None, Xs=None, local_alpha=True, jitter_alphas=False,
        random_state=None, n_targets_batch=None, n_targets_batch_refit=None,
        n_alphas_batch=None, progress_bar=True, Ks_in_cpu=False,
        conservative=False, Y_in_cpu=False, diagonalize_method="auto",
        return_alphas=False):
    """Solve nested leave-one-fold-out cross-validation for multiple-kernel
    ridge regression in closed form.

    Uses symmetric inner/outer fold pair sharing [1]_ together with the
    block-Woodbury / Schur-complement residual identity [2]_. Each
    hyperparameter candidate ``gamma`` requires only a single decomposition of
    the full ``(n_samples, n_samples)`` kernel instead of ``V * (V - 1)``
    inner-fold decompositions, while producing results numerically identical to
    running ``MultipleKernelRidgeCV`` inside an outer cross-validation loop.

    Parameters
    ----------
    Ks : array of shape (n_kernels, n_samples, n_samples)
        Input kernels across all runs/folds. To match standard nested
        cross-validation without leakage across run boundaries, temporal delays
        and per-run feature demeaning/scaling should be applied within each run
        before building ``Ks``.
    Y : array of shape (n_samples, n_targets)
        Target data across all runs/folds.
    n_iter : int, or array of shape (n_iter, n_kernels)
        Number of kernel weights combinations to search.
        If an array is given, the solver uses it as the list of kernel weights
        to try, instead of sampling from a Dirichlet distribution.
    concentration : float, or list of float
        Concentration parameters of the Dirichlet distribution.
        If a list, iteratively cycle through the list.
        Not used if ``n_iter`` is an array.
    alphas : float or array of shape (n_alphas, )
        Range of ridge regularization parameters.
    score_func : callable, default=l2_neg_loss
        Scoring function used in the inner cross-validation loop to select
        hyperparameters for each outer fold.
    cv : int or scikit-learn splitter, default=5
        Cross-validation splitter defining the ``V >= 3`` outer folds (which
        are also reused as inner leave-one-fold-out splits). Must partition
        samples into non-overlapping test folds whose complement is the
        training set (e.g. ``KFold``, ``GroupKFold``, ``LeaveOneGroupOut``, or
        ``PredefinedSplit``).
    groups : array-like of shape (n_samples, ) or None, default=None
        Group/run labels for the samples, passed to ``cv.split(Y, Y, groups)``
        when using group-based splitters such as ``LeaveOneGroupOut()``.
    fit_intercept : bool, default=False
        Whether to fit an unpenalized intercept on each fold's training set
        (equivalent to centering kernels with ``KernelCenterer`` and targets on
        each training split).
    return_predictions : bool, default=False
        If True, also return the assembled out-of-fold outer test predictions
        across all outer folds. When ``split=True`` and ``fit_intercept=True``,
        the unpenalized intercept is omitted from the returned split
        predictions; add ``intercept[i]`` to the sum over kernels on each outer
        test fold ``i`` to recover the joint prediction.
    split : bool, default=False
        If True, decompose outer test predictions and outer test scores across
        individual kernels (e.g. for split :math:`R^2` via ``r2_score_split``).
    outer_score_func : callable or None, default=None
        Scoring function used to evaluate outer test folds. If None, defaults
        to ``r2_score_split`` when ``split=True`` and ``r2_score`` when
        ``split=False``.
    return_weights : None, 'primal', or 'dual', default=None
        Whether to compute and return the outer-fold regression weights trained
        on each outer fold's training set at its selected hyperparameters.
        Always stored on CPU memory.
    Xs : list of arrays of shape (n_samples, n_features_k) or None
        Feature matrices for each kernel, required if
        ``return_weights == 'primal'``.
    local_alpha : bool, default=True
        If True, alphas and kernel weights are selected per target; if False,
        shared across all targets within each outer fold.
    jitter_alphas : bool, default=False
        If True, ``alphas`` range is slightly jittered for each ``gamma``
        (using the same deterministic jitter across outer folds).
    random_state : int, RandomState, or None, default=None
        Random generator seed for Dirichlet sampling and ``jitter_alphas``.
    n_targets_batch : int or None, default=None
        Target batch size during cross-validation scoring.
    n_targets_batch_refit : int or None, default=None
        Target batch size when computing outer-fold weights and split
        predictions.
    n_alphas_batch : int or None, default=None
        Alpha batch size during cross-validation scoring.
    progress_bar : bool, default=True
        If True, display a progress bar over ``gamma`` candidates.
    Ks_in_cpu : bool, default=False
        If True, keep ``Ks`` in CPU memory to limit GPU memory usage.
    conservative : bool, default=False
        If True, when selecting the hyperparameter ``alpha``, take the largest
        one that is less than one inner-fold standard deviation away from the
        best. If False, take the best.
    Y_in_cpu : bool, default=False
        If True, keep ``Y`` in CPU memory to limit GPU memory usage.
    diagonalize_method : str in {"auto", "eigh", "svd", "cholesky"}
        Method used to diagonalize or factorize the full kernel ``K``.
        ``"auto"`` uses ``"eigh"`` (or Cholesky on CUDA when ``n_samples >=
        128`` and at most 5 non-asymptotic well-conditioned positive ``alphas``
        are active). ``"svd"`` is slower but more robust on ill-conditioned GPU
        matrices, and ``"cholesky"`` forces per-alpha Cholesky factorizations
        whenever ``K`` is positive semi-definite and ``alphas`` are positive.
    return_alphas : bool, default=False
        If True, also return ``best_alphas`` of shape ``(n_splits, n_targets)``.

    Returns
    -------
    deltas : array of shape (n_splits, n_kernels, n_targets)
        Selected log kernel weights ``log(gamma / alpha)`` per outer fold and
        target.
    test_scores : array of shape (n_splits, n_targets) or \
            (n_splits, n_kernels, n_targets)
        Outer test scores per outer fold (split across kernels if
        ``split=True``).
    cv_scores : array of shape (n_splits, n_iter, n_targets)
        Inner cross-validation scores per outer fold and candidate iteration,
        maximized over ``alphas``. Always stored on CPU memory.
    predictions : array of shape (n_samples, n_targets) or \
            (n_kernels, n_samples, n_targets)
        Out-of-fold outer test predictions. Only returned if
        ``return_predictions=True``. When ``split=True`` and
        ``fit_intercept=True``, the unpenalized intercept is omitted from each
        kernel's prediction; add ``intercept[i]`` to the sum over kernels on
        outer test fold ``i`` to recover the joint prediction.
    outer_weights : array or None
        Outer-fold weights on CPU memory, of shape
        ``(n_splits, n_samples, n_targets)`` if ``return_weights == 'dual'``
        (with zeros on each fold's held-out test samples) or
        ``(n_splits, n_features, n_targets)`` if ``return_weights == 'primal'``.
        Only returned if ``return_weights is not None``.
    best_alphas : array of shape (n_splits, n_targets)
        Selected regularization parameter ``alpha`` per outer fold and target.
        Only returned if ``return_alphas=True``.
    intercept : array of shape (n_splits, n_targets)
        Outer-fold intercepts on CPU memory. Only returned if
        ``fit_intercept=True``.

    References
    ----------
    .. [1] Schuler, A., & Hines, O. J. (2026). Faster nested cross-validation.
       arXiv. https://doi.org/10.48550/arXiv.2612.41602

    .. [2] Cao, S., & Stringer, A. (2026). Fast computation of nested
       cross-validation for penalized regression. arXiv.
       https://doi.org/10.48550/arXiv.2609.04126
    """
    backend = get_backend()
    if outer_score_func is None:
        outer_score_func = r2_score_split if split else r2_score

    n_kernels = len(Ks)
    if isinstance(n_iter, int):
        gammas = generate_dirichlet_samples(
            n_samples=n_iter, n_kernels=n_kernels,
            concentration=concentration, random_state=random_state)
        gammas[0] = 1.0 / n_kernels
    elif hasattr(n_iter, "ndim") and n_iter.ndim == 2:
        gammas = n_iter
        if gammas.shape[1] != Ks.shape[0]:
            raise ValueError(
                f"n_iter has {gammas.shape[1]} columns, expected {Ks.shape[0]}."
            )
    else:
        raise ValueError("Unknown parameter n_iter=%r." % (n_iter, ))

    if diagonalize_method not in ("auto", "eigh", "svd", "cholesky"):
        raise ValueError("Unknown method=%r." % (diagonalize_method, ))

    if return_weights not in (None, "primal", "dual"):
        raise ValueError(
            "Unknown parameter return_weights=%r." % (return_weights, ))
    if return_weights == "primal" and Xs is None:
        raise ValueError("Xs is needed to compute the primal weights.")
    if fit_intercept and return_weights == "primal":
        raise NotImplementedError(
            'Computing the intercept with return_weights="primal" is not '
            'implemented. Use fit_intercept=False or return_weights="dual".'
        )
    if conservative and not local_alpha:
        raise NotImplementedError(
            "conservative=True is not implemented with local_alpha=False."
        )

    dtype = Ks.dtype
    gammas = backend.copy(backend.asarray(gammas, dtype=dtype))
    dtype = gammas.dtype
    dtype_str = _dtype_to_str(dtype)
    eps = float(np.finfo(dtype_str).eps)
    min_normal = backend.asarray_like(np.finfo(dtype_str).tiny, gammas)
    small_nonnegative = (gammas >= 0) & (gammas < min_normal)
    gammas[small_nonnegative] = min_normal

    device = getattr(gammas, "device", None)
    Y = backend.asarray(Y, dtype=dtype, device="cpu" if Y_in_cpu else device)

    if (isinstance(alphas, numbers.Number)
            or getattr(alphas, "ndim", None) == 0):
        alphas = backend.ones_like(gammas, shape=(1, )) * alphas
    else:
        alphas = backend.asarray_like(alphas, gammas)

    gammas, alphas, Xs = backend.check_arrays(gammas, alphas, Xs)
    Ks = backend.asarray(
        Ks, dtype=dtype, device="cpu" if Ks_in_cpu else device)

    if Ks.shape[1] != Y.shape[0] or Ks.shape[1] != Ks.shape[2]:
        raise ValueError(
            "Ks must have shape (n_kernels, n_samples, n_samples) matching Y."
        )

    n_samples, n_targets = Y.shape
    if n_targets_batch is None:
        n_targets_batch = n_targets
    if n_targets_batch_refit is None:
        if backend.is_in_gpu(gammas):  # pragma: no cover
            n_targets_batch_refit = _default_gpu_refit_batch(
                n_targets_batch, n_samples, _array_itemsize(gammas))
        else:
            n_targets_batch_refit = n_targets_batch
    if n_alphas_batch is None:
        n_alphas_batch = len(alphas)

    folds, trains = _check_nested_cv_splits(cv, Y, groups=groups)
    layout = _build_fold_layout(
        folds, trains, n_samples, device, Y_in_cpu, backend)
    V = layout["n_splits"]

    if jitter_alphas:
        random_generator = check_random_state(random_state)
        given_alphas = backend.copy(alphas)

    best_gammas = backend.full_like(
        gammas, fill_value=1.0 / n_kernels, shape=(V, n_kernels, n_targets))
    best_alphas = backend.ones_like(gammas, shape=(V, n_targets))
    cv_scores = backend.zeros_like(
        gammas, shape=(V, len(gammas), n_targets), device="cpu")
    current_best_scores = backend.full_like(
        gammas, fill_value=-backend.inf, shape=(V, n_targets))
    best_gamma_indices = np.full((V, n_targets), -1, dtype=np.int64)
    best_alpha_indices = np.zeros((V, n_targets), dtype=np.int64)

    outer_weights = None
    if return_weights == "primal":
        n_features = sum(X_k.shape[1] for X_k in Xs)
        outer_weights = backend.zeros_like(
            gammas, shape=(V, n_features, n_targets), device="cpu")
    elif return_weights == "dual":
        outer_weights = backend.zeros_like(
            gammas, shape=(V, n_samples, n_targets), device="cpu")

    need_post_weights = bool(split or return_weights is not None)
    pred_device = "cpu" if Y_in_cpu else device

    # When neither split predictions nor outer weights are requested, capture
    # outer test predictions Y_i - R_i^{(-i)} directly during the candidate
    # loop using the already-computed eigendecomposition and M_ii^-1 blocks.
    oof_joint = None
    if not need_post_weights:
        oof_joint = backend.full_like(
            gammas, fill_value=backend.nan, shape=(n_samples, n_targets),
            device=pred_device)

    intercept = (
        backend.zeros_like(gammas, shape=(V, n_targets), device="cpu")
        if fit_intercept else None
    )

    if os.environ.get("HIMALAYA_SKIP_FIT", default=False):
        warnings.warn("Skip fit because HIMALAYA_SKIP_FIT=True.")
        gammas = gammas[:0]
        if outer_weights is not None:
            outer_weights += (
                (backend.arange(n_targets)[None, None, :] + 1) / n_targets
            )
        if oof_joint is not None:
            oof_joint[:] = 0

    Ks_flat = Ks.reshape(n_kernels, n_samples * n_samples)
    is_float32 = dtype_str == "float32"
    is_l2 = score_func is l2_neg_loss
    is_r2 = score_func is r2_score
    on_gpu = backend.is_in_gpu(gammas)
    itemsize = _array_itemsize(gammas)

    # Precompute L2 / inner-fold index tables independent of targets.
    pairs_i_np = layout["pairs_i_np"]
    pairs_j_np = layout["pairs_j_np"]
    fold_sizes = layout["fold_sizes"]
    l2_scale_j_full = backend.asarray_like(
        -1.0 / (fold_sizes[pairs_j_np].astype(np.float64) * (V - 1)),
        gammas)[:, None]
    l2_scale_i_full = backend.asarray_like(
        -1.0 / (fold_sizes[pairs_i_np].astype(np.float64) * (V - 1)),
        gammas)[:, None]

    inner_pos_j_for_i = np.array(
        [j - 1 if j > i else j for i, j in zip(pairs_i_np, pairs_j_np)],
        dtype=np.int64,
    )
    inner_pos_i_for_j = np.array(
        [i if i < j else i - 1 for i, j in zip(pairs_i_np, pairs_j_np)],
        dtype=np.int64,
    )

    # Accumulate mean inner CV scores in float64 where supported so averaging
    # over (V - 1) inner folds matches backend.mean_float64.
    acc_dtype = (
        backend.float32 if backend.name == "torch_mps" else backend.float64
    )
    scores_mean_acc = backend.zeros_like(
        gammas, shape=(V, len(alphas), n_targets), dtype=acc_dtype)

    alphas_np = np.asarray(backend.to_numpy(alphas), dtype=np.float64)

    def _compute_weighted_kernel(gamma_vec):
        if Ks_in_cpu:
            K_mat = backend.matmul(
                backend.to_cpu(gamma_vec), Ks_flat).reshape(
                    n_samples, n_samples)
            return backend.to_gpu(K_mat, device=device)
        return backend.matmul(gamma_vec, Ks_flat).reshape(
            n_samples, n_samples)

    ###########################################################################
    # Main loop over hyperparameter candidates (gammas)
    for ii, gamma in enumerate(
            bar(gammas, "%d random sampling with nested cv" % len(gammas),
                use_it=progress_bar)):

        K_raw = _compute_weighted_kernel(gamma)
        if fit_intercept:
            K_work, r_c, r_c_64 = _center_kernel_for_intercept(
                K_raw, dtype, device, backend)
        else:
            K_work = K_raw
            r_c = r_c_64 = None

        if jitter_alphas:
            noise = backend.asarray_like(random_generator.rand(), alphas)
            alphas = given_alphas * (10 ** (noise - 0.5))
            alphas_np = np.asarray(backend.to_numpy(alphas), dtype=np.float64)

        n_alphas_cur = len(alphas_np)

        # Optional Cholesky path when explicitly requested or selected by
        # "auto" on CUDA with few active well-conditioned positive alphas.
        used_cholesky = False
        need_f64_eigh = False
        chol_any_f64 = False
        chol_K_g = None
        chol_K_64 = None
        chol_ws = None
        chol_eye_n = None
        chol_stab64 = None
        s_K_chol = 0.0
        alphas_positive = bool(
            np.all(np.isfinite(alphas_np)) and np.all(alphas_np > 0))
        if is_float32 or (
                diagonalize_method in ("cholesky", "auto")
                and alphas_positive):
            s_K_est = _safe_frobenius_norm(K_work)
            z_thresh_est = (
                _NEUMANN_THRESHOLD_FACTOR * s_K_est / eps
                if s_K_est > 0.0 else np.inf
            )
            pos_active_a = alphas_np[
                (alphas_np > 0)
                & np.isfinite(alphas_np)
                & (alphas_np < z_thresh_est)
            ]
            need_f64_eigh = bool(
                is_float32
                and diagonalize_method != "svd"
                and len(pos_active_a) > 0
                and s_K_est > 0.0
                and ((s_K_est + float(np.min(pos_active_a)))
                     / float(np.min(pos_active_a))
                     > _FLOAT32_STABILIZE_KAPPA)
            )
            if diagonalize_method in ("cholesky", "auto") and alphas_positive:
                active_mask_cand = alphas_np < z_thresh_est
                unique_active_a = np.unique(alphas_np[active_mask_cand])
                if _should_try_cholesky_nested(
                        diagonalize_method, alphas_positive, unique_active_a,
                        s_K_est, n_samples, is_float32, backend.name):
                    if len(unique_active_a) == 0:
                        chol_K_g = K_work
                        psd_ok = True
                    else:
                        chol_gauge = (
                            (float(s_K_est) / float(n_samples))
                            if (fit_intercept and s_K_est > 0.0)
                            else 0.0
                        )
                        chol_K_g = (
                            K_work + chol_gauge if chol_gauge != 0.0
                            else K_work
                        )
                        min_a = float(np.min(unique_active_a))
                        need_cond_64 = bool(
                            s_K_est > 0.0
                            and ((s_K_est + min_a) / min_a
                                 > _FLOAT64_DIRECT_SOLVE_KAPPA)
                        )
                        chol_any_f64 = bool(
                            is_float32
                            and s_K_est > 0.0
                            and ((s_K_est + min_a) / min_a
                                 > _FLOAT32_CHOLESKY_STABILIZE_KAPPA)
                        )
                        if need_cond_64:
                            chol_K_64 = _to_float64_work(chol_K_g, backend)
                            cond_shift = (
                                min_a
                                - (s_K_est + min_a)
                                / _FLOAT64_DIRECT_SOLVE_KAPPA
                            )
                            psd_ok = _check_cholesky_psd_64(
                                chol_K_64, cond_shift, backend.name)
                        elif chol_any_f64:
                            chol_K_64 = _to_float64_work(chol_K_g, backend)
                            psd_ok = _check_cholesky_psd_64(
                                chol_K_64, 0.5 * min_a, backend.name)
                        else:
                            chol_ws = _make_cholesky_workspace(
                                chol_K_g, backend)
                            psd_ok = (
                                chol_ws is not None
                                and chol_ws["check_psd"](chol_K_g, 0.5 * min_a)
                            )
                    if psd_ok:
                        used_cholesky = True
                        s_K_chol = s_K_est
                        chol_stab64 = np.zeros(n_alphas_cur, dtype=bool)
                        for a_i in np.flatnonzero(active_mask_cand):
                            a_val = float(alphas_np[a_i])
                            chol_stab64[int(a_i)] = bool(
                                is_float32
                                and s_K_est > 0.0
                                and ((s_K_est + a_val) / a_val
                                     > _FLOAT32_CHOLESKY_STABILIZE_KAPPA)
                            )

        ev = ev_np = U_raw = U = U_pad = U_64 = U_pad_64 = None
        ev_64_pre = U_64_pre = None
        too_small_thresh = None
        under_mask = zero_mask = direct_mask = stab64_mask = None
        outer_fold_M_ii_inv = None
        cached_UtY_full = None
        s_K = 0.0

        for _attempt in range(2):
            scores_mean_acc[:, :, :] = 0
            if not used_cholesky:
                chol_K_g = chol_K_64 = chol_ws = chol_eye_n = None
                if need_f64_eigh:
                    K_work_64 = _to_float64_work(K_work, backend)
                    ev_64_pre, min_ev_raw_64, U_64_pre = _eigh_work_64(
                        K_work_64, backend.name, eps=eps)
                    del K_work_64
                    ev_np = np.asarray(
                        backend.to_numpy(ev_64_pre), dtype=np.float64)
                    ev = backend.asarray(ev_np, dtype=dtype, device=device)
                    U_raw = backend.asarray(
                        U_64_pre, dtype=dtype, device=device)
                    too_small_thresh = (
                        -2.0 * min_ev_raw_64 if min_ev_raw_64 < 0.0 else None
                    )
                else:
                    ev_64_pre = U_64_pre = None
                    ev, ev_np, U_raw, too_small_thresh = _diagonalize_kernel(
                        K_work,
                        "eigh" if diagonalize_method in ("auto", "cholesky")
                        else diagonalize_method,
                        eps,
                        backend,
                    )
                s_K = float(np.linalg.norm(ev_np))
                if fit_intercept and len(ev_np) > 1:
                    u_mean_np = np.asarray(
                        backend.to_numpy(
                            U_64_pre.mean(0) if U_64_pre is not None
                            else U_raw.mean(0)),
                        dtype=np.float64,
                    )
                    idx_one = int(np.argmax(np.abs(u_mean_np)))
                    ev_perp = np.delete(ev_np, idx_one)
                    max_ev = float(np.max(ev_perp))
                    min_ev_pos = float(max(0.0, np.min(ev_perp)))
                elif len(ev_np) > 0:
                    max_ev = float(np.max(ev_np))
                    min_ev_pos = float(max(0.0, np.min(ev_np)))
                else:
                    max_ev = min_ev_pos = 0.0
                if fit_intercept:
                    U = U_raw - U_raw.mean(0)[None, :]
                else:
                    U = U_raw
            else:
                ev = ev_np = U_raw = U = ev_64_pre = U_64_pre = None
                too_small_thresh = None
                max_ev = min_ev_pos = 0.0
                s_K = s_K_chol

            # Classify alphas into under-regularized, asymptotic zero-order,
            # direct float64 fold solve (kappa > 1e8), float64-stabilized
            # (float32 kappa > 1e6 or Cholesky > 1e4), and fast native.
            under_mask = np.zeros(n_alphas_cur, dtype=bool)
            if (too_small_thresh is not None
                    or not np.all(np.isfinite(alphas_np))
                    or np.any(alphas_np <= 0)):
                if too_small_thresh is not None:
                    under_mask |= alphas_np < too_small_thresh
                under_mask |= (~np.isfinite(alphas_np)) | (alphas_np <= 0)

            zero_order_thresh = (
                _NEUMANN_THRESHOLD_FACTOR * s_K / eps if s_K > 0.0 else np.inf
            )
            zero_mask = (~under_mask) & (alphas_np >= zero_order_thresh)
            direct_mask = np.zeros(n_alphas_cur, dtype=bool)
            stab64_mask = np.zeros(n_alphas_cur, dtype=bool)

            if used_cholesky:
                stab64_mask = chol_stab64 & (~under_mask) & (~zero_mask)
            elif len(ev_np) > 0:
                rem = (~under_mask) & (~zero_mask)
                if np.any(rem):
                    a_rem = alphas_np[rem]
                    kappa_rem = (a_rem + max_ev) / (a_rem + min_ev_pos)
                    direct_mask[rem] = kappa_rem > _FLOAT64_DIRECT_SOLVE_KAPPA
                    stab64_mask[rem] = (
                        (~direct_mask[rem])
                        & is_float32
                        & (kappa_rem > _FLOAT32_STABILIZE_KAPPA)
                    )

            native_mask = (
                (~under_mask) & (~zero_mask) & (~direct_mask) & (~stab64_mask)
            )
            under_dev = (
                backend.asarray(np.flatnonzero(under_mask), device=device)
                if np.any(under_mask) else None
            )
            if under_dev is not None:
                scores_mean_acc[:, under_dev, :] = _UNDERREGULARIZED_SCORE

            native_indices = np.flatnonzero(native_mask)
            stab64_indices = np.flatnonzero(stab64_mask)
            direct_indices = np.flatnonzero(direct_mask)
            zero_indices = np.flatnonzero(zero_mask)

            valid_alpha_np = (
                (~under_mask) & np.isfinite(alphas_np) & (alphas_np > 0)
            )
            log_alphas_np = np.zeros(n_alphas_cur, dtype=np.float64)
            if np.any(valid_alpha_np):
                log_alphas_np[valid_alpha_np] = np.log(
                    alphas_np[valid_alpha_np])
            log_alphas_dev = backend.asarray(
                log_alphas_np, dtype=dtype, device=device)
            under_bias_dev = (
                backend.asarray(
                    np.where(valid_alpha_np, 0.0, -1.0),
                    dtype="float32", device=device,
                )
                if conservative else None
            )

            if not used_cholesky:
                U_pad = (
                    _build_u_pad(U, layout, backend.name)
                    if (layout["use_padded_batch"] and len(native_indices) > 0)
                    else None
                )
                u_pad_norms_64 = (
                    np.asarray(
                        backend.to_numpy(backend.norm(U_pad, axis=0)),
                        dtype=np.float64,
                    )
                    if (U_pad is not None and not fit_intercept)
                    else None
                )
                U_64 = U_pad_64 = None
                if len(stab64_indices) > 0:
                    U_64 = (
                        U_64_pre if U_64_pre is not None
                        else _to_float64_work(U_raw, backend)
                    )
                    if fit_intercept:
                        U_64 = U_64 - U_64.mean(0)[None, :]
                    if layout["use_padded_batch"]:
                        U_pad_64 = _build_u_pad(U_64, layout, backend.name)
                ev_64_pre = U_64_pre = None
            else:
                U_pad = U_64 = U_pad_64 = u_pad_norms_64 = None

            # Store only single-fold M_ii^-1 blocks (n^2 / V per alpha) for
            # fast in-loop OOF capture when need_post_weights is False.
            outer_fold_M_ii_inv = (
                [None] * n_alphas_cur if not need_post_weights else None
            )

            def _build_batch_chol_dict(sub_idx):
                nonlocal chol_eye_n
                u_sub = np.unique(alphas_np[sub_idx])
                if (not chol_any_f64 and chol_eye_n is None
                        and len(u_sub) > 0):
                    chol_eye_n = backend.to_gpu(
                        backend.eye(n_samples, dtype=dtype), device=device)
                b_dict = _build_cholesky_M_dict(
                    chol_K_g, u_sub, s_K, is_float32, dtype, device, backend,
                    center_M=fit_intercept, check_psd=False,
                    K_64_cached=chol_K_64, ws_cached=chol_ws,
                    eye_n_cached=chol_eye_n, already_gauged=True)
                if b_dict is None:
                    raise _CholeskyFallback()
                return b_dict

            def _make_M_and_spec(a_idx, use_f64, batch_chol_dict=None):
                alpha_f = float(alphas_np[a_idx])
                if used_cholesky:
                    M_mat = batch_chol_dict[alpha_f][0]
                    if layout["use_padded_batch"]:
                        if layout["is_identity_equal"]:
                            M_pad = M_mat
                        else:
                            M_pad = _zeros_work_like(
                                M_mat,
                                (layout["n_pad_total"],
                                 layout["n_pad_total"]),
                                backend.name,
                            )
                            on_cpu_m = _is_work_on_cpu(M_mat, backend.name)
                            p_idx = (
                                layout["perm_np"] if on_cpu_m
                                else layout["perm_dev"]
                            )
                            d_idx = (
                                layout["dst_idx_np"] if on_cpu_m
                                else layout["dst_idx_dev"]
                            )
                            M_sub = M_mat[p_idx][:, p_idx]
                            M_pad[d_idx[:, None], d_idx[None, :]] = M_sub
                        spec = _build_schur_spec_from_M_pad(
                            M_pad, layout, backend.name)
                        if outer_fold_M_ii_inv is not None:
                            outer_fold_M_ii_inv[a_idx] = spec[0]
                        mode_s = "padded_f64" if use_f64 else "padded"
                        return (mode_s, spec, M_mat)
                    spec = _build_unpadded_pair_specs(
                        M_mat, layout, backend.name)
                    if outer_fold_M_ii_inv is not None:
                        outer_fold_M_ii_inv[a_idx] = spec[0]
                    mode_s = "unpadded_f64" if use_f64 else "unpadded"
                    return (mode_s, spec, M_mat)

                if use_f64:
                    d_vec = alpha_f / (alpha_f + ev_np)
                    if backend.name in ("torch", "torch_cuda", "torch_mps"):
                        import torch
                        d_w = torch.as_tensor(
                            d_vec, dtype=torch.float64, device=U_64.device)
                    elif backend.name == "cupy":  # pragma: no cover
                        import cupy
                        d_w = cupy.asarray(d_vec, dtype=cupy.float64)
                    else:
                        d_w = d_vec
                    if layout["use_padded_batch"]:
                        M_pad = _work_matmul(
                            U_pad_64 * d_w, U_pad_64.T, backend.name)
                        spec = _build_schur_spec_from_M_pad(
                            M_pad, layout, backend.name)
                        if outer_fold_M_ii_inv is not None:
                            outer_fold_M_ii_inv[a_idx] = spec[0]
                        return ("padded_f64", spec, d_w)
                    M_full = _work_matmul(U_64 * d_w, U_64.T, backend.name)
                    spec = _build_unpadded_pair_specs(
                        M_full, layout, backend.name)
                    if outer_fold_M_ii_inv is not None:
                        outer_fold_M_ii_inv[a_idx] = spec[0]
                    return ("unpadded_f64", spec, d_w)

                a_dev = alphas[a_idx]
                d_w = a_dev / (a_dev + ev)
                if layout["use_padded_batch"]:
                    M_pad = backend.matmul(U_pad * d_w, U_pad.T)
                    spec = _build_schur_spec_from_M_pad(
                        M_pad, layout, backend.name)
                    if outer_fold_M_ii_inv is not None:
                        outer_fold_M_ii_inv[a_idx] = spec[0]
                    return ("padded", spec, d_w)
                M_full = backend.matmul(U * d_w, U.T)
                spec = _build_unpadded_pair_specs(M_full, layout, backend.name)
                if outer_fold_M_ii_inv is not None:
                    outer_fold_M_ii_inv[a_idx] = spec[0]
                return ("unpadded", spec, d_w)

            max_ca_native = min(len(native_indices), n_alphas_batch)
            max_e_rows = max(
                1, max_ca_native * (
                    layout["n_pad_total"] if layout["use_padded_batch"]
                    else n_samples
                )
            )
            tile_size = _compute_nested_tile_size(
                n_targets=n_targets, n_targets_batch=n_targets_batch,
                n_pairs=layout["n_pairs"], m_max=layout["m_max"],
                max_e_rows=max_e_rows, itemsize=itemsize, on_gpu=on_gpu,
                n_splits=V, conservative=conservative, n_alphas=n_alphas_cur,
                has_stab64=len(stab64_indices) > 0)

            m_max = layout["m_max"]
            n_pairs = layout["n_pairs"]
            if layout["use_padded_batch"] and len(native_indices) > 0:
                R_single_buf = _empty_work_like(
                    gammas, (V, m_max, tile_size), backend.name)
                T_buf = _empty_work_like(
                    gammas, (n_pairs, m_max, tile_size), backend.name)
                Rj_buf = _empty_work_like(
                    gammas, (n_pairs, m_max, tile_size), backend.name)
                Ri_buf = _empty_work_like(
                    gammas, (n_pairs, m_max, tile_size), backend.name)
            else:
                R_single_buf = T_buf = Rj_buf = Ri_buf = None

            if layout["use_padded_batch"] and len(stab64_indices) > 0:
                ref_dtype_64 = _to_float64_work(gammas[:1], backend)
                R_single_64 = _empty_work_like(
                    ref_dtype_64, (V, m_max, tile_size), backend.name)
                T_buf_64 = _empty_work_like(
                    ref_dtype_64, (n_pairs, m_max, tile_size), backend.name)
                Rj_buf_64 = _empty_work_like(
                    ref_dtype_64, (n_pairs, m_max, tile_size), backend.name)
                Ri_buf_64 = _empty_work_like(
                    ref_dtype_64, (n_pairs, m_max, tile_size), backend.name)
                del ref_dtype_64
            else:
                R_single_64 = T_buf_64 = Rj_buf_64 = Ri_buf_64 = None

            inner_scores_tile = (
                backend.zeros_like(
                    gammas, shape=(V, V - 1, n_alphas_cur, tile_size))
                if conservative else None
            )

            def _prepare_tile_meta(Y_batch, t0, t1):
                Y_tile = Y_batch[:, t0:t1]
                T_Y_folds = [
                    _slice_y_rows(
                        Y_batch, f_dev, slice(t0, t1), device, backend)
                    for f_dev in layout["folds_dev"]
                ]
                if fit_intercept and (not (is_l2 or is_r2)
                                      or len(zero_indices) > 0):
                    y_tot_sum = Y_tile.sum(0)
                    f_sums = [Yf.sum(0) for Yf in T_Y_folds]
                else:
                    y_tot_sum = f_sums = None

                if is_r2 or len(zero_indices) > 0:
                    fold_vars = []
                    for Y_f in T_Y_folds:
                        Yf_c = Y_f - Y_f.mean(0)
                        fold_vars.append((Yf_c * Yf_c).sum(0))
                    fold_vars_acc = backend.asarray(
                        backend.stack(fold_vars),
                        dtype=scores_mean_acc.dtype, device=device)
                else:
                    fold_vars_acc = None

                if is_r2:
                    zero_v = fold_vars_acc == 0
                    nz_v = backend.asarray(
                        ~zero_v, dtype=scores_mean_acc.dtype)
                    safe_v = fold_vars_acc + backend.asarray(
                        zero_v, dtype=scores_mean_acc.dtype)
                    inv_v = 1.0 / safe_v
                    pj_dev = (
                        pairs_j_np if backend.name == "numpy"
                        else backend.to_gpu(pairs_j_np, device=device)
                    )
                    pi_dev = (
                        pairs_i_np if backend.name == "numpy"
                        else backend.to_gpu(pairs_i_np, device=device)
                    )
                    r2_inv_var_j = inv_v[pj_dev]
                    r2_inv_var_i = inv_v[pi_dev]
                    r2_mask_j = nz_v[pj_dev]
                    r2_mask_i = nz_v[pi_dev]
                else:
                    nz_v = inv_v = None
                    r2_inv_var_j = r2_inv_var_i = None
                    r2_mask_j = r2_mask_i = None
                return (
                    Y_tile, T_Y_folds, y_tot_sum, f_sums,
                    nz_v, inv_v, r2_inv_var_j, r2_inv_var_i,
                    r2_mask_j, r2_mask_i,
                )

            def _score_zero_on_tile(meta, col_slice, t_tile):
                if len(zero_indices) == 0:
                    return
                (
                    _, T_Y_folds, y_tot_sum, f_sums,
                    nz_v, inv_v, _, _, _, _,
                ) = meta
                if fit_intercept:
                    for p_idx in range(n_pairs):
                        i_p = int(pairs_i_np[p_idx])
                        j_p = int(pairs_j_np[p_idx])
                        n_tr_p = float(
                            n_samples - fold_sizes[i_p] - fold_sizes[j_p])
                        mean_tr = (
                            y_tot_sum - f_sums[i_p] - f_sums[j_p]
                        ) / n_tr_p
                        Rj_z = T_Y_folds[j_p] - mean_tr[None, :]
                        Ri_z = T_Y_folds[i_p] - mean_tr[None, :]
                        if is_l2:
                            sc_j = -(Rj_z * Rj_z).mean(0)
                            sc_i = -(Ri_z * Ri_z).mean(0)
                        elif is_r2:
                            sc_j = (
                                (1.0 - (Rj_z * Rj_z).sum(0)
                                 * inv_v[j_p]) * nz_v[j_p]
                            )
                            sc_i = (
                                (1.0 - (Ri_z * Ri_z).sum(0)
                                 * inv_v[i_p]) * nz_v[i_p]
                            )
                        else:
                            with warnings.catch_warnings():
                                warnings.filterwarnings(
                                    "ignore", category=UserWarning)
                                sc_j = score_func(
                                    Rj_z, backend.zeros_like(Rj_z))
                                sc_i = score_func(
                                    Ri_z, backend.zeros_like(Ri_z))
                        for a_z in zero_indices:
                            if conservative:
                                t_tile[
                                    i_p, inner_pos_j_for_i[p_idx], int(a_z)
                                ] = sc_j
                                t_tile[
                                    j_p, inner_pos_i_for_j[p_idx], int(a_z)
                                ] = sc_i
                            else:
                                scores_mean_acc[
                                    i_p, int(a_z), col_slice
                                ] += sc_j / (V - 1)
                                scores_mean_acc[
                                    j_p, int(a_z), col_slice
                                ] += sc_i / (V - 1)
                else:
                    fold_sc = []
                    for v_idx, Y_f in enumerate(T_Y_folds):
                        if is_l2:
                            fold_sc.append(
                                backend.asarray(
                                    -(Y_f * Y_f).mean(0),
                                    dtype=scores_mean_acc.dtype,
                                    device=device,
                                )
                            )
                        elif is_r2:
                            sse_f = backend.asarray(
                                (Y_f * Y_f).sum(0),
                                dtype=scores_mean_acc.dtype,
                                device=device,
                            )
                            fold_sc.append(
                                (1.0 - sse_f * inv_v[v_idx]) * nz_v[v_idx]
                            )
                        else:
                            zeros_f = backend.zeros_like(Y_f)
                            with warnings.catch_warnings():
                                warnings.filterwarnings(
                                    "ignore", category=UserWarning)
                                fold_sc.append(
                                    backend.asarray(
                                        score_func(Y_f, zeros_f),
                                        dtype=scores_mean_acc.dtype,
                                        device=device,
                                    )
                                )
                    fold_sc_st = backend.stack(fold_sc)
                    sum_all_sc = fold_sc_st.sum(0)
                    for a_z in zero_indices:
                        if conservative:
                            for i_f in range(V):
                                others = [
                                    fold_sc_st[j_f]
                                    for j_f in range(V) if j_f != i_f
                                ]
                                t_tile[i_f, :, int(a_z), :] = (
                                    backend.stack(others)
                                )
                        else:
                            scores_mean_acc[:, int(a_z), col_slice] = (
                                (sum_all_sc[None, :] - fold_sc_st)
                                / (V - 1)
                            )

            def _run_padded_alpha(E_pad_3d, spec, R_s, T_b, Rj_b, Ri_b,
                                  a_idx, w_name, meta, w, col_slice, t_tile):
                (
                    _, T_Y_folds, y_tot_sum, f_sums,
                    _, _, r2_inv_var_j, r2_inv_var_i, r2_mask_j, r2_mask_i,
                ) = meta
                M_ii_inv, M_below_list, S_inv_all, A_all = spec
                r_s = R_s[:, :, :w]
                t_b = T_b[:, :, :w]
                rj_b = Rj_b[:, :, :w]
                ri_b = Ri_b[:, :, :w]

                _work_matmul(M_ii_inv, E_pad_3d, w_name, out=r_s)
                pair_off = layout["pair_offsets"]
                for i_r in range(V - 1):
                    p0 = int(pair_off[i_r])
                    p1 = int(pair_off[i_r + 1])
                    ki = p1 - p0
                    t_2d = t_b[p0:p1].reshape(ki * m_max, w)
                    _work_matmul(
                        M_below_list[i_r], r_s[i_r], w_name, out=t_2d)
                    t_b[p0:p1] *= -1
                    t_b[p0:p1] += E_pad_3d[i_r + 1:]

                _work_matmul(S_inv_all, t_b, w_name, out=rj_b)
                _work_matmul(A_all, rj_b, w_name, out=ri_b)
                for i_r in range(V - 1):
                    p0 = int(pair_off[i_r])
                    p1 = int(pair_off[i_r + 1])
                    ri_b[p0:p1] *= -1
                    ri_b[p0:p1] += r_s[i_r][None]

                _accumulate_pair_scores(
                    Rj_buf=rj_b, Ri_buf=ri_b, T_Y_folds=T_Y_folds,
                    a_out_idx=a_idx, col_slice=col_slice, layout=layout,
                    is_l2=is_l2, is_r2=is_r2, conservative=conservative,
                    score_func=score_func, l2_scale_j=l2_scale_j_full,
                    l2_scale_i=l2_scale_i_full, r2_inv_var_j=r2_inv_var_j,
                    r2_inv_var_i=r2_inv_var_i, r2_mask_j=r2_mask_j,
                    r2_mask_i=r2_mask_i, scores_mean_acc=scores_mean_acc,
                    inner_scores_tile=t_tile,
                    inner_pos_j_for_i=inner_pos_j_for_i,
                    inner_pos_i_for_j=inner_pos_i_for_j,
                    device=device, backend=backend,
                    fit_intercept=fit_intercept, y_tot_sum=y_tot_sum,
                    f_sums=f_sums)

            def _run_unpadded_alpha(E_full, spec, a_idx, w_name, meta,
                                    col_slice, t_tile):
                (
                    _, T_Y_folds, y_tot_sum, f_sums, nz_v, inv_v, _, _, _, _,
                ) = meta
                M_ii_inv_list, pair_specs = spec
                on_cpu_w = _is_work_on_cpu(E_full, w_name)
                f_idx = (
                    layout["folds_np"] if on_cpu_w else layout["folds_dev"]
                )
                E_folds = [E_full[fi] for fi in f_idx]
                R_s_list = [
                    _work_matmul(M_ii_inv_list[i_f], E_folds[i_f], w_name)
                    for i_f in range(V)
                ]
                for p_idx, (i_f, j_f, M_ji, S_inv, A_ij) in enumerate(
                        pair_specs):
                    T_ji = E_folds[j_f] - _work_matmul(
                        M_ji, R_s_list[i_f], w_name)
                    Rj = _work_matmul(S_inv, T_ji, w_name)
                    Ri = R_s_list[i_f] - _work_matmul(A_ij, Rj, w_name)
                    Yj = T_Y_folds[j_f]
                    Yi = T_Y_folds[i_f]
                    if is_l2:
                        sse_j = backend.asarray(
                            (Rj * Rj).sum(0),
                            dtype=scores_mean_acc.dtype, device=device)
                        sse_i = backend.asarray(
                            (Ri * Ri).sum(0),
                            dtype=scores_mean_acc.dtype, device=device)
                        sc_j = -sse_j / float(fold_sizes[j_f])
                        sc_i = -sse_i / float(fold_sizes[i_f])
                    elif is_r2:
                        sse_j = backend.asarray(
                            (Rj * Rj).sum(0),
                            dtype=scores_mean_acc.dtype, device=device)
                        sse_i = backend.asarray(
                            (Ri * Ri).sum(0),
                            dtype=scores_mean_acc.dtype, device=device)
                        sc_j = (1.0 - sse_j * inv_v[j_f]) * nz_v[j_f]
                        sc_i = (1.0 - sse_i * inv_v[i_f]) * nz_v[i_f]
                    else:
                        Rj_d = backend.asarray(
                            Rj, dtype=Yj.dtype, device=device)
                        Ri_d = backend.asarray(
                            Ri, dtype=Yi.dtype, device=device)
                        if fit_intercept:
                            n_tr_p = float(
                                n_samples - fold_sizes[i_f] - fold_sizes[j_f])
                            mean_tr = (
                                y_tot_sum - f_sums[i_f] - f_sums[j_f]
                            ) / n_tr_p
                            Yj_eval = Yj - mean_tr[None, :]
                            Yi_eval = Yi - mean_tr[None, :]
                        else:
                            Yj_eval = Yj
                            Yi_eval = Yi
                        with warnings.catch_warnings():
                            warnings.filterwarnings(
                                "ignore", category=UserWarning)
                            sc_j = score_func(Yj_eval, Yj_eval - Rj_d)
                            sc_i = score_func(Yi_eval, Yi_eval - Ri_d)
                    if conservative:
                        t_tile[
                            i_f, inner_pos_j_for_i[p_idx], a_idx
                        ] = sc_j
                        t_tile[
                            j_f, inner_pos_i_for_j[p_idx], a_idx
                        ] = sc_i
                    else:
                        scores_mean_acc[i_f, a_idx, col_slice] += (
                            sc_j / (V - 1)
                        )
                        scores_mean_acc[j_f, a_idx, col_slice] += (
                            sc_i / (V - 1)
                        )

            def _score_native_batch_on_tile(
                    sub_idx, specs_sub, factor, Z_Basis_buf, E_all_buf,
                    UtY_tile, meta, w, col_slice, t_tile):
                Y_tile = meta[0]
                if factor is not None:
                    L_op, U_basis, k_op = factor
                    n_pad = layout["n_pad_total"]
                    z_b = Z_Basis_buf[:k_op * n_pad, :w]
                    _work_matmul(U_basis, UtY_tile, backend.name, out=z_b)
                    ca = len(sub_idx)
                    e_b = E_all_buf[:ca, :n_pad * w]
                    _work_matmul(
                        L_op, z_b.reshape(k_op, n_pad * w),
                        backend.name, out=e_b)
                    E_4d = e_b.reshape(ca, V, m_max, w)
                    for j_a, a_idx in enumerate(sub_idx):
                        _, spec, _ = specs_sub[j_a]
                        _run_padded_alpha(
                            E_4d[j_a], spec, R_single_buf, T_buf,
                            Rj_buf, Ri_buf, int(a_idx), backend.name,
                            meta, w, col_slice, t_tile)
                else:
                    for j_a, a_idx in enumerate(sub_idx):
                        mode, spec, d_or_M = specs_sub[j_a]
                        a_int = int(a_idx)
                        if used_cholesky:
                            E_full = backend.matmul(d_or_M, Y_tile)
                            if mode == "padded":
                                if layout["is_identity_equal"]:
                                    E_pad = E_full.reshape(V, m_max, w)
                                else:
                                    E_pad_2d = _zeros_work_like(
                                        E_full,
                                        (layout["n_pad_total"], w),
                                        backend.name,
                                    )
                                    E_pad_2d[layout["dst_idx_dev"]] = (
                                        E_full[layout["perm_dev"]]
                                    )
                                    E_pad = E_pad_2d.reshape(V, m_max, w)
                                _run_padded_alpha(
                                    E_pad, spec, R_single_buf, T_buf,
                                    Rj_buf, Ri_buf, a_int, backend.name,
                                    meta, w, col_slice, t_tile)
                            else:
                                _run_unpadded_alpha(
                                    E_full, spec, a_int, backend.name,
                                    meta, col_slice, t_tile)
                        elif mode == "padded":
                            coeff = d_or_M[:, None] * UtY_tile
                            E_pad = backend.matmul(
                                U_pad, coeff).reshape(V, m_max, w)
                            _run_padded_alpha(
                                E_pad, spec, R_single_buf, T_buf,
                                Rj_buf, Ri_buf, a_int, backend.name,
                                meta, w, col_slice, t_tile)
                        else:
                            coeff = d_or_M[:, None] * UtY_tile
                            E_full = backend.matmul(U, coeff)
                            _run_unpadded_alpha(
                                E_full, spec, a_int, backend.name,
                                meta, col_slice, t_tile)

            def _score_stab64_batch_on_tile(
                    specs_64, Y_tile_64, UtY_tile_64, meta, w, col_slice,
                    t_tile):
                if used_cholesky:
                    for a_int, (mode, spec, M_mat64) in specs_64:
                        E_full64 = _work_matmul(
                            M_mat64, Y_tile_64, backend.name)
                        if mode == "padded_f64":
                            if layout["is_identity_equal"]:
                                E_pad64 = E_full64.reshape(V, m_max, w)
                            else:
                                E_pad64_2d = _zeros_work_like(
                                    E_full64, (layout["n_pad_total"], w),
                                    backend.name,
                                )
                                on_cpu_64 = _is_work_on_cpu(
                                    E_full64, backend.name)
                                p_idx = (
                                    layout["perm_np"] if on_cpu_64
                                    else layout["perm_dev"]
                                )
                                d_idx = (
                                    layout["dst_idx_np"] if on_cpu_64
                                    else layout["dst_idx_dev"]
                                )
                                E_pad64_2d[d_idx] = E_full64[p_idx]
                                E_pad64 = E_pad64_2d.reshape(V, m_max, w)
                            _run_padded_alpha(
                                E_pad64, spec, R_single_64, T_buf_64,
                                Rj_buf_64, Ri_buf_64, a_int, backend.name,
                                meta, w, col_slice, t_tile)
                        else:
                            _run_unpadded_alpha(
                                E_full64, spec, a_int, backend.name,
                                meta, col_slice, t_tile)
                else:
                    for a_int, (mode, spec, d_w64) in specs_64:
                        coeff64 = d_w64[:, None] * UtY_tile_64
                        if mode == "padded_f64":
                            E_pad64 = _work_matmul(
                                U_pad_64, coeff64, backend.name
                            ).reshape(V, m_max, w)
                            _run_padded_alpha(
                                E_pad64, spec, R_single_64, T_buf_64,
                                Rj_buf_64, Ri_buf_64, a_int, backend.name,
                                meta, w, col_slice, t_tile)
                        else:
                            E_full64 = _work_matmul(
                                U_64, coeff64, backend.name)
                            _run_unpadded_alpha(
                                E_full64, spec, a_int, backend.name,
                                meta, col_slice, t_tile)

            def _try_compress_for_batch(sub_idx):
                if u_pad_norms_64 is None:
                    return None
                d_mat_64 = (
                    alphas_np[sub_idx, None]
                    / (alphas_np[sub_idx, None] + ev_np[None, :])
                )
                factor = _try_compress_residual_filters(
                    d_mat_64, u_pad_norms_64, len(sub_idx), n_samples, eps,
                    U_pad, backend)
                if factor is None:
                    return None
                L_op, B_op, k_op = factor
                U_basis = (
                    B_op[:, None, :] * U_pad[None, :, :]
                ).reshape(k_op * layout["n_pad_total"], n_samples)
                return (L_op, U_basis, k_op)

            try:
                if not conservative or n_targets <= tile_size:
                    # Stream one alpha batch at a time so operator storage is
                    # strictly bounded by n_alphas_batch.
                    t_tile_all = None
                    if conservative:
                        t_tile_all = inner_scores_tile[:, :, :, :n_targets]
                        t_tile_all[:, :, :, :] = 0
                        if under_dev is not None:
                            t_tile_all[:, :, under_dev, :] = (
                                _UNDERREGULARIZED_SCORE
                            )

                    single_target_batch = n_targets <= n_targets_batch
                    if single_target_batch:
                        Y_single = backend.to_gpu(Y, device=device)
                        UtY_single = (
                            backend.matmul(U.T, Y_single)
                            if not used_cholesky else None
                        )
                        cached_UtY_full = UtY_single
                        Y_single_64 = (
                            _to_float64_work(Y_single, backend)
                            if len(stab64_indices) > 0 else None
                        )
                        UtY_single_64 = (
                            _work_matmul(U_64.T, Y_single_64, backend.name)
                            if (len(stab64_indices) > 0 and not used_cholesky)
                            else None
                        )
                    else:
                        Y_single = UtY_single = None
                        Y_single_64 = UtY_single_64 = None

                    def _iter_target_batches():
                        if single_target_batch:
                            yield (
                                0, n_targets, Y_single, UtY_single,
                                Y_single_64, UtY_single_64,
                            )
                        else:
                            for st in range(0, n_targets, n_targets_batch):
                                sp = min(st + n_targets_batch, n_targets)
                                Y_b = backend.to_gpu(
                                    Y[:, st:sp], device=device)
                                UtY_b = (
                                    backend.matmul(U.T, Y_b)
                                    if not used_cholesky else None
                                )
                                Y_b_64 = (
                                    _to_float64_work(Y_b, backend)
                                    if len(stab64_indices) > 0 else None
                                )
                                UtY_b_64 = (
                                    _work_matmul(U_64.T, Y_b_64, backend.name)
                                    if (len(stab64_indices) > 0
                                        and not used_cholesky)
                                    else None
                                )
                                yield st, sp, Y_b, UtY_b, Y_b_64, UtY_b_64

                    # 1. Zero-order asymptotic alphas.
                    if len(zero_indices) > 0:
                        for st, sp, Y_b, _, _, _ in _iter_target_batches():
                            bw = sp - st
                            for t0 in range(0, bw, tile_size):
                                t1 = min(t0 + tile_size, bw)
                                c_sl = slice(st + t0, st + t1)
                                meta = _prepare_tile_meta(Y_b, t0, t1)
                                _score_zero_on_tile(meta, c_sl, t_tile_all)

                    # 2. Direct float64 shared-pair fallback (kappa > 1e8).
                    if len(direct_indices) > 0:
                        _score_direct_fold_alphas(
                            K_raw=K_raw, direct_indices=direct_indices,
                            alphas_np=alphas_np, Y=Y, layout=layout,
                            fit_intercept=fit_intercept, is_l2=is_l2,
                            is_r2=is_r2, conservative=conservative,
                            score_func=score_func,
                            scores_mean_acc=scores_mean_acc, t_tile=t_tile_all,
                            inner_pos_j_for_i=inner_pos_j_for_i,
                            inner_pos_i_for_j=inner_pos_i_for_j,
                            col_range_start=0, col_range_stop=n_targets,
                            n_targets_batch=n_targets_batch,
                            Y_in_cpu=Y_in_cpu, device=device, backend=backend,
                            eps=eps)

                    # 3. Native-precision alphas, streamed per n_alphas_batch.
                    for ab0 in range(0, len(native_indices), n_alphas_batch):
                        sub_idx = native_indices[ab0:ab0 + n_alphas_batch]
                        b_chol = (
                            _build_batch_chol_dict(sub_idx)
                            if used_cholesky else None
                        )
                        specs_sub = [
                            _make_M_and_spec(int(a), False, b_chol)
                            for a in sub_idx
                        ]
                        del b_chol
                        factor = _try_compress_for_batch(sub_idx)
                        if factor is not None:
                            k_op = factor[2]
                            Z_Basis_buf = _empty_work_like(
                                gammas,
                                (k_op * layout["n_pad_total"], tile_size),
                                backend.name,
                            )
                            E_all_buf = _empty_work_like(
                                gammas,
                                (len(sub_idx),
                                 layout["n_pad_total"] * tile_size),
                                backend.name,
                            )
                        else:
                            Z_Basis_buf = E_all_buf = None
                        for st, sp, Y_b, UtY_b, _, _ in _iter_target_batches():
                            bw = sp - st
                            for t0 in range(0, bw, tile_size):
                                t1 = min(t0 + tile_size, bw)
                                w = t1 - t0
                                c_sl = slice(st + t0, st + t1)
                                meta = _prepare_tile_meta(Y_b, t0, t1)
                                UtY_tile = (
                                    UtY_b[:, t0:t1]
                                    if UtY_b is not None else None
                                )
                                _score_native_batch_on_tile(
                                    sub_idx, specs_sub, factor, Z_Basis_buf,
                                    E_all_buf, UtY_tile, meta, w, c_sl,
                                    t_tile_all)
                        del specs_sub, factor, Z_Basis_buf, E_all_buf

                    # 4. Float64-stabilized alphas, streamed per n_alphas_batch.
                    for ab0 in range(0, len(stab64_indices), n_alphas_batch):
                        sub_64 = stab64_indices[ab0:ab0 + n_alphas_batch]
                        b_chol64 = (
                            _build_batch_chol_dict(sub_64)
                            if used_cholesky else None
                        )
                        specs_64 = [
                            (int(a), _make_M_and_spec(int(a), True, b_chol64))
                            for a in sub_64
                        ]
                        del b_chol64
                        for (st, sp, Y_b, _, Y_b_64,
                             UtY_b_64) in _iter_target_batches():
                            bw = sp - st
                            for t0 in range(0, bw, tile_size):
                                t1 = min(t0 + tile_size, bw)
                                w = t1 - t0
                                c_sl = slice(st + t0, st + t1)
                                meta = _prepare_tile_meta(Y_b, t0, t1)
                                Y_t_64 = Y_b_64[:, t0:t1]
                                UtY_t_64 = (
                                    UtY_b_64[:, t0:t1]
                                    if UtY_b_64 is not None else None
                                )
                                _score_stab64_batch_on_tile(
                                    specs_64, Y_t_64, UtY_t_64, meta, w,
                                    c_sl, t_tile_all)
                        del specs_64

                    if conservative:
                        c_all = slice(0, n_targets)
                        for i_f in range(V):
                            _update_conservative_tile(
                                i_f, c_all, t_tile_all[i_f], alphas,
                                log_alphas_dev, under_bias_dev, gamma, ii, eps,
                                current_best_scores, best_gammas, best_alphas,
                                best_gamma_indices, best_alpha_indices,
                                cv_scores, backend)
                    del Y_single, UtY_single, Y_single_64, UtY_single_64
                else:
                    # Multi-tile conservative=True: cache operators across
                    # tiles whenever n_alphas_batch covers the active alphas,
                    # and otherwise stream alpha batches per tile to honor the
                    # requested operator memory bound.
                    direct_pair_cache = (
                        _prepare_direct_pair_cache(
                            K_raw, layout, fit_intercept, backend, eps=eps)
                        if len(direct_indices) > 0 else None
                    )
                    native_slices = [
                        native_indices[ab0:ab0 + n_alphas_batch]
                        for ab0 in range(
                            0, len(native_indices), n_alphas_batch)
                    ]
                    native_factors = [
                        _try_compress_for_batch(sub_idx)
                        for sub_idx in native_slices
                    ]
                    max_k_op = max(
                        (f[2] for f in native_factors if f is not None),
                        default=0,
                    )
                    max_ca_f = max(
                        (len(s) for s, f in zip(native_slices, native_factors)
                         if f is not None),
                        default=0,
                    )
                    if max_k_op > 0:
                        Z_Basis_buf = _empty_work_like(
                            gammas,
                            (max_k_op * layout["n_pad_total"], tile_size),
                            backend.name,
                        )
                        E_all_buf = _empty_work_like(
                            gammas,
                            (max_ca_f, layout["n_pad_total"] * tile_size),
                            backend.name,
                        )
                    else:
                        Z_Basis_buf = E_all_buf = None

                    cached_specs_sub = None
                    if len(native_slices) == 1:
                        sub_only = native_slices[0]
                        b_chol = (
                            _build_batch_chol_dict(sub_only)
                            if used_cholesky else None
                        )
                        cached_specs_sub = [
                            _make_M_and_spec(int(a), False, b_chol)
                            for a in sub_only
                        ]
                        del b_chol

                    stab64_slices = [
                        stab64_indices[ab0:ab0 + n_alphas_batch]
                        for ab0 in range(
                            0, len(stab64_indices), n_alphas_batch)
                    ]
                    cached_specs_64 = None
                    if len(stab64_slices) == 1:
                        sub_64_only = stab64_slices[0]
                        b_chol64 = (
                            _build_batch_chol_dict(sub_64_only)
                            if used_cholesky else None
                        )
                        cached_specs_64 = [
                            (int(a), _make_M_and_spec(int(a), True, b_chol64))
                            for a in sub_64_only
                        ]
                        del b_chol64

                    for st in range(0, n_targets, n_targets_batch):
                        sp = min(st + n_targets_batch, n_targets)
                        Y_b = backend.to_gpu(Y[:, st:sp], device=device)
                        UtY_b = (
                            backend.matmul(U.T, Y_b)
                            if not used_cholesky else None
                        )
                        Y_b_64 = (
                            _to_float64_work(Y_b, backend)
                            if len(stab64_indices) > 0 else None
                        )
                        UtY_b_64 = (
                            _work_matmul(U_64.T, Y_b_64, backend.name)
                            if (len(stab64_indices) > 0 and not used_cholesky)
                            else None
                        )
                        bw = sp - st
                        for t0 in range(0, bw, tile_size):
                            t1 = min(t0 + tile_size, bw)
                            w = t1 - t0
                            c_sl = slice(st + t0, st + t1)
                            t_tile = inner_scores_tile[:, :, :, :w]
                            t_tile[:, :, :, :] = 0
                            if under_dev is not None:
                                t_tile[:, :, under_dev, :] = (
                                    _UNDERREGULARIZED_SCORE
                                )
                            meta = _prepare_tile_meta(Y_b, t0, t1)
                            _score_zero_on_tile(meta, c_sl, t_tile)
                            if len(direct_indices) > 0:
                                _score_direct_fold_alphas(
                                    K_raw=K_raw, direct_indices=direct_indices,
                                    alphas_np=alphas_np, Y=Y, layout=layout,
                                    fit_intercept=fit_intercept, is_l2=is_l2,
                                    is_r2=is_r2, conservative=True,
                                    score_func=score_func,
                                    scores_mean_acc=scores_mean_acc,
                                    t_tile=t_tile,
                                    inner_pos_j_for_i=inner_pos_j_for_i,
                                    inner_pos_i_for_j=inner_pos_i_for_j,
                                    col_range_start=c_sl.start,
                                    col_range_stop=c_sl.stop,
                                    n_targets_batch=w,
                                    Y_in_cpu=Y_in_cpu, device=device,
                                    backend=backend, eps=eps,
                                    pair_cache=direct_pair_cache)
                            UtY_tile = (
                                UtY_b[:, t0:t1] if UtY_b is not None else None
                            )
                            for ab_i, sub_idx in enumerate(native_slices):
                                factor = native_factors[ab_i]
                                if cached_specs_sub is not None:
                                    specs_sub = cached_specs_sub
                                else:
                                    b_chol = (
                                        _build_batch_chol_dict(sub_idx)
                                        if used_cholesky else None
                                    )
                                    specs_sub = [
                                        _make_M_and_spec(int(a), False, b_chol)
                                        for a in sub_idx
                                    ]
                                    del b_chol
                                _score_native_batch_on_tile(
                                    sub_idx, specs_sub, factor, Z_Basis_buf,
                                    E_all_buf, UtY_tile, meta, w, c_sl, t_tile)
                                if cached_specs_sub is None:
                                    del specs_sub
                            if len(stab64_slices) > 0:
                                Y_t_64 = Y_b_64[:, t0:t1]
                                UtY_t_64 = (
                                    UtY_b_64[:, t0:t1]
                                    if UtY_b_64 is not None else None
                                )
                                for sub_64 in stab64_slices:
                                    if cached_specs_64 is not None:
                                        specs_64 = cached_specs_64
                                    else:
                                        b_chol64 = (
                                            _build_batch_chol_dict(sub_64)
                                            if used_cholesky else None
                                        )
                                        specs_64 = [
                                            (int(a),
                                             _make_M_and_spec(
                                                 int(a), True, b_chol64))
                                            for a in sub_64
                                        ]
                                        del b_chol64
                                    _score_stab64_batch_on_tile(
                                        specs_64, Y_t_64, UtY_t_64, meta, w,
                                        c_sl, t_tile)
                                    if cached_specs_64 is None:
                                        del specs_64
                            for i_f in range(V):
                                _update_conservative_tile(
                                    i_f, c_sl, t_tile[i_f], alphas,
                                    log_alphas_dev, under_bias_dev, gamma, ii,
                                    eps, current_best_scores, best_gammas,
                                    best_alphas, best_gamma_indices,
                                    best_alpha_indices, cv_scores, backend)
                        del Y_b, UtY_b, Y_b_64, UtY_b_64
                    del (
                        direct_pair_cache, native_factors, Z_Basis_buf,
                        E_all_buf, cached_specs_sub, cached_specs_64,
                    )
                break
            except _CholeskyFallback:
                used_cholesky = False
                continue

        # Select best alpha per outer fold and update winning hyperparameters.
        improved_per_fold = [None] * V
        chosen_alpha_idx_per_fold = [None] * V

        if not conservative:
            scores_mean_cast = backend.asarray(scores_mean_acc, dtype=dtype)
            slope = (log_alphas_dev * 1e-10)[None, :, None]
            scores_with_slope = scores_mean_cast + slope

            if local_alpha:
                alphas_argmax = backend.argmax(scores_with_slope, 1)
                for i_f in range(V):
                    best_sc_i = backend.apply_argmax(
                        scores_with_slope[i_f], alphas_argmax[i_f], 0)
                    cv_scores[i_f, ii, :] = backend.to_cpu(best_sc_i)
                    mask_i = best_sc_i > current_best_scores[i_f] + eps
                    if backend.any(mask_i):
                        current_best_scores[i_f, mask_i] = best_sc_i[mask_i]
                        best_gammas[i_f][:, mask_i] = gamma[:, None]
                        best_alphas[i_f, mask_i] = (
                            alphas[alphas_argmax[i_f, mask_i]]
                        )
                        mask_i_np = np.asarray(
                            backend.to_numpy(mask_i), dtype=bool)
                        best_gamma_indices[i_f, mask_i_np] = ii
                        improved_per_fold[i_f] = np.flatnonzero(mask_i_np)
                        chosen_alpha_idx_per_fold[i_f] = np.asarray(
                            backend.to_numpy(alphas_argmax[i_f]),
                            dtype=np.int64,
                        )[improved_per_fold[i_f]]
            else:
                mean_over_targets = scores_with_slope.mean(2)
                global_argmax = backend.argmax(mean_over_targets, 1)
                for i_f in range(V):
                    a_win = int(backend.to_numpy(global_argmax[i_f]).item())
                    best_sc_i = scores_with_slope[i_f, a_win]
                    cv_scores[i_f, ii, :] = backend.to_cpu(best_sc_i)
                    if bool(best_sc_i.mean()
                            > current_best_scores[i_f].mean() + eps):
                        current_best_scores[i_f, :] = best_sc_i
                        best_gammas[i_f, :, :] = gamma[:, None]
                        best_alphas[i_f, :] = alphas[a_win]
                        best_gamma_indices[i_f, :] = ii
                        improved_per_fold[i_f] = np.arange(
                            n_targets, dtype=np.int64)
                        chosen_alpha_idx_per_fold[i_f] = np.full(
                            n_targets, a_win, dtype=np.int64)
        else:
            for i_f in range(V):
                upd_cols = np.flatnonzero(best_gamma_indices[i_f] == ii)
                if len(upd_cols) > 0:
                    improved_per_fold[i_f] = upd_cols
                    chosen_alpha_idx_per_fold[i_f] = (
                        best_alpha_indices[i_f, upd_cols]
                    )

        # Fast in-loop joint outer test prediction capture (zero extra eigh).
        if not need_post_weights and any(
                imp is not None for imp in improved_per_fold):
            _capture_joint_oof_for_candidate(
                improved_per_fold=improved_per_fold,
                chosen_alpha_idx_per_fold=chosen_alpha_idx_per_fold,
                alphas=alphas,
                alphas_np=alphas_np,
                under_mask=under_mask,
                zero_mask=zero_mask,
                direct_mask=direct_mask,
                stab64_mask=stab64_mask,
                used_cholesky=used_cholesky,
                K_raw=K_raw,
                K_work=chol_K_g if used_cholesky else K_work,
                r_c=r_c,
                r_c_64=r_c_64,
                s_K=s_K,
                is_float32=is_float32,
                dtype=dtype,
                chol_K_64=chol_K_64,
                chol_ws=chol_ws,
                chol_eye_n=chol_eye_n,
                ev=ev,
                ev_np=ev_np,
                U=U,
                U_64=U_64,
                cached_UtY_full=cached_UtY_full,
                outer_fold_M_ii_inv=outer_fold_M_ii_inv,
                Y=Y,
                oof_joint=oof_joint,
                intercept=intercept,
                fit_intercept=fit_intercept,
                layout=layout,
                n_targets_batch_refit=n_targets_batch_refit,
                Y_in_cpu=Y_in_cpu,
                device=device,
                backend=backend,
                eps=eps,
            )

        ev = U_raw = U = U_pad = U_64 = U_pad_64 = None
        K_raw = K_work = r_c = r_c_64 = None
        chol_K_g = chol_K_64 = chol_ws = chol_eye_n = None
        cached_UtY_full = outer_fold_M_ii_inv = None

    scores_mean_acc = None
    # End of main loop
    ###########################################################################

    best_alphas_np = np.asarray(
        backend.to_numpy(best_alphas), dtype=np.float64)
    valid_ba_np = np.isfinite(best_alphas_np) & (best_alphas_np > 0)
    if np.all(valid_ba_np):
        deltas = backend.log(best_gammas) - backend.log(
            best_alphas[:, None, :])
    else:
        log_ba_np = np.full(best_alphas_np.shape, np.inf, dtype=np.float64)
        log_ba_np[valid_ba_np] = np.log(best_alphas_np[valid_ba_np])
        log_ba = backend.asarray_like(log_ba_np, best_alphas)
        deltas = backend.log(best_gammas) - log_ba[:, None, :]

    if not need_post_weights:
        # Score joint out-of-fold predictions per outer fold.
        test_scores = backend.zeros_like(gammas, shape=(V, n_targets))
        for i_f in range(V):
            f_y = layout["folds_y"][i_f]
            for start in range(0, n_targets, n_targets_batch):
                stop = min(start + n_targets_batch, n_targets)
                b_sl = slice(start, stop)
                Yi = _slice_y_rows(Y, f_y, b_sl, device, backend)
                Yhat_i = _slice_y_rows(oof_joint, f_y, b_sl, device, backend)
                test_scores[i_f, b_sl] = outer_score_func(Yi, Yhat_i)
        predictions = oof_joint if return_predictions else None
    else:
        test_scores, predictions = _compute_post_loop_outer_outputs(
            Ks=Ks,
            Ks_flat=Ks_flat,
            Ks_in_cpu=Ks_in_cpu,
            Xs=Xs,
            Y=Y,
            Y_in_cpu=Y_in_cpu,
            gammas=gammas,
            best_gamma_indices=best_gamma_indices,
            best_alphas=best_alphas,
            deltas=deltas,
            layout=layout,
            fit_intercept=fit_intercept,
            split=split,
            return_predictions=return_predictions,
            return_weights=return_weights,
            outer_weights=outer_weights,
            intercept=intercept,
            outer_score_func=outer_score_func,
            diagonalize_method=diagonalize_method,
            n_targets_batch_refit=n_targets_batch_refit,
            eps=eps,
            is_float32=is_float32,
            pred_device=pred_device,
            device=device,
            backend=backend,
        )

    results = [deltas, test_scores, cv_scores]
    if return_predictions:
        results.append(predictions)
    if return_weights is not None:
        results.append(outer_weights)
    if return_alphas:
        results.append(best_alphas)
    if fit_intercept:
        results.append(intercept)
    return results


def _to_numpy_scalar(val):
    if hasattr(val, "detach"):
        return val.detach().cpu().item()
    if hasattr(val, "get"):  # pragma: no cover
        return float(val.get())
    return float(np.asarray(val).item())


def _select_best_alphas_conservative_nested(
        scores_fold_tile, log_alphas_dev, under_bias_dev, backend):
    """Select conservative per-target alphas with masked finite log slope."""
    scores_mean = backend.mean_float64(scores_fold_tile, axis=0)
    scores_mean = scores_mean + (log_alphas_dev * 1e-10)[:, None]
    alphas_argmax = backend.argmax(scores_mean, 0)

    scores_std = scores_fold_tile.std(0)
    to_beat = backend.apply_argmax(
        scores_mean - scores_std, alphas_argmax, 0)
    does_beat = backend.asarray(scores_mean > to_beat, dtype="float32")
    bias = backend.asarray(log_alphas_dev, dtype="float32") * 1e-4
    if under_bias_dev is not None:
        bias = bias + under_bias_dev
    does_beat = does_beat + bias[:, None]
    alphas_argmax = backend.argmax(does_beat, 0)
    best_scores_mean = backend.apply_argmax(scores_mean, alphas_argmax, 0)
    return alphas_argmax, best_scores_mean


def _update_conservative_tile(
        i_f, col_slice, scores_fold_tile, alphas, log_alphas_dev,
        under_bias_dev, gamma, ii, eps, current_best_scores, best_gammas,
        best_alphas, best_gamma_indices, best_alpha_indices, cv_scores,
        backend):
    """Select conservative alphas on one outer fold's target tile."""
    alphas_argmax, cv_scores_sub = _select_best_alphas_conservative_nested(
        scores_fold_tile, log_alphas_dev, under_bias_dev, backend)
    cv_scores[i_f, ii, col_slice] = backend.to_cpu(cv_scores_sub)
    cur_best = current_best_scores[i_f, col_slice]
    mask = cv_scores_sub > cur_best + eps
    if backend.any(mask):
        cur_best_upd = backend.copy(cur_best)
        cur_best_upd[mask] = cv_scores_sub[mask]
        current_best_scores[i_f, col_slice] = cur_best_upd

        bg_sub = backend.copy(best_gammas[i_f, :, col_slice])
        bg_sub[:, mask] = gamma[:, None]
        best_gammas[i_f, :, col_slice] = bg_sub

        ba_sub = backend.copy(best_alphas[i_f, col_slice])
        ba_sub[mask] = alphas[alphas_argmax[mask]]
        best_alphas[i_f, col_slice] = ba_sub

        mask_np = np.asarray(backend.to_numpy(mask), dtype=bool)
        argmax_np = np.asarray(backend.to_numpy(alphas_argmax), dtype=np.int64)
        best_gamma_indices[i_f, col_slice][mask_np] = ii
        best_alpha_indices[i_f, col_slice][mask_np] = argmax_np[mask_np]


def _capture_joint_oof_for_candidate(
        improved_per_fold, chosen_alpha_idx_per_fold, alphas, alphas_np,
        under_mask, zero_mask, direct_mask, stab64_mask, used_cholesky,
        K_raw, K_work, r_c, r_c_64, s_K, is_float32, dtype, chol_K_64,
        chol_ws, chol_eye_n, ev, ev_np, U, U_64, cached_UtY_full,
        outer_fold_M_ii_inv, Y, oof_joint, intercept, fit_intercept, layout,
        n_targets_batch_refit, Y_in_cpu, device, backend, eps=None):
    """Compute Y_i - R_i^{(-i)} for targets whose inner CV improved on gamma."""
    V = layout["n_splits"]
    n_samples = Y.shape[0]
    fold_sizes = layout["fold_sizes"]
    chol_cache = {}
    K_raw_64 = None
    Ut_rc = (
        backend.matmul(U.T, r_c)
        if (fit_intercept and not used_cholesky and U is not None) else None
    )
    Ut_rc_64 = (
        _work_matmul(U_64.T, r_c_64, backend.name)
        if (fit_intercept and not used_cholesky and U_64 is not None) else None
    )

    def _get_chol_M(a_int):
        if a_int not in chol_cache:
            a_val = float(alphas_np[a_int])
            m_dict = _build_cholesky_M_dict(
                K_work, np.array([a_val], dtype=np.float64), s_K, is_float32,
                dtype, device, backend, center_M=fit_intercept,
                check_psd=False, K_64_cached=chol_K_64, ws_cached=chol_ws,
                eye_n_cached=chol_eye_n, already_gauged=True)
            chol_cache[a_int] = m_dict[a_val][0]
        return chol_cache[a_int]

    for i_f in range(V):
        cols_all = improved_per_fold[i_f]
        if cols_all is None or len(cols_all) == 0:
            continue
        a_idx_all = chosen_alpha_idx_per_fold[i_f]
        ni = int(fold_sizes[i_f])
        f_np = layout["folds_np"][i_f]
        f_dev = layout["folds_dev"][i_f]
        f_y = layout["folds_y"][i_f]
        tr_np = layout["trains_np"][i_f]
        tr_dev = layout["trains_dev"][i_f]

        direct_fold_cache = None

        for b0 in range(0, len(cols_all), n_targets_batch_refit):
            b1 = min(b0 + n_targets_batch_refit, len(cols_all))
            cols_b = cols_all[b0:b1]
            a_idx_b = a_idx_all[b0:b1]
            cols_y = (
                cols_b if Y_in_cpu else backend.to_gpu(cols_b, device=device)
            )
            Y_sub = backend.to_gpu(Y[:, cols_y], device=device)
            Yi_sub = Y_sub[f_dev]
            Yhat_i = backend.zeros_like(Yi_sub)
            b0_out = (
                backend.zeros_like(Yi_sub, shape=(len(cols_b), ), device="cpu")
                if fit_intercept else None
            )

            UtY_sub = None
            if not used_cholesky:
                if cached_UtY_full is not None:
                    cols_dev = backend.to_gpu(cols_b, device=device)
                    UtY_sub = cached_UtY_full[:, cols_dev]
                else:
                    UtY_sub = backend.matmul(U.T, Y_sub)

            for a_u in np.unique(a_idx_b):
                a_int = int(a_u)
                rel_np = np.flatnonzero(a_idx_b == a_int)
                rel_dev = (
                    rel_np if backend.name == "numpy"
                    else backend.to_gpu(rel_np, device=device)
                )
                Yi_u = Yi_sub[:, rel_dev]

                if under_mask[a_int]:
                    Yhat_i[:, rel_dev] = 0
                    continue

                if zero_mask[a_int]:
                    if fit_intercept:
                        Ytr_mean = Y_sub[tr_dev][:, rel_dev].mean(0)
                        Yhat_i[:, rel_dev] = Ytr_mean[None, :]
                        b0_out[rel_np] = backend.to_cpu(Ytr_mean)
                    else:
                        Yhat_i[:, rel_dev] = 0
                    continue

                if direct_mask[a_int]:
                    if K_raw_64 is None:
                        K_raw_64 = _to_float64_work(K_raw, backend)
                    on_cpu_64 = _is_work_on_cpu(K_raw_64, backend.name)
                    dev_64 = getattr(K_raw_64, "device", None)
                    tr_64 = (
                        tr_np if on_cpu_64
                        else backend.to_gpu(tr_np, device=dev_64)
                    )
                    f_64 = (
                        f_np if on_cpu_64
                        else backend.to_gpu(f_np, device=dev_64)
                    )
                    if direct_fold_cache is None:
                        K_tt = K_raw_64[tr_64][:, tr_64]
                        K_st = K_raw_64[f_64][:, tr_64]
                        r_tr_64 = None
                        if fit_intercept:
                            r_tr_64 = K_tt.mean(0)
                            r_all = r_tr_64.mean()
                            K_tt = (
                                K_tt - r_tr_64[:, None] - r_tr_64[None, :]
                                + r_all
                            )
                            K_tt = 0.5 * (K_tt + K_tt.T)
                            K_st = (
                                K_st - K_st.mean(1)[:, None]
                                - r_tr_64[None, :] + r_all
                            )
                        ev_tr, min_ev_raw, V_tr = _eigh_work_64(
                            K_tt, backend.name, eps=eps, filter_nullspace=True)
                        if fit_intercept:
                            V_tr = V_tr - V_tr.mean(0)[None, :]
                        direct_fold_cache = (
                            ev_tr, min_ev_raw, V_tr, K_st, r_tr_64, tr_64)
                    (ev_tr, min_ev_raw, V_tr, K_st,
                     r_tr_64, tr_64) = direct_fold_cache
                    alpha_f = float(alphas_np[a_int])
                    if min_ev_raw < 0.0 and alpha_f < -2.0 * min_ev_raw:
                        Yhat_i[:, rel_dev] = 0
                        continue
                    Y_u_64 = _to_float64_work(Y_sub[:, rel_dev], backend)
                    Y_tr_64 = Y_u_64[tr_64]
                    if fit_intercept:
                        y_tr_mean = Y_tr_64.mean(0)
                        Y_tr_c = Y_tr_64 - y_tr_mean[None, :]
                    else:
                        y_tr_mean = None
                        Y_tr_c = Y_tr_64
                    VtY_tr = _work_matmul(V_tr.T, Y_tr_c, backend.name)
                    w_tr_64 = _work_matmul(
                        V_tr, VtY_tr / (alpha_f + ev_tr)[:, None],
                        backend.name)
                    if fit_intercept:
                        w_tr_64 = w_tr_64 - w_tr_64.mean(0)[None, :]
                    pred_i_64 = _work_matmul(K_st, w_tr_64, backend.name)
                    if fit_intercept:
                        pred_i_64 = pred_i_64 + y_tr_mean[None, :]
                        b0_64 = (
                            y_tr_mean
                            - _work_matmul(
                                r_tr_64[None, :], w_tr_64, backend.name)[0]
                        )
                        b0_out[rel_np] = backend.to_cpu(
                            backend.asarray(b0_64, dtype=Yi_u.dtype))
                    Yhat_i[:, rel_dev] = backend.asarray(
                        pred_i_64, dtype=Yi_u.dtype, device=device)
                    continue

                M_ii_inv_entry = outer_fold_M_ii_inv[a_int]
                if layout["use_padded_batch"]:
                    M_ii_inv = M_ii_inv_entry[i_f, :ni, :ni]
                else:
                    M_ii_inv = M_ii_inv_entry[i_f]

                if used_cholesky and stab64_mask[a_int]:
                    M_mat64 = _get_chol_M(a_int)
                    on_cpu_64 = _is_work_on_cpu(M_mat64, backend.name)
                    f_64 = f_np if on_cpu_64 else f_dev
                    Y_u_64 = _to_float64_work(Y_sub[:, rel_dev], backend)
                    E_i_64 = _work_matmul(M_mat64[f_64], Y_u_64, backend.name)
                    R_i_64 = _work_matmul(M_ii_inv, E_i_64, backend.name)
                    R_i = backend.asarray(
                        R_i_64, dtype=Yi_u.dtype, device=device)
                    Yhat_i[:, rel_dev] = Yi_u - R_i
                    if fit_intercept:
                        alpha_f = float(alphas_np[a_int])
                        b0_tilde = (
                            Y_u_64.sum(0) - R_i_64.sum(0)
                        ) / float(n_samples)
                        q_c_64 = _work_matmul(M_mat64, r_c_64, backend.name)
                        b0_64 = b0_tilde - (
                            _work_matmul(
                                q_c_64[None, :], Y_u_64, backend.name)[0]
                            - _work_matmul(
                                q_c_64[f_64][None, :], R_i_64, backend.name)[0]
                        ) / alpha_f
                        b0_out[rel_np] = backend.to_cpu(
                            backend.asarray(b0_64, dtype=Yi_u.dtype))
                elif used_cholesky:
                    M_mat = _get_chol_M(a_int)
                    Y_u = Y_sub[:, rel_dev]
                    E_i = backend.matmul(M_mat[f_dev], Y_u)
                    R_i = backend.matmul(M_ii_inv, E_i)
                    Yhat_i[:, rel_dev] = Yi_u - R_i
                    if fit_intercept:
                        a_dev = alphas[a_int]
                        b0_tilde = (Y_u.sum(0) - R_i.sum(0)) / float(n_samples)
                        q_c = backend.matmul(M_mat, r_c)
                        b0_val = b0_tilde - (
                            backend.matmul(q_c[None, :], Y_u)[0]
                            - backend.matmul(q_c[f_dev][None, :], R_i)[0]
                        ) / a_dev
                        b0_out[rel_np] = backend.to_cpu(b0_val)
                elif stab64_mask[a_int]:
                    alpha_f = float(alphas_np[a_int])
                    d_vec = alpha_f / (alpha_f + ev_np)
                    if backend.name in ("torch", "torch_cuda", "torch_mps"):
                        import torch
                        d_w = torch.as_tensor(
                            d_vec, dtype=torch.float64, device=U_64.device)
                    elif backend.name == "cupy":  # pragma: no cover
                        import cupy
                        d_w = cupy.asarray(d_vec, dtype=cupy.float64)
                    else:
                        d_w = d_vec
                    on_cpu_64 = _is_work_on_cpu(U_64, backend.name)
                    f_64 = f_np if on_cpu_64 else f_dev
                    U_i_64 = U_64[f_64]
                    Y_u_64 = _to_float64_work(Y_sub[:, rel_dev], backend)
                    UtY_u_64 = _work_matmul(U_64.T, Y_u_64, backend.name)
                    coeff = d_w[:, None] * UtY_u_64
                    E_i_64 = _work_matmul(U_i_64, coeff, backend.name)
                    R_i_64 = _work_matmul(M_ii_inv, E_i_64, backend.name)
                    R_i = backend.asarray(
                        R_i_64, dtype=Yi_u.dtype, device=device)
                    Yhat_i[:, rel_dev] = Yi_u - R_i
                    if fit_intercept:
                        b0_tilde = (
                            Y_u_64.sum(0) - R_i_64.sum(0)
                        ) / float(n_samples)
                        q_c_64 = _work_matmul(
                            U_64, d_w * Ut_rc_64, backend.name)
                        b0_64 = b0_tilde - (
                            _work_matmul(
                                q_c_64[None, :], Y_u_64, backend.name)[0]
                            - _work_matmul(
                                q_c_64[f_64][None, :], R_i_64, backend.name)[0]
                        ) / alpha_f
                        b0_out[rel_np] = backend.to_cpu(
                            backend.asarray(b0_64, dtype=Yi_u.dtype))
                else:
                    a_dev = alphas[a_int]
                    d_w = a_dev / (a_dev + ev)
                    U_i = U[f_dev]
                    UtY_u = UtY_sub[:, rel_dev]
                    coeff = d_w[:, None] * UtY_u
                    E_i = backend.matmul(U_i, coeff)
                    R_i = backend.matmul(M_ii_inv, E_i)
                    Yhat_i[:, rel_dev] = Yi_u - R_i
                    if fit_intercept:
                        Y_u = Y_sub[:, rel_dev]
                        b0_tilde = (Y_u.sum(0) - R_i.sum(0)) / float(n_samples)
                        q_c = backend.matmul(U, d_w * Ut_rc)
                        b0_val = b0_tilde - (
                            backend.matmul(q_c[None, :], Y_u)[0]
                            - backend.matmul(q_c[f_dev][None, :], R_i)[0]
                        ) / a_dev
                        b0_out[rel_np] = backend.to_cpu(b0_val)

            if Y_in_cpu:
                oof_joint[f_np[:, None], cols_b[None, :]] = (
                    backend.to_cpu(Yhat_i)
                )
            else:
                cols_dev = backend.to_gpu(cols_b, device=device)
                if isinstance(f_y, slice):
                    oof_joint[f_y, cols_dev] = Yhat_i
                else:
                    oof_joint[f_dev[:, None], cols_dev[None, :]] = Yhat_i

            if fit_intercept:
                cols_cpu = (
                    cols_b if backend.name == "numpy"
                    else backend.asarray(cols_b, device="cpu")
                )
                intercept[i_f, cols_cpu] = b0_out

            del Y_sub, Yi_sub, Yhat_i, UtY_sub
    chol_cache.clear()
    return n_samples


def _compute_post_loop_outer_outputs(
        Ks, Ks_flat, Ks_in_cpu, Xs, Y, Y_in_cpu, gammas, best_gamma_indices,
        best_alphas, deltas, layout, fit_intercept, split, return_predictions,
        return_weights, outer_weights, intercept, outer_score_func,
        diagonalize_method, n_targets_batch_refit, eps, is_float32,
        pred_device, device, backend):
    """Compute outer-fold weights, split predictions, and outer test scores.

    Groups across outer folds by unique winning ``gamma`` candidate so each
    winning kernel weight vector is decomposed only once on the full dataset,
    then obtains each outer fold's exact held-out weights via:
        R_i^{(-i)} = M_{ii}^{-1} (M Y)_i
        W^{(-i)}   = M (Y - E_i R_i^{(-i)})
    (scaled by ``alpha`` to match ``deltas = log(gamma / alpha)``).
    """
    V = layout["n_splits"]
    n_kernels = Ks.shape[0]
    n_samples, n_targets = Y.shape
    dtype = gammas.dtype

    if split:
        test_scores = backend.zeros_like(
            gammas, shape=(V, n_kernels, n_targets))
    else:
        test_scores = backend.zeros_like(gammas, shape=(V, n_targets))

    predictions = None
    if return_predictions:
        pred_shape = (
            (n_kernels, n_samples, n_targets) if split
            else (n_samples, n_targets)
        )
        predictions = backend.full_like(
            gammas, fill_value=backend.nan, shape=pred_shape,
            device=pred_device)

    valid_mask = best_gamma_indices >= 0
    if not np.any(valid_mask):
        if predictions is not None:
            predictions[:] = 0
        return test_scores, predictions

    if return_weights == "primal":
        Xs_cpu_T = [backend.to_cpu(X_k).T for X_k in Xs]
        feat_bounds = np.concatenate(
            [[0], np.cumsum([X_k.shape[1] for X_k in Xs])])
        feat_slices = [
            slice(int(s), int(e))
            for s, e in zip(feat_bounds[:-1], feat_bounds[1:])
        ]
    else:
        Xs_cpu_T = feat_slices = None

    unique_winners = np.unique(best_gamma_indices[valid_mask])
    eig_method = (
        "svd" if diagonalize_method == "svd" else "eigh"
    )

    for ii in unique_winners:
        gamma_vec = gammas[int(ii)]
        if Ks_in_cpu:
            K_raw = backend.to_gpu(
                backend.matmul(backend.to_cpu(gamma_vec), Ks_flat).reshape(
                    n_samples, n_samples),
                device=device,
            )
        else:
            K_raw = backend.matmul(gamma_vec, Ks_flat).reshape(
                n_samples, n_samples)

        if fit_intercept:
            K_work, r_c, r_c_64 = _center_kernel_for_intercept(
                K_raw, dtype, device, backend)
        else:
            K_work = K_raw
            r_c = r_c_64 = None

        win_alphas_list = []
        for i_f in range(V):
            t_idx = np.flatnonzero(best_gamma_indices[i_f] == int(ii))
            if len(t_idx) > 0:
                a_f = np.asarray(
                    backend.to_numpy(best_alphas[i_f]), dtype=np.float64
                )[t_idx]
                win_alphas_list.append(a_f)
        all_win_a = (
            np.unique(np.concatenate(win_alphas_list))
            if len(win_alphas_list) > 0 else np.empty(0, dtype=np.float64)
        )
        alphas_pos_ii = bool(
            len(all_win_a) > 0
            and np.all(np.isfinite(all_win_a))
            and np.all(all_win_a > 0)
        )

        used_post_chol = False
        need_f64_post_eigh = False
        post_chol_dict = None
        if is_float32 or (
                diagonalize_method in ("cholesky", "auto")
                and alphas_pos_ii):
            s_K_est = _safe_frobenius_norm(K_work)
            z_thresh_est = (
                _NEUMANN_THRESHOLD_FACTOR * s_K_est / eps
                if s_K_est > 0.0 else np.inf
            )
            pos_win_a = all_win_a[
                (all_win_a > 0)
                & np.isfinite(all_win_a)
                & (all_win_a < z_thresh_est)
            ]
            need_f64_post_eigh = bool(
                is_float32
                and eig_method != "svd"
                and len(pos_win_a) > 0
                and s_K_est > 0.0
                and ((s_K_est + float(np.min(pos_win_a)))
                     / float(np.min(pos_win_a))
                     > _FLOAT32_STABILIZE_KAPPA)
            )
            if diagonalize_method in ("cholesky", "auto") and alphas_pos_ii:
                active_win_a = all_win_a[all_win_a < z_thresh_est]
                if _should_try_cholesky_nested(
                        diagonalize_method, alphas_pos_ii, active_win_a,
                        s_K_est, n_samples, is_float32, backend.name):
                    post_chol_dict = _build_cholesky_M_dict(
                        K_work, active_win_a, s_K_est, is_float32, dtype,
                        device, backend, center_M=fit_intercept)
                    if post_chol_dict is not None:
                        used_post_chol = True
                        s_K = s_K_est
                        zero_order_thresh = z_thresh_est
                        ev = ev_np = U_raw = U = None
                        too_small_thresh = None
                        max_ev = min_ev_pos = 0.0

        U_64 = None
        if not used_post_chol:
            if need_f64_post_eigh:
                K_work_64 = _to_float64_work(K_work, backend)
                ev_64_p, min_ev_raw_64, U_64_p = _eigh_work_64(
                    K_work_64, backend.name, eps=eps)
                del K_work_64
                ev_np = np.asarray(backend.to_numpy(ev_64_p), dtype=np.float64)
                ev = backend.asarray(ev_np, dtype=dtype, device=device)
                U_raw = backend.asarray(U_64_p, dtype=dtype, device=device)
                U_64 = (
                    U_64_p - U_64_p.mean(0)[None, :]
                    if fit_intercept else U_64_p
                )
                too_small_thresh = (
                    -2.0 * min_ev_raw_64 if min_ev_raw_64 < 0.0 else None
                )
            else:
                ev, ev_np, U_raw, too_small_thresh = _diagonalize_kernel(
                    K_work, eig_method, eps, backend)
            s_K = float(np.linalg.norm(ev_np))
            zero_order_thresh = (
                _NEUMANN_THRESHOLD_FACTOR * s_K / eps if s_K > 0.0 else np.inf
            )
            if fit_intercept and len(ev_np) > 1:
                u_mean_np = np.asarray(
                    backend.to_numpy(
                        U_64_p.mean(0) if need_f64_post_eigh
                        else U_raw.mean(0)),
                    dtype=np.float64,
                )
                idx_one = int(np.argmax(np.abs(u_mean_np)))
                ev_perp = np.delete(ev_np, idx_one)
                max_ev = float(np.max(ev_perp))
                min_ev_pos = float(max(0.0, np.min(ev_perp)))
            elif len(ev_np) > 0:
                max_ev = float(np.max(ev_np))
                min_ev_pos = float(max(0.0, np.min(ev_np)))
            else:
                max_ev = min_ev_pos = 0.0
            U = U_raw - U_raw.mean(0)[None, :] if fit_intercept else U_raw

        K_raw_64 = None

        for i_f in range(V):
            target_indices_np = np.flatnonzero(
                best_gamma_indices[i_f] == int(ii))
            if len(target_indices_np) == 0:
                continue

            f_np = layout["folds_np"][i_f]
            f_dev = layout["folds_dev"][i_f]
            tr_np = layout["trains_np"][i_f]
            tr_dev = layout["trains_dev"][i_f]

            U_i = U[f_dev] if not used_post_chol else None
            alphas_fold_np = np.asarray(
                backend.to_numpy(best_alphas[i_f]), dtype=np.float64
            )[target_indices_np]
            direct_fold_cache = None

            for b0 in range(0, len(target_indices_np), n_targets_batch_refit):
                b1 = min(b0 + n_targets_batch_refit, len(target_indices_np))
                cols_b = target_indices_np[b0:b1]
                alphas_b_np = alphas_fold_np[b0:b1]
                cols_dev = backend.to_gpu(cols_b, device=device)
                cols_y = cols_b if Y_in_cpu else cols_dev

                Y_sub = backend.to_gpu(Y[:, cols_y], device=device)
                Yi_sub = Y_sub[f_dev]
                UtY_sub = (
                    backend.matmul(U.T, Y_sub) if not used_post_chol else None
                )

                Z_batch = (
                    backend.zeros_like(gammas, shape=(n_samples, len(cols_b)))
                    if not used_post_chol else None
                )
                W_batch = (
                    backend.zeros_like(gammas, shape=(n_samples, len(cols_b)))
                    if used_post_chol else None
                )
                Yhat_joint_b = backend.zeros_like(Yi_sub)
                b0_batch = (
                    backend.zeros_like(
                        gammas, shape=(len(cols_b), ), device="cpu")
                    if fit_intercept else None
                )

                unique_a, inv_a = np.unique(alphas_b_np, return_inverse=True)
                has_zero_a = False
                zero_rel_list = []
                f64_w_list = []

                for u_idx, alpha_f in enumerate(unique_a):
                    rel_np = np.flatnonzero(inv_a == u_idx)
                    rel_dev = (
                        rel_np if backend.name == "numpy"
                        else backend.to_gpu(rel_np, device=device)
                    )
                    Yi_u = Yi_sub[:, rel_dev]

                    if (not np.isfinite(alpha_f) or alpha_f <= 0.0
                            or (too_small_thresh is not None
                                and alpha_f < too_small_thresh)):
                        Yhat_joint_b[:, rel_dev] = 0
                        continue

                    if alpha_f >= zero_order_thresh:
                        # Exact asymptotic dual weights: W_T = Y_T - mean(Y_T)
                        # (since alpha * (K_TT + alpha I)^-1 -> I).
                        has_zero_a = True
                        zero_rel_list.append((rel_np, rel_dev))
                        if fit_intercept:
                            Ytr_mean = Y_sub[tr_dev][:, rel_dev].mean(0)
                            Yhat_joint_b[:, rel_dev] = Ytr_mean[None, :]
                            b0_batch[rel_np] = backend.to_cpu(Ytr_mean)
                        else:
                            Yhat_joint_b[:, rel_dev] = 0
                        continue

                    if used_post_chol:
                        M_mat, need_f64 = post_chol_dict[float(alpha_f)]
                        if need_f64:
                            on_cpu_64 = _is_work_on_cpu(M_mat, backend.name)
                            f_64 = f_np if on_cpu_64 else f_dev
                            tr_64 = tr_np if on_cpu_64 else tr_dev
                            Y_u_64 = _to_float64_work(
                                Y_sub[:, rel_dev], backend)
                            MY_u_64 = _work_matmul(
                                M_mat, Y_u_64, backend.name)
                            M_i_64 = M_mat[:, f_64]
                            M_ii_64 = M_i_64[f_64]
                            E_i_64 = MY_u_64[f_64]
                            M_ii_inv_64 = _batched_spd_or_sym_inv(
                                M_ii_64, backend.name)
                            R_i_64 = _work_matmul(
                                M_ii_inv_64, E_i_64, backend.name)
                            Yhat_joint_b[:, rel_dev] = Yi_u - backend.asarray(
                                R_i_64, dtype=dtype, device=device)
                            W_u_64 = MY_u_64 - _work_matmul(
                                M_i_64, R_i_64, backend.name)
                            if fit_intercept:
                                b0_tilde = (
                                    Y_u_64.sum(0) - R_i_64.sum(0)
                                ) / float(n_samples)
                                W_tr_64 = W_u_64[tr_64]
                                W_tr_dm = W_tr_64 - W_tr_64.mean(0)[None, :]
                                b0_64 = b0_tilde - (
                                    _work_matmul(
                                        r_c_64[tr_64][None, :], W_tr_dm,
                                        backend.name)[0]
                                    / float(alpha_f)
                                )
                                b0_batch[rel_np] = backend.to_cpu(
                                    backend.asarray(b0_64, dtype=dtype))
                            W_batch[:, rel_dev] = backend.asarray(
                                W_u_64, dtype=dtype, device=device)
                        else:
                            Y_u = Y_sub[:, rel_dev]
                            MY_u = backend.matmul(M_mat, Y_u)
                            M_i = M_mat[:, f_dev]
                            M_ii = M_i[f_dev]
                            E_i = MY_u[f_dev]
                            M_ii_inv = _batched_spd_or_sym_inv(
                                M_ii, backend.name)
                            R_i = backend.matmul(M_ii_inv, E_i)
                            Yhat_joint_b[:, rel_dev] = Yi_u - R_i
                            W_u = MY_u - backend.matmul(M_i, R_i)
                            if fit_intercept:
                                b0_tilde = (
                                    Y_u.sum(0) - R_i.sum(0)
                                ) / float(n_samples)
                                W_tr_dm = _demean_finite_columns(
                                    W_u[tr_dev], backend)
                                b0_val = b0_tilde - (
                                    backend.matmul(
                                        r_c[tr_dev][None, :], W_tr_dm)[0]
                                    / float(alpha_f)
                                )
                                b0_batch[rel_np] = backend.to_cpu(b0_val)
                            W_batch[:, rel_dev] = W_u
                        continue

                    kappa_a = (
                        (alpha_f + max_ev) / (alpha_f + min_ev_pos)
                        if len(ev_np) > 0 else 0.0
                    )
                    if kappa_a > _FLOAT64_DIRECT_SOLVE_KAPPA:
                        if K_raw_64 is None:
                            K_raw_64 = _to_float64_work(K_raw, backend)
                        on_cpu_64 = _is_work_on_cpu(K_raw_64, backend.name)
                        dev_64 = getattr(K_raw_64, "device", None)
                        tr_64 = (
                            tr_np if on_cpu_64
                            else backend.to_gpu(tr_np, device=dev_64)
                        )
                        f_64 = (
                            f_np if on_cpu_64
                            else backend.to_gpu(f_np, device=dev_64)
                        )
                        if direct_fold_cache is None:
                            K_tt = K_raw_64[tr_64][:, tr_64]
                            K_st = K_raw_64[f_64][:, tr_64]
                            r_tr_64 = None
                            if fit_intercept:
                                r_tr_64 = K_tt.mean(0)
                                r_all = r_tr_64.mean()
                                K_tt = (
                                    K_tt - r_tr_64[:, None] - r_tr_64[None, :]
                                    + r_all
                                )
                                K_tt = 0.5 * (K_tt + K_tt.T)
                                K_st = (
                                    K_st - K_st.mean(1)[:, None]
                                    - r_tr_64[None, :] + r_all
                                )
                            ev_tr, min_ev_raw, V_tr = _eigh_work_64(
                                K_tt, backend.name, eps=eps,
                                filter_nullspace=True)
                            if fit_intercept:
                                V_tr = V_tr - V_tr.mean(0)[None, :]
                            direct_fold_cache = (
                                ev_tr, min_ev_raw, V_tr, K_st, r_tr_64, tr_64)
                        (ev_tr, min_ev_raw, V_tr, K_st,
                         r_tr_64, tr_64) = direct_fold_cache
                        if min_ev_raw < 0.0 and alpha_f < -2.0 * min_ev_raw:
                            Yhat_joint_b[:, rel_dev] = 0
                            continue
                        Y_u_64 = _to_float64_work(Y_sub[:, rel_dev], backend)
                        Y_tr_64 = Y_u_64[tr_64]
                        if fit_intercept:
                            y_tr_mean = Y_tr_64.mean(0)
                            Y_tr_c = Y_tr_64 - y_tr_mean[None, :]
                        else:
                            y_tr_mean = None
                            Y_tr_c = Y_tr_64
                        VtY_tr = _work_matmul(V_tr.T, Y_tr_c, backend.name)
                        w_tr_64 = _work_matmul(
                            V_tr, VtY_tr / (float(alpha_f) + ev_tr)[:, None],
                            backend.name)
                        if fit_intercept:
                            w_tr_64 = w_tr_64 - w_tr_64.mean(0)[None, :]
                        pred_i_64 = _work_matmul(K_st, w_tr_64, backend.name)
                        if fit_intercept:
                            pred_i_64 = pred_i_64 + y_tr_mean[None, :]
                            b0_64 = (
                                y_tr_mean
                                - _work_matmul(
                                    r_tr_64[None, :], w_tr_64, backend.name)[0]
                            )
                            b0_batch[rel_np] = backend.to_cpu(
                                backend.asarray(b0_64, dtype=dtype))
                        Yhat_joint_b[:, rel_dev] = backend.asarray(
                            pred_i_64, dtype=dtype, device=device)
                        W_u_64 = _zeros_work_like(
                            Y_u_64, (n_samples, len(rel_np)), backend.name)
                        W_u_64[tr_64] = float(alpha_f) * w_tr_64
                        f64_w_list.append((
                            rel_dev,
                            backend.asarray(
                                W_u_64, dtype=dtype, device=device),
                        ))
                        continue

                    need_f64 = (
                        is_float32
                        and len(ev_np) > 0
                        and kappa_a > _FLOAT32_STABILIZE_KAPPA
                    )
                    if need_f64:
                        if U_64 is None:
                            U_64 = _to_float64_work(U_raw, backend)
                            if fit_intercept:
                                U_64 = U_64 - U_64.mean(0)[None, :]
                        d_vec = alpha_f / (alpha_f + ev_np)
                        if backend.name in ("torch", "torch_cuda",
                                            "torch_mps"):
                            import torch
                            d_w = torch.as_tensor(
                                d_vec, dtype=torch.float64,
                                device=U_64.device)
                        elif backend.name == "cupy":  # pragma: no cover
                            import cupy
                            d_w = cupy.asarray(d_vec, dtype=cupy.float64)
                        else:
                            d_w = d_vec
                        on_cpu_64 = _is_work_on_cpu(U_64, backend.name)
                        f_64 = f_np if on_cpu_64 else f_dev
                        tr_64 = tr_np if on_cpu_64 else tr_dev
                        U_i_64 = U_64[f_64]
                        M_ii_64 = _work_matmul(
                            U_i_64 * d_w, U_i_64.T, backend.name)
                        Y_u_64 = _to_float64_work(Y_sub[:, rel_dev], backend)
                        UtY_u_64 = _work_matmul(
                            U_64.T, Y_u_64, backend.name)
                        coeff64 = d_w[:, None] * UtY_u_64
                        M_ii_inv_64 = _batched_spd_or_sym_inv(
                            M_ii_64, backend.name)
                        E_i_64 = _work_matmul(U_i_64, coeff64, backend.name)
                        R_i_64 = _work_matmul(
                            M_ii_inv_64, E_i_64, backend.name)
                        Yhat_joint_b[:, rel_dev] = Yi_u - backend.asarray(
                            R_i_64, dtype=dtype, device=device)

                        adj64 = UtY_u_64 - _work_matmul(
                            U_i_64.T, R_i_64, backend.name)
                        Z_u_64 = d_w[:, None] * adj64
                        W_u_64 = _work_matmul(U_64, Z_u_64, backend.name)
                        if fit_intercept:
                            b0_tilde = (
                                Y_u_64.sum(0) - R_i_64.sum(0)
                            ) / float(n_samples)
                            W_tr_64 = W_u_64[tr_64]
                            W_tr_dm = W_tr_64 - W_tr_64.mean(0)[None, :]
                            b0_64 = b0_tilde - (
                                _work_matmul(
                                    r_c_64[tr_64][None, :], W_tr_dm,
                                    backend.name)[0]
                                / float(alpha_f)
                            )
                            b0_batch[rel_np] = backend.to_cpu(
                                backend.asarray(b0_64, dtype=dtype))
                        f64_w_list.append((
                            rel_dev,
                            backend.asarray(
                                W_u_64, dtype=dtype, device=device),
                        ))
                    else:
                        a_val_dev = backend.asarray_like(alpha_f, ev)
                        d_w = a_val_dev / (a_val_dev + ev)
                        M_ii = backend.matmul(U_i * d_w, U_i.T)
                        UtY_u = UtY_sub[:, rel_dev]
                        coeff = d_w[:, None] * UtY_u
                        M_ii_inv = _batched_spd_or_sym_inv(
                            M_ii, backend.name)
                        E_i = backend.matmul(U_i, coeff)
                        R_i = backend.matmul(M_ii_inv, E_i)
                        Yhat_joint_b[:, rel_dev] = Yi_u - R_i

                        adj = UtY_u - backend.matmul(U_i.T, R_i)
                        Z_batch[:, rel_dev] = d_w[:, None] * adj
                        if fit_intercept:
                            Y_u = Y_sub[:, rel_dev]
                            W_u = backend.matmul(U, d_w[:, None] * adj)
                            b0_tilde = (
                                Y_u.sum(0) - R_i.sum(0)
                            ) / float(n_samples)
                            W_tr_dm = _demean_finite_columns(
                                W_u[tr_dev], backend)
                            b0_val = b0_tilde - (
                                backend.matmul(
                                    r_c[tr_dev][None, :], W_tr_dm)[0]
                                / float(alpha_f)
                            )
                            b0_batch[rel_np] = backend.to_cpu(b0_val)

                if not used_post_chol:
                    W_batch = backend.matmul(U, Z_batch)
                    for rel_dev, W_u_dev in f64_w_list:
                        W_batch[:, rel_dev] = W_u_dev
                if has_zero_a:
                    for rel_np, rel_dev in zero_rel_list:
                        Y_u_tr = Y_sub[tr_dev][:, rel_dev]
                        if fit_intercept:
                            Y_u_tr = Y_u_tr - Y_u_tr.mean(0)[None, :]
                        if isinstance(tr_dev, slice):
                            W_batch[tr_dev, rel_dev] = Y_u_tr
                        else:
                            W_batch[
                                tr_dev[:, None], rel_dev[None, :]
                            ] = Y_u_tr

                # Explicitly zero held-out fold rows and enforce KKT on T_i.
                W_batch[f_dev, :] = 0
                if fit_intercept:
                    W_tr = _demean_finite_columns(W_batch[tr_dev], backend)
                    W_batch[tr_dev] = W_tr

                if fit_intercept:
                    cols_cpu = (
                        cols_b if backend.name == "numpy"
                        else backend.asarray(cols_b, device="cpu")
                    )
                    intercept[i_f, cols_cpu] = b0_batch

                if return_weights == "dual":
                    W_cpu = backend.to_cpu(W_batch)
                    cols_cpu = (
                        cols_b if backend.name == "numpy"
                        else backend.asarray(cols_b, device="cpu")
                    )
                    outer_weights[i_f][:, cols_cpu] = W_cpu
                elif return_weights == "primal":
                    W_cpu = backend.to_cpu(W_batch)
                    exp_d_cpu = backend.to_cpu(
                        backend.exp(deltas[i_f][:, cols_dev]))
                    primal_b = backend.zeros_like(
                        W_cpu, shape=(outer_weights.shape[1], len(cols_b)))
                    for k_b, (sl_f, X_k_T) in enumerate(
                            zip(feat_slices, Xs_cpu_T)):
                        primal_b[sl_f] = (
                            (X_k_T @ W_cpu) * exp_d_cpu[k_b][None, :]
                        )
                    cols_cpu = (
                        cols_b if backend.name == "numpy"
                        else backend.asarray(cols_b, device="cpu")
                    )
                    outer_weights[i_f][:, cols_cpu] = primal_b

                if split:
                    exp_d = backend.exp(deltas[i_f][:, cols_dev])
                    if Ks_in_cpu:
                        f_k = f_np
                        Ks_i = backend.to_gpu(Ks[:, f_k, :], device=device)
                    else:
                        Ks_i = Ks[:, f_dev, :]
                    chi = backend.matmul(Ks_i, W_batch)
                    Yhat_split_b = chi * exp_d[:, None, :]
                    if fit_intercept:
                        b0_dev = backend.to_gpu(b0_batch, device=device)
                        sc_b = outer_score_func(
                            Yi_sub - b0_dev[None, :], Yhat_split_b)
                    else:
                        sc_b = outer_score_func(Yi_sub, Yhat_split_b)
                    test_scores[i_f][:, cols_dev] = sc_b

                    if return_predictions:
                        if Y_in_cpu:
                            predictions[
                                :, f_np[:, None], cols_b[None, :]
                            ] = backend.to_cpu(Yhat_split_b)
                        else:
                            if isinstance(f_dev, slice):
                                predictions[:, f_dev, cols_dev] = Yhat_split_b
                            else:
                                predictions[
                                    :, f_dev[:, None], cols_dev[None, :]
                                ] = Yhat_split_b
                else:
                    sc_b = outer_score_func(Yi_sub, Yhat_joint_b)
                    test_scores[i_f, cols_dev] = sc_b
                    if return_predictions:
                        if Y_in_cpu:
                            predictions[
                                f_np[:, None], cols_b[None, :]
                            ] = backend.to_cpu(Yhat_joint_b)
                        else:
                            if isinstance(f_dev, slice):
                                predictions[f_dev, cols_dev] = Yhat_joint_b
                            else:
                                predictions[
                                    f_dev[:, None], cols_dev[None, :]
                                ] = Yhat_joint_b

                del Y_sub, Yi_sub, UtY_sub, Z_batch, W_batch

        del ev, U_raw, U, U_64, K_raw, K_work, K_raw_64, post_chol_dict

    return test_scores, predictions


def solve_kernel_ridge_nested_cv(
        K, Y, alphas=1.0, score_func=l2_neg_loss, cv=5, groups=None,
        fit_intercept=False, return_predictions=False, outer_score_func=None,
        return_weights=False, local_alpha=True, n_targets_batch=None,
        n_targets_batch_refit=None, n_alphas_batch=None, progress_bar=False,
        conservative=False, Y_in_cpu=False, diagonalize_method="auto"):
    """Solve nested leave-one-fold-out cross-validation for single-kernel
    ridge regression in closed form.

    Uses symmetric fold-pair sharing [1]_ and the block-Woodbury residual
    identity [2]_ so that all outer and inner folds share a single
    decomposition of ``K``.

    Parameters
    ----------
    K : array of shape (n_samples, n_samples)
        Input kernel across all runs/folds.
    Y : array of shape (n_samples, n_targets)
        Target data across all runs/folds.
    alphas : float or array of shape (n_alphas, )
        Range of ridge regularization parameters.
    score_func : callable, default=l2_neg_loss
        Scoring function used in the inner cross-validation loop.
    cv : int or scikit-learn splitter, default=5
        Cross-validation splitter defining the ``V >= 3`` outer folds.
    groups : array-like of shape (n_samples, ) or None, default=None
        Group/run labels passed to ``cv.split(Y, Y, groups)`` if not None.
    fit_intercept : bool, default=False
        Whether to fit an intercept on each training split.
    return_predictions : bool, default=False
        If True, also return assembled out-of-fold predictions of shape
        ``(n_samples, n_targets)``.
    outer_score_func : callable or None, default=None
        Scoring function for outer test folds (defaults to ``r2_score``).
    return_weights : bool, default=False
        If True, also return outer-fold dual weights of shape
        ``(n_splits, n_samples, n_targets)`` on CPU memory.
    local_alpha : bool, default=True
        If True, select ``alpha`` per target; else shared across targets.
    n_targets_batch : int or None, default=None
        Target batch size during cross-validation scoring.
    n_targets_batch_refit : int or None, default=None
        Target batch size when computing outer weights.
    n_alphas_batch : int or None, default=None
        Alpha batch size during cross-validation scoring.
    progress_bar : bool, default=False
        If True, display a progress bar.
    conservative : bool, default=False
        If True, when selecting the hyperparameter ``alpha``, take the largest
        one that is less than one inner-fold standard deviation away from the
        best. If False, take the best.
    Y_in_cpu : bool, default=False
        If True, keep ``Y`` in CPU memory.
    diagonalize_method : str in {"auto", "eigh", "svd", "cholesky"}
        Method used to diagonalize or factorize ``K``. ``"auto"`` uses
        ``"eigh"`` (or Cholesky on CUDA when ``n_samples >= 128`` and at most
        5 non-asymptotic well-conditioned positive ``alphas`` are active).

    Returns
    -------
    best_alphas : array of shape (n_splits, n_targets)
        Selected regularization parameter per outer fold and target.
    test_scores : array of shape (n_splits, n_targets)
        Outer test scores per outer fold.
    cv_scores : array of shape (n_splits, n_targets)
        Best inner cross-validation score per outer fold and target (on CPU).
    predictions : array of shape (n_samples, n_targets)
        Out-of-fold predictions. Only returned if ``return_predictions=True``.
    dual_weights : array of shape (n_splits, n_samples, n_targets)
        Outer-fold dual weights on CPU memory (solving
        ``(K_TT + alpha * I) w_T = Y_T``, with zeros on held-out fold ``i``).
        Only returned if ``return_weights=True``.
    intercept : array of shape (n_splits, n_targets)
        Outer-fold intercepts on CPU memory. Only returned if
        ``fit_intercept=True``.

    References
    ----------
    .. [1] Schuler, A., & Hines, O. J. (2026). Faster nested cross-validation.
       arXiv. https://doi.org/10.48550/arXiv.2612.41602

    .. [2] Cao, S., & Stringer, A. (2026). Fast computation of nested
       cross-validation for penalized regression. arXiv.
       https://doi.org/10.48550/arXiv.2609.04126
    """
    backend = get_backend()
    K = backend.asarray(K)
    n_iter = backend.ones_like(K, shape=(1, 1))
    rw = "dual" if return_weights else None

    out = solve_multiple_kernel_ridge_nested_cv(
        Ks=K[None],
        Y=Y,
        n_iter=n_iter,
        alphas=alphas,
        score_func=score_func,
        cv=cv,
        groups=groups,
        fit_intercept=fit_intercept,
        return_predictions=return_predictions,
        split=False,
        outer_score_func=outer_score_func,
        return_weights=rw,
        local_alpha=local_alpha,
        jitter_alphas=False,
        random_state=None,
        n_targets_batch=n_targets_batch,
        n_targets_batch_refit=n_targets_batch_refit,
        n_alphas_batch=n_alphas_batch,
        progress_bar=progress_bar,
        conservative=conservative,
        Y_in_cpu=Y_in_cpu,
        diagonalize_method=diagonalize_method,
        return_alphas=True,
    )

    idx = 0
    _ = out[idx]  # deltas
    idx += 1
    test_scores = out[idx]
    idx += 1
    cv_scores = out[idx][:, 0, :]
    idx += 1

    predictions = None
    if return_predictions:
        predictions = out[idx]
        idx += 1

    dual_weights = None
    if return_weights:
        dual_weights = out[idx]
        idx += 1

    best_alphas = out[idx]
    idx += 1

    intercept = out[idx] if fit_intercept else None

    if return_weights:
        # Unscale from multiple-kernel convention (alpha * (K_TT + alpha I)^-1)
        # to single-kernel convention ((K_TT + alpha I)^-1), matching
        # solve_kernel_ridge_cv_eigenvalues.
        best_alphas_cpu = backend.to_cpu(best_alphas)
        ba_np = np.asarray(backend.to_numpy(best_alphas_cpu))
        valid_ba = np.isfinite(ba_np) & (ba_np > 0)
        if not np.all(valid_ba):
            ba_safe_np = np.where(valid_ba, ba_np, 1.0)
            best_alphas_cpu = backend.asarray_like(ba_safe_np, best_alphas_cpu)
        dual_weights = dual_weights / best_alphas_cpu[:, None, :]

    results = [best_alphas, test_scores, cv_scores]
    if return_predictions:
        results.append(predictions)
    if return_weights:
        results.append(dual_weights)
    if fit_intercept:
        results.append(intercept)
    return results


solve_kernel_ridge_nested_cv_svd = partial(
    solve_kernel_ridge_nested_cv, diagonalize_method="svd")
solve_kernel_ridge_nested_cv_svd.__doc__ = solve_kernel_ridge_nested_cv.__doc__

#: Dictionary with all multiple-kernel ridge nested CV solvers.
MULTIPLE_KERNEL_RIDGE_NESTED_CV_SOLVERS = {
    "random_search": solve_multiple_kernel_ridge_nested_cv,
}

#: Dictionary with all single-kernel ridge nested CV solvers.
KERNEL_RIDGE_NESTED_CV_SOLVERS = {
    "eigenvalues": solve_kernel_ridge_nested_cv,
    "svd": solve_kernel_ridge_nested_cv_svd,
}
