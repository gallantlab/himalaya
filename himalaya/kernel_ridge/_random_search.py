import os
import warnings
import numbers
from functools import partial

import numpy as np

from ..backend import get_backend
from ..backend._utils import _array_itemsize, _dtype_to_str
from ..progress_bar import bar
from ..scoring import l2_neg_loss, r2_score
from ..validation import check_random_state
from ..validation import check_cv
from ._solvers import _helper_intercept
from ._kernels import KernelCenterer

# Working-memory budgets (in bytes) for tiled CV scoring, Order-2 operators,
# and default GPU refit batches. Sizing in bytes keeps cache/VRAM footprints
# consistent across float32 and float64.
_GPU_TILE_WORK_BYTES = 128 * 1024 ** 2      # 128 MiB scratch tile buffer
_CPU_TILE_WORK_BYTES = 32 * 1024 ** 2       # 32 MiB (~L3 cache) tile buffer
_MIN_TARGET_TILE_WIDTH = 256                # keep tile GEMMs in BLAS-3 regime
_GPU_MAX_OPERATOR_BYTES = 512 * 1024 ** 2   # 512 MiB cap for Order-2 H_mat
_CPU_MAX_OPERATOR_BYTES = 256 * 1024 ** 2   # 256 MiB cap for Order-2 H_mat
_GPU_REFIT_WORK_BYTES = 256 * 1024 ** 2     # 256 MiB default GPU refit budget
_GPU_REFIT_MAX_TARGETS = 8192               # upper cap on default GPU refit

# Contraction & Cauchy-SVD operator compression cost-model parameters.
_CAUCHY_SVD_MIN_ALPHAS = 8
_CAUCHY_SVD_MIN_RANK = 32
_CAUCHY_SVD_SKINNY_GEMM_WEIGHT = 2
_CAUCHY_SVD_COST_RATIO = 0.85
_GPU_SVD_SYNC_MIN_MACS = 64_000_000
_ORDER2_FLOP_RATIO = 0.95

# Auto-dispatch crossover thresholds (only for diagonalize_method="auto").
_AUTO_CHOLESKY_MIN_SAMPLES = 128
_AUTO_CHOLESKY_CUDA_MAX_SOLVES = 64
_AUTO_CHOLESKY_REFIT_MAX_CUDA = 32
_AUTO_CHOLESKY_REFIT_MAX_NUMPY = 6
_AUTO_CHOLESKY_REFIT_MAX_TORCH = 3

# Numerical tolerances (scaled from working-precision IEEE-754 machine eps).
_NEUMANN_THRESHOLD_FACTOR = 2.0
_PSD_ROUNDOFF_EPS_FACTOR = 64.0
_REFIT_CLIP_RTOL_FACTOR = 10.0
_REFIT_CLIP_RTOL_EXP = 0.75
_UNDERREGULARIZED_SCORE = -1e5


def _compute_target_tile_size(
        n_targets, n_targets_batch, rows_per_target, itemsize, on_gpu):
    """Compute cache/VRAM-bounded target tile width."""
    itemsize = max(1, int(itemsize))
    rows = max(1, int(rows_per_target))
    work_bytes = _GPU_TILE_WORK_BYTES if on_gpu else _CPU_TILE_WORK_BYTES
    max_op_bytes = (
        _GPU_MAX_OPERATOR_BYTES if on_gpu else _CPU_MAX_OPERATOR_BYTES)
    target_elems = work_bytes // itemsize
    hard_max_width = max(1, (max_op_bytes // itemsize) // rows)
    min_width = min(_MIN_TARGET_TILE_WIDTH, hard_max_width)
    max_batch_targets = min(n_targets, n_targets_batch)
    return min(max_batch_targets, max(min_width, target_elems // rows))


def _default_gpu_refit_batch(n_targets_batch, max_dim, itemsize):
    """Bound default GPU refit batch width by both bytes and column cap."""
    by_bytes = max(
        1,
        _GPU_REFIT_WORK_BYTES // max(1, int(max_dim) * max(1, int(itemsize))),
    )
    return min(n_targets_batch, _GPU_REFIT_MAX_TARGETS, by_bytes)


def _index_to_slices(indices):
    """Return a slice or pair of slices if 1D integer indices are 1-2 blocks.

    Standard KFold(shuffle=False) produces validation sets that are a single
    contiguous slice and training sets that are at most two contiguous slices.
    """
    idx = np.asarray(indices)
    if idx.ndim != 1 or len(idx) == 0:
        return None
    if len(idx) == 1:
        s = int(idx[0])
        return slice(s, s + 1)
    diffs = np.diff(idx)
    if np.all(diffs == 1):
        return slice(int(idx[0]), int(idx[-1]) + 1)
    breaks = np.flatnonzero(diffs != 1)
    if len(breaks) == 1:
        b = int(breaks[0]) + 1
        if idx[b] > idx[b - 1]:
            return (
                slice(int(idx[0]), int(idx[b - 1]) + 1),
                slice(int(idx[b]), int(idx[-1]) + 1),
            )
    return None


def _prepare_cv_splits(cv, Y, device, Y_in_cpu, backend):
    """Precompute CV fold indices, using zero-copy slices when contiguous."""
    splits = []
    for train, val in cv.split(Y):
        if len(val) == 0 or len(train) == 0:
            raise ValueError("Empty train or validation set. "
                             "Check that `cv` is correctly defined.")
        train_slices = _index_to_slices(train)
        val_slices = _index_to_slices(val)
        if train_slices is not None:
            train_dev = train_slices
            train_y = train_slices
        else:
            train_dev = backend.to_gpu(train, device=device)
            train_y = (backend.asarray(train, device="cpu")
                       if Y_in_cpu else train_dev)

        if isinstance(val_slices, slice):
            val_dev = val_slices
            val_y = val_slices
        else:
            val_dev = backend.to_gpu(val, device=device)
            val_y = (backend.asarray(val, device="cpu")
                     if Y_in_cpu else val_dev)

        splits.append((train_dev, val_dev, train_y, val_y))
    return splits


def _extract_kernel_fold(K, train_dev, test_dev, backend):
    """Extract Ktrain and Ktest using contiguous block copies when possible."""
    if isinstance(train_dev, tuple):
        s1, s2 = train_dev
        n1 = s1.stop - s1.start
        n2 = s2.stop - s2.start
        n_tr = n1 + n2
        Ktrain = backend.zeros_like(K, shape=(n_tr, n_tr))
        Ktrain[:n1, :n1] = K[s1, s1]
        Ktrain[:n1, n1:] = K[s1, s2]
        Ktrain[n1:, :n1] = K[s2, s1]
        Ktrain[n1:, n1:] = K[s2, s2]
        if isinstance(test_dev, slice):
            n_te = test_dev.stop - test_dev.start
            Ktest = backend.zeros_like(K, shape=(n_te, n_tr))
            Ktest[:, :n1] = K[test_dev, s1]
            Ktest[:, n1:] = K[test_dev, s2]
        else:
            Ktest = backend.concatenate(
                [K[test_dev][:, s1], K[test_dev][:, s2]], 1)
        return Ktrain, Ktest

    if isinstance(train_dev, slice) and isinstance(test_dev, slice):
        return K[train_dev, train_dev], K[test_dev, train_dev]
    if isinstance(train_dev, slice):
        return K[train_dev, train_dev], K[test_dev][:, train_dev]
    if isinstance(test_dev, slice):
        return K[train_dev][:, train_dev], K[test_dev, train_dev]
    return K[train_dev][:, train_dev], K[test_dev][:, train_dev]


def _slice_y_fold(Y, row_idx, col_slice, device, backend):
    """Extract a (fold_samples, batch_targets) block of Y onto device."""
    if isinstance(row_idx, slice):
        sub = Y[row_idx, col_slice]
    elif isinstance(row_idx, tuple):
        s1, s2 = row_idx
        sub = backend.concatenate([
            backend.to_gpu(Y[s1, col_slice], device=device),
            backend.to_gpu(Y[s2, col_slice], device=device),
        ], 0)
        return sub
    elif col_slice.start == 0 and col_slice.stop >= Y.shape[1]:
        sub = Y[row_idx]
    else:
        sub = Y[:, col_slice][row_idx]
    return backend.to_gpu(sub, device=device)


def _try_factorize_alpha_operator(
        ev_sub, C, C_tilde_cache, tau, backend, materialize_basis=True):
    """Compress (ev_sub[:, None, :] * C[None, :, :]) via machine-precision SVD.

    Because ev_sub[a, r] = 1 / (alpha_a + eig_r) (or s_r / (alpha_a + s_r^2))
    is a smooth Cauchy-type matrix, its row-equilibrated column-weighted form
    often has numerical rank k << n_alphas to full IEEE-754 machine precision.
    Returns (L, M_basis_or_Bw, k) when factorization reduces wall-clock GEMM
    cost after accounting for the skinny reconstruction GEMM, else None.
    """
    ca, rank = ev_sub.shape
    if ca < _CAUCHY_SVD_MIN_ALPHAS or rank < _CAUCHY_SVD_MIN_RANK:
        return None

    if "c_norms" not in C_tilde_cache:
        c_norms_dev = backend.norm(C, axis=0)
        C_tilde_cache["c_norms_dev"] = c_norms_dev
        C_tilde_cache["c_norms"] = np.asarray(
            backend.to_numpy(c_norms_dev), dtype=np.float64)

    c_norms = C_tilde_cache["c_norms"]
    W_64 = np.asarray(backend.to_numpy(ev_sub), dtype=np.float64)
    WC = W_64 * c_norms[None, :]
    if not np.all(np.isfinite(WC)):
        return None
    r_norms = np.linalg.norm(WC, axis=1, keepdims=True)
    if r_norms.max() == 0:
        return None
    r_safe = np.where(r_norms > 0, r_norms, 1.0)
    try:
        Uw, sw, Vtw = np.linalg.svd(WC / r_safe, full_matrices=False)
    except np.linalg.LinAlgError:
        return None

    k = int((sw > tau * sw[0]).sum())
    # Account for lower arithmetic intensity of the (ca, k) @ (k, N_te * w)
    # reconstruction GEMM relative to the compute-bound rank-R GEMM.
    skinny_cost = k * (rank + _CAUCHY_SVD_SKINNY_GEMM_WEIGHT * ca)
    if k == 0 or skinny_cost >= _CAUCHY_SVD_COST_RATIO * ca * rank:
        return None

    if "C_tilde" not in C_tilde_cache:
        c_safe_dev = backend.copy(C_tilde_cache["c_norms_dev"])
        c_safe_dev[c_safe_dev == 0] = 1
        C_tilde_cache["C_tilde"] = C / c_safe_dev[None, :]

    L = backend.asarray_like(r_norms * (Uw[:, :k] * sw[:k]), C)
    Bw = backend.asarray_like(Vtw[:k, :], C)
    if not materialize_basis:
        return L, Bw, k

    C_tilde = C_tilde_cache["C_tilde"]
    n_samples_test = C.shape[0]
    M_basis = (Bw[:, None, :] * C_tilde[None, :, :]).reshape(
        k * n_samples_test, rank)
    return L, M_basis, k


def _evaluate_tile_scores(Yt_test, yh_b, ca, n_samples_test, w, is_l2, is_r2,
                          safe_var, nonzero_var_mask, score_func, recompute_fn,
                          backend):
    """Score a (ca * n_samples_test, w) prediction buffer against Yt_test."""
    yh_3d = yh_b.reshape(ca, n_samples_test, w)
    if is_l2 or is_r2:
        yh_3d -= Yt_test
        yh_3d *= yh_3d
        err = yh_3d.sum(1)
        err_sum = err.sum()
        if bool(backend.isnan(err_sum) | backend.isinf(err_sum)):
            recompute_fn()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning)
                return score_func(
                    Yt_test, yh_b.reshape(ca, n_samples_test, w))
        if is_l2:
            err *= (-1.0 / n_samples_test)
            return err
        err /= safe_var
        return (1.0 - err) * nonzero_var_mask

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        return score_func(Yt_test, yh_3d)


def _score_tiles_from_direct_operators(
        direct_specs, n_samples_test, max_ca, max_k, Y, train_y, test_y,
        fit_intercept, score_func, scores_fold, n_targets_batch, on_gpu,
        device, backend, Y_in_cpu):
    """Score CV fold tiles directly from (m, n_samples_train) operators H."""
    n_targets = Y.shape[1]
    ref = direct_specs[0][1]
    is_l2 = score_func is l2_neg_loss
    is_r2 = score_func is r2_score
    tile_size = _compute_target_tile_size(
        n_targets=n_targets, n_targets_batch=n_targets_batch,
        rows_per_target=max_ca * n_samples_test,
        itemsize=_array_itemsize(ref), on_gpu=on_gpu)

    use_two_slice_zero_copy = (
        isinstance(train_y, tuple) and not fit_intercept and not Y_in_cpu)
    max_h_rows = max(
        (k_op if L_op is not None else ca) * n_samples_test
        for L_op, _, ca, k_op, _ in direct_specs
    )

    Yhat_buf = backend.zeros_like(
        ref, shape=(max_ca * n_samples_test * tile_size, ))
    Basis_buf = (backend.zeros_like(
        ref, shape=(max_k * n_samples_test * tile_size, ))
        if max_k > 0 else None)
    Tmp_two_slice = (backend.zeros_like(
        ref, shape=(max_h_rows * tile_size, ))
        if use_two_slice_zero_copy else None)

    if use_two_slice_zero_copy:
        s1_tr, s2_tr = train_y
        n1_tr = s1_tr.stop - s1_tr.start
        split_specs = [
            (L_op, H_mat[:, :n1_tr], H_mat[:, n1_tr:], ca, k_op, out_idx)
            for L_op, H_mat, ca, k_op, out_idx in direct_specs
        ]
    else:
        split_specs = None

    for start in range(0, n_targets, n_targets_batch):
        stop = min(start + n_targets_batch, n_targets)
        batch = slice(start, stop)
        Ytrain = (None if use_two_slice_zero_copy else
                  _slice_y_fold(Y, train_y, batch, device, backend))
        Ytest = _slice_y_fold(Y, test_y, batch, device, backend)
        if fit_intercept:
            Ytrain_mean = Ytrain.mean(0)
            Ytrain = Ytrain - Ytrain_mean
            Ytest = Ytest - Ytrain_mean

        batch_targets = stop - start
        for t0 in range(0, batch_targets, tile_size):
            t1 = min(t0 + tile_size, batch_targets)
            w = t1 - t0
            col_slice = slice(start + t0, start + t1)
            Yt_test = Ytest[:, t0:t1]

            if is_r2:
                yt_var = ((Yt_test - Yt_test.mean(0)) ** 2).sum(0)
                zero_var = yt_var == 0
                nonzero_var_mask = backend.asarray(
                    ~zero_var, dtype=yt_var.dtype)
                safe_var = yt_var + backend.asarray(
                    zero_var, dtype=yt_var.dtype)
            else:
                safe_var = None
                nonzero_var_mask = None

            if use_two_slice_zero_copy:
                Y1_sub = Y[s1_tr, col_slice]
                Y2_sub = Y[s2_tr, col_slice]
                for L_op, H1, H2, ca, k_op, out_idx in split_specs:
                    yh_b = Yhat_buf[:ca * n_samples_test * w].reshape(
                        ca * n_samples_test, w)

                    def _compute_two_slice():
                        rows = (k_op if L_op is not None else ca) * n_samples_test
                        dst = (Basis_buf[:rows * w].reshape(rows, w)
                               if L_op is not None else yh_b)
                        tmp = Tmp_two_slice[:rows * w].reshape(rows, w)
                        backend.matmul(H1, Y1_sub, out=dst)
                        backend.matmul(H2, Y2_sub, out=tmp)
                        dst += tmp
                        if L_op is not None:
                            backend.matmul(
                                L_op, dst.reshape(k_op, n_samples_test * w),
                                out=yh_b.reshape(ca, n_samples_test * w))

                    _compute_two_slice()
                    scores_fold[out_idx, col_slice] = _evaluate_tile_scores(
                        Yt_test, yh_b, ca, n_samples_test, w, is_l2, is_r2,
                        safe_var, nonzero_var_mask, score_func,
                        _compute_two_slice, backend)
            else:
                Yt_train = Ytrain[:, t0:t1]
                for L_op, H_mat, ca, k_op, out_idx in direct_specs:
                    yh_b = Yhat_buf[:ca * n_samples_test * w].reshape(
                        ca * n_samples_test, w)

                    def _compute_dense():
                        if L_op is not None:
                            rows = k_op * n_samples_test
                            basis_b = Basis_buf[:rows * w].reshape(rows, w)
                            backend.matmul(H_mat, Yt_train, out=basis_b)
                            backend.matmul(
                                L_op, basis_b.reshape(k_op, n_samples_test * w),
                                out=yh_b.reshape(ca, n_samples_test * w))
                        else:
                            backend.matmul(H_mat, Yt_train, out=yh_b)

                    _compute_dense()
                    scores_fold[out_idx, col_slice] = _evaluate_tile_scores(
                        Yt_test, yh_b, ca, n_samples_test, w, is_l2, is_r2,
                        safe_var, nonzero_var_mask, score_func,
                        _compute_dense, backend)

        del Ytrain, Ytest


def _make_cholesky_workspace(K_mat, backend):
    """Allocate reusable workspace for shifted Cholesky factorizations."""
    n = K_mat.shape[0]
    if backend.name.startswith("torch"):
        import torch
        on_mps = K_mat.device.type == "mps"
        K_src = K_mat.cpu() if on_mps else K_mat
        K_work = torch.empty_like(K_src)
        L_buf = torch.empty_like(K_src)
        info_buf = torch.empty((), dtype=torch.int32, device=K_src.device)

        def check_psd(shift):
            K_work.copy_(K_src)
            K_work.diagonal().add_(float(shift))
            torch.linalg.cholesky_ex(
                K_work, check_errors=False, out=(L_buf, info_buf))
            return int(info_buf.item()) == 0

        def solve_right_batch(Ktest, shifts_np, H_out_3d):
            if len(shifts_np) == 0:
                return True
            Kte_src = Ktest.cpu() if on_mps else Ktest
            Tmp_buf = torch.empty_like(Kte_src)
            H_dst = (torch.empty(
                (len(shifts_np), Kte_src.shape[0], n),
                dtype=Kte_src.dtype, device=Kte_src.device)
                if on_mps else H_out_3d)
            bad_info = torch.zeros((), dtype=torch.int32, device=K_src.device)
            for j, shift in enumerate(shifts_np):
                K_work.copy_(K_src)
                K_work.diagonal().add_(float(shift))
                torch.linalg.cholesky_ex(
                    K_work, check_errors=False, out=(L_buf, info_buf))
                bad_info |= info_buf
                torch.linalg.solve_triangular(
                    L_buf.T, Kte_src, upper=True, left=False, out=Tmp_buf)
                torch.linalg.solve_triangular(
                    L_buf, Tmp_buf, upper=False, left=False, out=H_dst[j])
            if int(bad_info.item()) != 0:
                return False
            if on_mps:
                H_out_3d[:len(shifts_np)].copy_(H_dst.to(K_mat.device))
            return True

        def solve_factored_left(Y_rhs):
            Y_s = Y_rhs.cpu() if on_mps else Y_rhs
            Z = torch.linalg.solve_triangular(
                L_buf, Y_s, upper=False, left=True)
            W = torch.linalg.solve_triangular(
                L_buf.T, Z, upper=True, left=True)
            return W.to(Y_rhs.device) if on_mps else W

        return {
            "check_psd": check_psd,
            "solve_right_batch": solve_right_batch,
            "factor_shift": check_psd,
            "solve_factored_left": solve_factored_left,
        }

    if backend.name == "numpy":
        import scipy.linalg
        K_work = np.empty_like(K_mat)
        L_holder = [None]

        def factor_shift(shift):
            np.copyto(K_work, K_mat)
            K_work.flat[::n + 1] += shift
            try:
                L_holder[0] = scipy.linalg.cho_factor(
                    K_work, lower=True, overwrite_a=True, check_finite=False)
                return True
            except scipy.linalg.LinAlgError:
                return False

        def solve_right_batch(Ktest, shifts_np, H_out_3d):
            if len(shifts_np) == 0:
                return True
            Kte_T = np.ascontiguousarray(Ktest.T)
            for j, shift in enumerate(shifts_np):
                if not factor_shift(shift):
                    return False
                H_out_3d[j] = scipy.linalg.cho_solve(
                    L_holder[0], Kte_T, check_finite=False).T
            return True

        def solve_factored_left(Y_rhs):
            return scipy.linalg.cho_solve(
                L_holder[0], Y_rhs, check_finite=False)

        return {
            "check_psd": factor_shift,
            "solve_right_batch": solve_right_batch,
            "factor_shift": factor_shift,
            "solve_factored_left": solve_factored_left,
        }

    if backend.name == "cupy":  # pragma: no cover
        import cupy
        import cupyx.scipy.linalg
        K_work = cupy.empty_like(K_mat)
        L_holder = [None]
        diag_idx = cupy.arange(n)

        def factor_shift(shift):
            K_work[...] = K_mat
            K_work[diag_idx, diag_idx] += shift
            try:
                L_holder[0] = cupy.linalg.cholesky(K_work)
                return True
            except cupy.linalg.LinAlgError:
                return False

        def solve_right_batch(Ktest, shifts_np, H_out_3d):
            if len(shifts_np) == 0:
                return True
            Kte_T = cupy.ascontiguousarray(Ktest.T)
            for j, shift in enumerate(shifts_np):
                if not factor_shift(shift):
                    return False
                Z = cupyx.scipy.linalg.solve_triangular(
                    L_holder[0], Kte_T, lower=True, check_finite=False)
                H_out_3d[j] = cupyx.scipy.linalg.solve_triangular(
                    L_holder[0], Z, trans="T", lower=True,
                    check_finite=False).T
            return True

        def solve_factored_left(Y_rhs):
            Z = cupyx.scipy.linalg.solve_triangular(
                L_holder[0], Y_rhs, lower=True, check_finite=False)
            return cupyx.scipy.linalg.solve_triangular(
                L_holder[0], Z, trans="T", lower=True, check_finite=False)

        return {
            "check_psd": factor_shift,
            "solve_right_batch": solve_right_batch,
            "factor_shift": factor_shift,
            "solve_factored_left": solve_factored_left,
        }

    return None  # pragma: no cover


def _build_cholesky_operator_spec(Ktrain, Ktest, a_sub_np, s_K, eps, ws,
                                  backend):
    """Build direct (L_op, H_mat, ca, k_op) operator via Cholesky + Neumann."""
    ca = len(a_sub_np)
    n_te, n_tr = Ktest.shape
    neumann_thresh = (
        _NEUMANN_THRESHOLD_FACTOR * s_K / np.sqrt(eps) if s_K > 0 else 0.0)
    zero_order_thresh = (
        _NEUMANN_THRESHOLD_FACTOR * s_K / eps if s_K > 0 else 0.0)

    chol_idx = np.flatnonzero(a_sub_np < neumann_thresh)
    neu_idx = np.flatnonzero(a_sub_np >= neumann_thresh)
    need_second = (bool(np.any(a_sub_np[neu_idx] < zero_order_thresh))
                   if len(neu_idx) > 0 else False)
    n_extra = (2 if need_second else 1) if len(neu_idx) > 0 else 0
    k_tot = len(chol_idx) + n_extra

    if len(neu_idx) > 0 and k_tot < ca:
        H_3d = backend.zeros_like(Ktest, shape=(k_tot, n_te, n_tr))
        if not ws["solve_right_batch"](
                Ktest, a_sub_np[chol_idx], H_3d[:len(chol_idx)]):
            return None
        a0_neu = float(np.min(a_sub_np[neu_idx]))
        inv_a0 = float(1.0 / a0_neu)
        Kte_scaled = Ktest * inv_a0
        H_3d[len(chol_idx)] = Kte_scaled
        if need_second:
            H_3d[len(chol_idx) + 1] = -backend.matmul(
                Kte_scaled, Ktrain * inv_a0)

        L_np = np.zeros((ca, k_tot), dtype=np.float64)
        for j, idx in enumerate(chol_idx):
            L_np[idx, j] = 1.0
        ratios = a0_neu / a_sub_np[neu_idx]
        L_np[neu_idx, len(chol_idx)] = ratios
        if need_second:
            L_np[neu_idx, len(chol_idx) + 1] = ratios ** 2
        L_op = backend.asarray_like(L_np, Ktest)
        return L_op, H_3d.reshape(k_tot * n_te, n_tr), ca, k_tot

    if len(neu_idx) > 0:
        H_3d = backend.zeros_like(Ktest, shape=(ca, n_te, n_tr))
        if len(chol_idx) > 0:
            H_chol = backend.zeros_like(
                Ktest, shape=(len(chol_idx), n_te, n_tr))
            if not ws["solve_right_batch"](
                    Ktest, a_sub_np[chol_idx], H_chol):
                return None
            for j, idx in enumerate(chol_idx):
                H_3d[idx] = H_chol[j]
            del H_chol
        a0_neu = float(np.min(a_sub_np[neu_idx]))
        inv_a0 = float(1.0 / a0_neu)
        Kte_Train = (
            backend.matmul(Ktest * inv_a0, Ktrain * inv_a0)
            if need_second else None)
        for idx in neu_idx:
            alpha_val = float(a_sub_np[idx])
            H_neu = Ktest * float(1.0 / alpha_val)
            if alpha_val < zero_order_thresh:
                r = float(a0_neu / alpha_val)
                H_neu = H_neu - Kte_Train * (r * r)
            H_3d[idx] = H_neu
        return None, H_3d.reshape(ca * n_te, n_tr), ca, 0

    H_3d = backend.zeros_like(Ktest, shape=(ca, n_te, n_tr))
    if not ws["solve_right_batch"](Ktest, a_sub_np, H_3d):
        return None
    return None, H_3d.reshape(ca * n_te, n_tr), ca, 0


def _score_cv_fold_cholesky(
        Ktrain, Ktest, alphas, alphas_np, Y, train_y, test_y, fit_intercept,
        score_func, scores_fold, n_targets_batch, n_alphas_batch, device,
        backend, Y_in_cpu=False, s_K=None):
    """Score a CV fold via Cholesky + exact Neumann basis without eigh."""
    ws = _make_cholesky_workspace(Ktrain, backend)
    if ws is None:
        return False

    order = np.argsort(alphas_np)
    too_small_mask = None
    if not ws["check_psd"](0.5 * alphas_np[order[0]]):
        if not ws["check_psd"](0.5 * alphas_np[order[-1]]):
            scores_fold[:, :] = _UNDERREGULARIZED_SCORE
            return True
        lo, hi = 0, len(order) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if ws["check_psd"](0.5 * alphas_np[order[mid]]):
                hi = mid
            else:
                lo = mid
        too_small_mask = np.zeros(len(alphas_np), dtype=bool)
        too_small_mask[order[:hi]] = True
        too_small_dev = backend.asarray(
            too_small_mask, dtype=backend.bool, device=device)
        scores_fold[too_small_dev, :] = _UNDERREGULARIZED_SCORE

    dtype_str = _dtype_to_str(Ktrain.dtype)
    eps = np.finfo(dtype_str).eps
    if s_K is None:
        s_K = float(backend.to_numpy(backend.norm(Ktrain)))
    n_alphas = len(alphas_np)
    n_samples_test = Ktest.shape[0]
    on_gpu = backend.is_in_gpu(Ktest)

    for a_start in range(0, n_alphas, n_alphas_batch):
        a_stop = min(a_start + n_alphas_batch, n_alphas)
        a_slice = slice(a_start, a_stop)
        if too_small_mask is not None:
            valid_sub = ~too_small_mask[a_slice]
            if not np.any(valid_sub):
                continue
            if np.all(valid_sub):
                a_sub_np = alphas_np[a_slice]
                out_idx = a_slice
            else:
                rel_np = np.flatnonzero(valid_sub)
                a_sub_np = alphas_np[a_slice][rel_np]
                out_idx = backend.asarray(rel_np + a_start, device=device)
        else:
            a_sub_np = alphas_np[a_slice]
            out_idx = a_slice

        spec = _build_cholesky_operator_spec(
            Ktrain, Ktest, a_sub_np, s_K, eps, ws, backend)
        if spec is None:
            return False
        if a_stop >= n_alphas:
            ws = None
        L_op, H_mat, ca, k_op = spec
        del spec
        _score_tiles_from_direct_operators(
            direct_specs=[(L_op, H_mat, ca, k_op, out_idx)],
            n_samples_test=n_samples_test, max_ca=ca, max_k=k_op, Y=Y,
            train_y=train_y, test_y=test_y, fit_intercept=fit_intercept,
            score_func=score_func, scores_fold=scores_fold,
            n_targets_batch=n_targets_batch, on_gpu=on_gpu, device=device,
            backend=backend, Y_in_cpu=Y_in_cpu)
        del L_op, H_mat
    return True


def _try_refit_weights_cholesky(
        K, Y, target_indices_np, alphas_ii, n_targets_batch_refit,
        max_unique_alphas, Y_in_cpu, device, backend):
    """Refit dual weights via Cholesky per unique winning alpha if K is PSD."""
    alphas_ii_np = np.asarray(backend.to_numpy(alphas_ii), dtype=np.float64)
    unique_alphas, inv_idx = np.unique(alphas_ii_np, return_inverse=True)
    if (len(unique_alphas) > max_unique_alphas or unique_alphas[0] <= 0
            or not np.all(np.isfinite(unique_alphas))):
        return None

    dtype_str = _dtype_to_str(K.dtype)
    finfo = np.finfo(dtype_str)
    eps = float(finfo.eps)
    tiny = float(finfo.tiny)
    mean_diag = float(np.mean(np.abs(
        np.asarray(backend.to_numpy(backend.diagonal_view(K)),
                   dtype=np.float64))))
    max_psd_roundoff = max(_PSD_ROUNDOFF_EPS_FACTOR * eps * mean_diag, tiny)
    clip_rtol = _REFIT_CLIP_RTOL_FACTOR * (eps ** _REFIT_CLIP_RTOL_EXP)
    allowed_neg = max(
        tiny, min(max_psd_roundoff, clip_rtol * unique_alphas[0]))

    ws = _make_cholesky_workspace(K, backend)
    if ws is None or not ws["check_psd"](allowed_neg):
        return None

    n_samples = K.shape[0]
    dual_weights = backend.zeros_like(
        K, shape=(n_samples, len(alphas_ii_np)), device="cpu")
    single_unique = len(unique_alphas) == 1
    for u_idx, alpha_u in enumerate(unique_alphas):
        if not ws["factor_shift"](alpha_u):
            return None
        rel_pos = (None if single_unique else
                   np.flatnonzero(inv_idx == u_idx))
        cols_u = (target_indices_np if single_unique else
                  target_indices_np[rel_pos])
        for start in range(0, len(cols_u), n_targets_batch_refit):
            batch = slice(start, start + n_targets_batch_refit)
            cols_chunk = (cols_u[batch] if Y_in_cpu else
                          backend.to_gpu(cols_u[batch], device=device))
            Y_sub = backend.to_gpu(Y[:, cols_chunk], device=device)
            weights_sub = ws["solve_factored_left"](Y_sub)
            dst_cols = batch if single_unique else rel_pos[batch]
            dual_weights[:, dst_cols] = backend.to_cpu(weights_sub)
            del Y_sub, weights_sub
    return dual_weights


def _score_cv_fold_from_decomposition(
        C, U, ev_weighting, too_small_alphas, Y, train_y, test_y,
        fit_intercept, score_func, scores_fold, n_targets_batch,
        n_alphas_batch, device, backend, Y_in_cpu=False):
    """Project Ytrain into eigenspace once and score alphas in cache-sized tiles.

    For every candidate alpha_a, predictions are given by:
        Yhat_a = C @ (ev_weighting[a][:, None] * (U.T @ Ytrain))
    where C has shape (n_samples_test, rank) and U has shape
    (n_samples_train, rank).
    """
    n_samples_test, rank = C.shape
    n_samples_train = U.shape[0]
    n_alphas = ev_weighting.shape[0]
    n_targets = Y.shape[1]

    if too_small_alphas is not None and backend.any(too_small_alphas):
        scores_fold[too_small_alphas, :] = _UNDERREGULARIZED_SCORE
        if backend.all(too_small_alphas):
            return

    alpha_specs = []
    max_ca = 0
    for a_start in range(0, n_alphas, n_alphas_batch):
        a_stop = min(a_start + n_alphas_batch, n_alphas)
        a_slice = slice(a_start, a_stop)
        if too_small_alphas is not None:
            valid_mask = ~too_small_alphas[a_slice]
            if not backend.any(valid_mask):
                continue
            if backend.all(valid_mask):
                ev_sub = ev_weighting[a_slice]
                out_idx = a_slice
            else:
                rel_idx = backend.flatnonzero(valid_mask)
                ev_sub = ev_weighting[a_slice][rel_idx]
                out_idx = rel_idx + a_start
        else:
            ev_sub = ev_weighting[a_slice]
            out_idx = a_slice
        ca = int(ev_sub.shape[0])
        if ca > max_ca:
            max_ca = ca
        alpha_specs.append((ev_sub, ca, out_idx))

    dtype_str = _dtype_to_str(C.dtype)
    tau = float(np.finfo(dtype_str).eps)
    on_gpu = backend.is_in_gpu(C)
    itemsize = _array_itemsize(C)
    C_tilde_cache = {}
    max_k = 0

    single_spec = len(alpha_specs) == 1
    planned_specs = []
    total_m_rows = 0
    max_spec_m_rows = 0
    for ev_sub, ca, out_idx in alpha_specs:
        # On GPU, only pay the small host-device SVD transfer when total GEMM
        # work is large enough to amortize synchronization.
        worth_svd_check = (
            not on_gpu or
            ca * n_samples_test * rank * n_targets >= _GPU_SVD_SYNC_MIN_MACS)
        factor = (
            _try_factorize_alpha_operator(
                ev_sub, C, C_tilde_cache, tau, backend,
                materialize_basis=single_spec)
            if worth_svd_check else None)
        if factor is not None:
            k_op = factor[2]
            if k_op > max_k:
                max_k = k_op
            spec_m_rows = k_op * n_samples_test
        else:
            spec_m_rows = ca * n_samples_test
        if spec_m_rows > max_spec_m_rows:
            max_spec_m_rows = spec_m_rows
        total_m_rows += spec_m_rows
        planned_specs.append((ev_sub, ca, out_idx, factor))

    # When rank ~ n_samples_train and total_m_rows < n_targets, contracting
    # H = M @ U.T once per fold eliminates the (rank, N_tr) @ (N_tr, T)
    # eigenspace projection of Ytrain across all targets.
    flops_ord1 = (rank * n_samples_train * n_targets
                  + total_m_rows * rank * n_targets)
    flops_ord2 = (total_m_rows * rank * n_samples_train
                  + total_m_rows * n_samples_train * n_targets)
    max_op_bytes = (
        _GPU_MAX_OPERATOR_BYTES if on_gpu else _CPU_MAX_OPERATOR_BYTES)
    order2_fits_memory = (
        max_spec_m_rows * n_samples_train * itemsize <= max_op_bytes)
    if (flops_ord2 < _ORDER2_FLOP_RATIO * flops_ord1 and order2_fits_memory
            and (single_spec or not Y_in_cpu)):
        C_tilde = C_tilde_cache.pop("C_tilde", None)
        del C_tilde_cache
        Ut = U.T
        for idx in range(len(planned_specs)):
            ev_sub, ca, out_idx, factor = planned_specs[idx]
            planned_specs[idx] = None
            if factor is not None:
                L_op, basis_or_Bw, k_op = factor
                del factor
                if single_spec:
                    M_basis = basis_or_Bw
                else:
                    M_basis = (
                        basis_or_Bw[:, None, :] * C_tilde[None, :, :]
                    ).reshape(k_op * n_samples_test, rank)
                del basis_or_Bw
                H_mat = backend.matmul(M_basis, Ut)
                del M_basis
                spec = (L_op, H_mat, ca, k_op, out_idx)
                batch_max_k = k_op
                del L_op
            else:
                M_2d = (ev_sub[:, None, :] * C[None, :, :]).reshape(
                    ca * n_samples_test, rank)
                H_mat = backend.matmul(M_2d, Ut)
                del M_2d
                spec = (None, H_mat, ca, 0, out_idx)
                batch_max_k = 0
            if idx + 1 == len(planned_specs):
                C_tilde = None
            _score_tiles_from_direct_operators(
                direct_specs=[spec], n_samples_test=n_samples_test,
                max_ca=ca, max_k=batch_max_k, Y=Y, train_y=train_y,
                test_y=test_y, fit_intercept=fit_intercept,
                score_func=score_func, scores_fold=scores_fold,
                n_targets_batch=n_targets_batch, on_gpu=on_gpu, device=device,
                backend=backend, Y_in_cpu=Y_in_cpu)
            del spec, H_mat
        return

    single_M_2d = (
        (planned_specs[0][0][:, None, :] * C[None, :, :]).reshape(
            planned_specs[0][1] * n_samples_test, rank)
        if single_spec and planned_specs[0][3] is None else None)
    C_tilde = C_tilde_cache.pop("C_tilde", None)
    del C_tilde_cache

    is_l2 = score_func is l2_neg_loss
    is_r2 = score_func is r2_score
    tile_size = _compute_target_tile_size(
        n_targets=n_targets, n_targets_batch=n_targets_batch,
        rows_per_target=max_ca * n_samples_test,
        itemsize=itemsize, on_gpu=on_gpu)

    use_two_slice_zero_copy = (
        isinstance(train_y, tuple) and not fit_intercept and not Y_in_cpu)

    P_buf = backend.zeros_like(C, shape=(rank * tile_size, ))
    P_tmp = (backend.zeros_like(C, shape=(rank * tile_size, ))
             if use_two_slice_zero_copy else None)
    Yhat_buf = backend.zeros_like(
        C, shape=(max_ca * n_samples_test * tile_size, ))
    Basis_buf = (backend.zeros_like(
        C, shape=(max_k * n_samples_test * tile_size, ))
        if max_k > 0 else None)
    Ut = U.T
    if use_two_slice_zero_copy:
        s1_tr, s2_tr = train_y
        n1_tr = s1_tr.stop - s1_tr.start
        Ut_1 = Ut[:, :n1_tr]
        Ut_2 = Ut[:, n1_tr:]

    def _predict_tile(ev_sub, ca, factor, p_b, yh_b, w):
        if factor is not None:
            L_op, basis_or_Bw, k_op = factor
            if single_spec:
                M_basis = basis_or_Bw
            else:
                M_basis = (
                    basis_or_Bw[:, None, :] * C_tilde[None, :, :]
                ).reshape(k_op * n_samples_test, rank)
            basis_b = Basis_buf[:k_op * n_samples_test * w].reshape(
                k_op * n_samples_test, w)
            backend.matmul(M_basis, p_b, out=basis_b)
            backend.matmul(
                L_op, basis_b.reshape(k_op, n_samples_test * w),
                out=yh_b.reshape(ca, n_samples_test * w))
        else:
            M_2d = (single_M_2d if single_M_2d is not None else
                    (ev_sub[:, None, :] * C[None, :, :]).reshape(
                        ca * n_samples_test, rank))
            backend.matmul(M_2d, p_b, out=yh_b)

    for start in range(0, n_targets, n_targets_batch):
        stop = min(start + n_targets_batch, n_targets)
        batch = slice(start, stop)
        if not use_two_slice_zero_copy:
            Ytrain = _slice_y_fold(Y, train_y, batch, device, backend)
        else:
            Ytrain = None
        Ytest = _slice_y_fold(Y, test_y, batch, device, backend)
        if fit_intercept:
            Ytrain_mean = Ytrain.mean(0)
            Ytrain = Ytrain - Ytrain_mean
            Ytest = Ytest - Ytrain_mean

        batch_targets = stop - start
        for t0 in range(0, batch_targets, tile_size):
            t1 = min(t0 + tile_size, batch_targets)
            w = t1 - t0
            col_slice = slice(start + t0, start + t1)
            Yt_test = Ytest[:, t0:t1]

            p_b = P_buf[:rank * w].reshape(rank, w)
            if use_two_slice_zero_copy:
                p_t = P_tmp[:rank * w].reshape(rank, w)
                backend.matmul(Ut_1, Y[s1_tr, col_slice], out=p_b)
                backend.matmul(Ut_2, Y[s2_tr, col_slice], out=p_t)
                p_b += p_t
            else:
                backend.matmul(Ut, Ytrain[:, t0:t1], out=p_b)

            if is_r2:
                yt_var = ((Yt_test - Yt_test.mean(0)) ** 2).sum(0)
                zero_var = yt_var == 0
                nonzero_var_mask = backend.asarray(
                    ~zero_var, dtype=yt_var.dtype)
                safe_var = yt_var + backend.asarray(
                    zero_var, dtype=yt_var.dtype)
            else:
                safe_var = None
                nonzero_var_mask = None

            for ev_sub, ca, out_idx, factor in planned_specs:
                yh_b = Yhat_buf[:ca * n_samples_test * w].reshape(
                    ca * n_samples_test, w)
                _predict_tile(ev_sub, ca, factor, p_b, yh_b, w)
                scores_fold[out_idx, col_slice] = _evaluate_tile_scores(
                    Yt_test, yh_b, ca, n_samples_test, w, is_l2, is_r2,
                    safe_var, nonzero_var_mask, score_func,
                    lambda ev_s=ev_sub, c_a=ca, fac=factor: _predict_tile(
                        ev_s, c_a, fac, p_b, yh_b, w),
                    backend)

        del Ytrain, Ytest


def solve_multiple_kernel_ridge_random_search(
        Ks, Y, n_iter=100, concentration=[0.1, 1.0], alphas=1.0,
        score_func=l2_neg_loss, cv=5, fit_intercept=False, return_weights=None,
        Xs=None, local_alpha=True, jitter_alphas=False, random_state=None,
        n_targets_batch=None, n_targets_batch_refit=None, n_alphas_batch=None,
        progress_bar=True, Ks_in_cpu=False, conservative=False, Y_in_cpu=False,
        diagonalize_method="auto", return_alphas=False):
    """Solve multiple kernel ridge regression using random search.

    Parameters
    ----------
    Ks : array of shape (n_kernels, n_samples, n_samples)
        Input kernels.
    Y : array of shape (n_samples, n_targets)
        Target data.
    n_iter : int, or array of shape (n_iter, n_kernels)
        Number of kernel weights combination to search.
        If an array is given, the solver uses it as the list of kernel weights
        to try, instead of sampling from a Dirichlet distribution. Examples:
          - `n_iter=np.eye(n_kernels)` implement a winner-take-all strategy
            over kernels.
          - `n_iter=np.ones((1, n_kernels))/n_kernels` solves a (standard)
            kernel ridge regression.
    concentration : float, or list of float
        Concentration parameters of the Dirichlet distribution.
        If a list, iteratively cycle through the list.
        Not used if n_iter is an array.
    alphas : float or array of shape (n_alphas, )
        Range of ridge regularization parameter.
    score_func : callable
        Function used to compute the score of predictions versus Y.
    cv : int or scikit-learn splitter
        Cross-validation splitter. If an int, KFold is used.
    fit_intercept : boolean
        Whether to fit an intercept. If False, Ks should be centered
        (see KernelCenterer), and Y must be zero-mean over samples.
        Only available if return_weights == 'dual'.
    return_weights : None, 'primal', or 'dual'
        Whether to refit on the entire dataset and return the weights.
    Xs : array of shape (n_kernels, n_samples, n_features) or None
        Necessary if return_weights == 'primal'.
    local_alpha : bool
        If True, alphas are selected per target, else shared over all targets.
    jitter_alphas : bool
        If True, alphas range is slightly jittered for each gamma.
    random_state : int, or None
        Random generator seed. Use an int for deterministic search.
    n_targets_batch : int or None
        Size of the batch for over targets during cross-validation.
        Used for memory reasons. If None, uses all n_targets at once.
    n_targets_batch_refit : int or None
        Size of the batch for over targets during refit.
        Used for memory reasons. If None, uses ``n_targets_batch`` on CPU and
        a working-memory-bounded batch (up to 8192 targets) on GPU.
    n_alphas_batch : int or None
        Size of the batch for over alphas. Used for memory reasons.
        If None, uses all n_alphas at once.
    progress_bar : bool
        If True, display a progress bar over gammas.
    Ks_in_cpu : bool
        If True, keep Ks in CPU memory to limit GPU memory (slower).
        This feature is not available through the scikit-learn API.
    conservative : bool
        If True, when selecting the hyperparameter alpha, take the largest one
        that is less than one standard deviation away from the best.
        If False, take the best.
    Y_in_cpu : bool
        If True, keep the target values ``Y`` in CPU memory (slower).
    diagonalize_method : str in {"auto", "eigh", "svd", "cholesky"}
        Method used to diagonalize or factorize the kernel. ``"auto"`` uses
        Cholesky factorization (plus machine-precision Neumann expansion for
        asymptotic alphas) when faster and numerically equivalent to
        ``"eigh"``, and ``"eigh"`` otherwise; ``"eigh"``, ``"svd"``, and
        ``"cholesky"`` explicitly select that factorization.
    return_alphas : bool
        If True, return the best alpha value for each target.

    Returns
    -------
    deltas : array of shape (n_kernels, n_targets)
        Best log kernel weights for each target.
    refit_weights : array or None
        Refit regression weights on the entire dataset, using selected best
        hyperparameters. Refit weights are always stored on CPU memory.
        If return_weights == 'primal', shape is (n_features, n_targets),
        if return_weights == 'dual', shape is (n_samples, n_targets),
        else, None.
    cv_scores : array of shape (n_iter, n_targets)
        Cross-validation scores per iteration, averaged over splits, for the
        best alpha. Cross-validation scores will always be on CPU memory.
    best_alphas : array of shape (n_targets, )
        Best alpha value per target. Only returned if return_alphas is True.
    intercept : array of shape (n_targets,)
        Intercept. Only returned when fit_intercept is True.
    """
    backend = get_backend()
    if isinstance(n_iter, int):
        gammas = generate_dirichlet_samples(n_samples=n_iter,
                                            n_kernels=len(Ks),
                                            concentration=concentration,
                                            random_state=random_state)
        gammas[0] = 1 / len(Ks)
    elif n_iter.ndim == 2:
        gammas = n_iter
        assert gammas.shape[1] == Ks.shape[0]
    else:
        raise ValueError("Unknown parameter n_iter=%r." % (n_iter, ))

    dtype = Ks.dtype
    gammas = backend.copy(backend.asarray(gammas, dtype=dtype))
    dtype = gammas.dtype
    # Clamp tiny nonnegative weights to the smallest normal float so
    # log(best_gammas) stays finite when a float32 weight underflows to zero.
    min_normal = backend.asarray_like(
        np.finfo(_dtype_to_str(dtype)).tiny, gammas)
    small_nonnegative = (gammas >= 0) & (gammas < min_normal)
    gammas[small_nonnegative] = min_normal
    device = getattr(gammas, "device", None)
    Y = backend.asarray(Y, dtype=dtype, device="cpu" if Y_in_cpu else device)

    if isinstance(alphas, numbers.Number) or alphas.ndim == 0:
        alphas = backend.ones_like(Y, shape=(1, )) * alphas

    gammas, alphas, Xs = backend.check_arrays(gammas, alphas, Xs)
    Ks = backend.asarray(Ks, dtype=dtype,
                         device="cpu" if Ks_in_cpu else device)

    if fit_intercept:
        if return_weights == 'dual':
            Ks, Y, Ks_rows, Y_offset = _helper_intercept(Ks, Y)
        elif return_weights == 'primal':
            raise NotImplementedError(
                'Computing the intercept with return_weights="primal" is not'
                'implemented. Use fit_intercept=False or'
                'return_weights="dual".')
        else:
            raise ValueError(f'Cannot compute the intercept if return_weights'
                             f'is equal to {return_weights}.')

    n_samples, n_targets = Y.shape
    if n_targets_batch is None:
        n_targets_batch = n_targets
    if n_targets_batch_refit is None:
        if backend.is_in_gpu(gammas):
            n_targets_batch_refit = _default_gpu_refit_batch(
                n_targets_batch, n_samples, _array_itemsize(gammas))
        else:
            n_targets_batch_refit = n_targets_batch
    if n_alphas_batch is None:
        n_alphas_batch = len(alphas)

    if diagonalize_method not in ("auto", "eigh", "svd", "cholesky"):
        raise ValueError("Unknown method=%r." % (diagonalize_method, ))

    cv = check_cv(cv, Y)
    n_splits = cv.get_n_splits()
    n_kernels = len(Ks)
    splits = _prepare_cv_splits(cv, Y, device, Y_in_cpu, backend)

    if jitter_alphas:
        random_generator = check_random_state(random_state)
        given_alphas = backend.copy(alphas)

    best_gammas = backend.full_like(gammas, fill_value=1.0 / n_kernels,
                                    shape=(n_kernels, n_targets))
    best_alphas = backend.ones_like(gammas, shape=n_targets)
    cv_scores = backend.zeros_like(gammas, shape=(len(gammas), n_targets),
                                   device="cpu")
    current_best_scores = backend.full_like(gammas, fill_value=-backend.inf,
                                            shape=n_targets)
    best_gamma_indices = np.full(n_targets, -1, dtype=np.int64)

    # initialize refit ridge weights
    if return_weights == 'primal':
        if Xs is None:
            raise ValueError("Xs is needed to compute the primal weights.")
        n_features = sum(X.shape[1] for X in Xs)
        refit_weights = backend.zeros_like(gammas,
                                           shape=(n_features, n_targets),
                                           device="cpu")

    elif return_weights == 'dual':
        refit_weights = backend.zeros_like(gammas,
                                           shape=(n_samples, n_targets),
                                           device="cpu")
    elif return_weights is None:
        refit_weights = None
    else:
        raise ValueError("Unknown parameter return_weights=%r." %
                         (return_weights, ))

    # Possibility to entirely skip the fit and return arbitrary weights.
    # This is to help designing integration smoke tests.
    if os.environ.get('HIMALAYA_SKIP_FIT', default=False):
        warnings.warn("Skip fit because HIMALAYA_SKIP_FIT=True.")
        # skip the loop by emptying the gammas candidates
        gammas = gammas[:0]
        # fill with fake weights, to avoid getting only zeros.
        refit_weights += (backend.arange(n_targets)[None] + 1) / n_targets

    Ks_flat = Ks.reshape(n_kernels, n_samples * n_samples)
    epsilon = np.finfo(_dtype_to_str(dtype)).eps
    scores = backend.zeros_like(gammas,
                                shape=(n_splits, len(alphas), n_targets))
    on_cuda_gpu = backend.name in ("torch_cuda", "cupy")
    alphas_np = np.asarray(backend.to_numpy(alphas), dtype=np.float64)
    alphas_positive = bool(
        np.all(np.isfinite(alphas_np)) and np.all(alphas_np > 0))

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
            bar(gammas, '%d random sampling with cv' % len(gammas),
                use_it=progress_bar)):

        K = _compute_weighted_kernel(gamma)

        if jitter_alphas:
            noise = backend.asarray_like(random_generator.rand(), alphas)
            alphas = given_alphas * (10 ** (noise - 0.5))
            alphas_np = np.asarray(backend.to_numpy(alphas), dtype=np.float64)
            alphas_positive = bool(
                np.all(np.isfinite(alphas_np)) and np.all(alphas_np > 0))

        for jj, (train_dev, test_dev, train_y, test_y) in enumerate(splits):
            Ktrain, Ktest = _extract_kernel_fold(
                K, train_dev, test_dev, backend)

            if fit_intercept:
                centerer = KernelCenterer()
                Ktrain = centerer.fit_transform(Ktrain)
                Ktest = centerer.transform(Ktest)

            s_K_fold = None
            if not alphas_positive or diagonalize_method in ("eigh", "svd"):
                use_cholesky_cv = False
            elif diagonalize_method == "cholesky":
                use_cholesky_cv = True
            else:  # diagonalize_method == "auto"
                if (on_cuda_gpu
                        and Ktrain.shape[0] >= _AUTO_CHOLESKY_MIN_SAMPLES):
                    if len(alphas_np) <= _AUTO_CHOLESKY_CUDA_MAX_SOLVES:
                        use_cholesky_cv = True
                    else:
                        s_K_fold = float(
                            backend.to_numpy(backend.norm(Ktrain)))
                        neumann_thresh = (
                            _NEUMANN_THRESHOLD_FACTOR * s_K_fold
                            / np.sqrt(epsilon) if s_K_fold > 0 else 0.0
                        )
                        n_chol_solves = int(
                            np.sum(alphas_np < neumann_thresh))
                        use_cholesky_cv = (
                            n_chol_solves <= _AUTO_CHOLESKY_CUDA_MAX_SOLVES)
                else:
                    use_cholesky_cv = False

            scored_with_cholesky = False
            if use_cholesky_cv:
                scored_with_cholesky = _score_cv_fold_cholesky(
                    Ktrain=Ktrain, Ktest=Ktest, alphas=alphas,
                    alphas_np=alphas_np, Y=Y, train_y=train_y, test_y=test_y,
                    fit_intercept=fit_intercept, score_func=score_func,
                    scores_fold=scores[jj], n_targets_batch=n_targets_batch,
                    n_alphas_batch=n_alphas_batch, device=device,
                    backend=backend, Y_in_cpu=Y_in_cpu, s_K=s_K_fold)

            if not scored_with_cholesky:
                if diagonalize_method == "svd":
                    U, eigenvalues, Vt = backend.svd(Ktrain)
                    Vt_T = Vt.T
                else:
                    eigenvalues, V = backend.eigh(Ktrain)
                    U = V
                    Vt_T = V

                C = backend.matmul(Ktest, Vt_T)
                ev_weighting = 1.0 / (alphas[:, None] + eigenvalues[None, :])
                too_small_alphas = None
                if eigenvalues[0] < 0:
                    too_small_alphas = alphas < -eigenvalues[0] * 2

                _score_cv_fold_from_decomposition(
                    C=C, U=U, ev_weighting=ev_weighting,
                    too_small_alphas=too_small_alphas, Y=Y,
                    train_y=train_y, test_y=test_y,
                    fit_intercept=fit_intercept, score_func=score_func,
                    scores_fold=scores[jj], n_targets_batch=n_targets_batch,
                    n_alphas_batch=n_alphas_batch, device=device,
                    backend=backend, Y_in_cpu=Y_in_cpu)
                del eigenvalues, U, Vt_T, C, ev_weighting
            del Ktrain, Ktest

        # select best alphas
        alphas_argmax, cv_scores_ii = _select_best_alphas(
            scores, alphas, local_alpha, conservative)
        cv_scores[ii, :] = backend.to_cpu(cv_scores_ii)

        # update best_gammas and best_alphas
        if local_alpha:
            mask = cv_scores_ii > current_best_scores + epsilon
        else:
            # update based on score across all targets
            update = cv_scores_ii.mean() > current_best_scores.mean() + epsilon
            mask = backend.full_like(cv_scores_ii, fill_value=update,
                                     dtype=bool)
        if backend.any(mask):
            current_best_scores[mask] = cv_scores_ii[mask]
            best_gammas[:, mask] = gamma[:, None]
            best_alphas[mask] = alphas[alphas_argmax[mask]]
            best_gamma_indices[backend.to_numpy(mask)] = ii

        del K, mask
    del scores
    # End of main loop
    ###########################################################################

    # Compute primal or dual weights on the entire dataset (nocv), once per
    # winning gamma candidate across targets.
    if return_weights is not None:
        valid_winners = best_gamma_indices >= 0
        if np.any(valid_winners):
            if return_weights == 'primal':
                Xs_cpu_T = [backend.to_cpu(X_k).T for X_k in Xs]
                feat_bounds = np.concatenate(
                    [[0], np.cumsum([X_k.shape[1] for X_k in Xs])])
                feat_slices = [
                    slice(int(s), int(e))
                    for s, e in zip(feat_bounds[:-1], feat_bounds[1:])
                ]

            if diagonalize_method in ("eigh", "svd"):
                max_chol_refit = 0
            elif diagonalize_method == "cholesky":
                max_chol_refit = max(1, len(alphas))
            elif n_samples >= _AUTO_CHOLESKY_MIN_SAMPLES:
                if on_cuda_gpu:
                    max_chol_refit = _AUTO_CHOLESKY_REFIT_MAX_CUDA
                elif backend.name == "numpy":
                    max_chol_refit = _AUTO_CHOLESKY_REFIT_MAX_NUMPY
                else:
                    max_chol_refit = _AUTO_CHOLESKY_REFIT_MAX_TORCH
            else:
                max_chol_refit = 0

            for ii in np.unique(best_gamma_indices[valid_winners]):
                gamma = gammas[int(ii)]
                target_indices_np = np.flatnonzero(best_gamma_indices == ii)
                target_indices_dev = backend.to_gpu(
                    target_indices_np, device=device)
                target_indices_y = (target_indices_np
                                    if Y_in_cpu else target_indices_dev)
                alphas_ii = best_alphas[target_indices_dev]

                K = _compute_weighted_kernel(gamma)
                dual_weights = None
                if max_chol_refit > 0:
                    dual_weights = _try_refit_weights_cholesky(
                        K=K, Y=Y, target_indices_np=target_indices_np,
                        alphas_ii=alphas_ii,
                        n_targets_batch_refit=n_targets_batch_refit,
                        max_unique_alphas=max_chol_refit,
                        Y_in_cpu=Y_in_cpu, device=device, backend=backend)

                if dual_weights is None:
                    if diagonalize_method == "svd":
                        U, eigenvalues, Vt = backend.svd(K)
                        Vt_T = Vt.T
                    else:
                        eigenvalues, V = backend.eigh(K)
                        U = V
                        Vt_T = V
                    del K

                    if eigenvalues[0] < 0:
                        eigenvalues = backend.clip(eigenvalues, 0, None)

                    dual_weights = backend.zeros_like(
                        gammas, shape=(n_samples, len(target_indices_np)),
                        device="cpu")
                    Ut = U.T
                    for start in range(0, len(target_indices_np),
                                       n_targets_batch_refit):
                        batch = slice(start, start + n_targets_batch_refit)
                        Y_sub = backend.to_gpu(
                            Y[:, target_indices_y[batch]], device=device)
                        Ut_Y = backend.matmul(Ut, Y_sub)
                        Ut_Y /= (eigenvalues[:, None]
                                 + alphas_ii[batch][None, :])
                        weights_sub = backend.matmul(Vt_T, Ut_Y)
                        dual_weights[:, batch] = backend.to_cpu(weights_sub)
                        del Y_sub, Ut_Y, weights_sub
                    del eigenvalues, U, Vt_T
                else:
                    del K

                if fit_intercept:
                    # Enforce exact KKT stationarity (1^T w = 0) on the
                    # centered kernel's constant nullspace so O(eps * ||K|| /
                    # alpha) roundoff along 1 does not corrupt the intercept.
                    dual_weights -= dual_weights.mean(0)

                if return_weights == 'primal':
                    primal_weights = backend.zeros_like(
                        dual_weights,
                        shape=(n_features, len(target_indices_np)))
                    gamma_cpu = backend.to_cpu(gamma)
                    for feat_slice, X_k_T, g in zip(
                            feat_slices, Xs_cpu_T, gamma_cpu):
                        primal_weights[feat_slice] = (
                            X_k_T @ dual_weights) * g
                    refit_weights[:, target_indices_np] = primal_weights
                    del primal_weights
                elif return_weights == 'dual':
                    refit_weights[:, target_indices_np] = dual_weights

                del dual_weights

    deltas = backend.log(best_gammas) - backend.log(best_alphas[None, :])
    if return_weights == 'dual':
        refit_weights *= backend.to_cpu(best_alphas)

    if fit_intercept:
        intercept = backend.to_cpu(Y_offset)
        intercept -= ((backend.to_cpu(Ks_rows) @ refit_weights) *
                      backend.to_cpu(backend.exp(deltas))).sum(0)

    results = [deltas, refit_weights, cv_scores]
    if return_alphas:
        results.append(best_alphas)
    if fit_intercept:
        results.append(intercept)
    return results


def _select_best_alphas(scores, alphas, local_alpha, conservative):
    """Helper to select the best alphas

    Parameters
    ----------
    scores : array of shape (n_splits, n_alphas, n_targets)
        Cross validation scores.
    alphas :array of shape (n_alphas, )
        Regularization parameters.
    local_alpha : bool
        If True, alphas are selected per target, else shared over all targets.
    conservative : bool
        If True, when selecting the hyperparameter alpha, take the largest one
        that is less than one standard deviation away from the best.
        If False, take the best.

    Returns
    -------
    alphas_argmax : array of shape (n_targets, )
        Indices of the best alphas.
    best_scores_mean : array of shape (n_targets, )
        Scores, averaged over splits, and maximized over alphas.
    """
    backend = get_backend()

    # average scores over splits
    scores_mean = backend.mean_float64(scores, axis=0)
    # add epsilon slope to select larger alphas if scores are equal
    scores_mean += (backend.log(alphas) * 1e-10)[:, None]

    # compute the max over alphas
    axis = 0
    if local_alpha:
        alphas_argmax = backend.argmax(scores_mean, axis)

        if conservative:
            # take a conservative alpha, the largest that beats the best
            # score minus one standard deviation
            scores_std = scores.std(0)
            to_beat = backend.apply_argmax(scores_mean - scores_std,
                                           alphas_argmax, axis)
            does_beat = backend.asarray(scores_mean > to_beat, dtype="float32")
            # add bias toward large alphas (scaled to be << 1)
            does_beat += backend.log(alphas)[:, None] * 1e-4
            alphas_argmax = backend.argmax(does_beat, axis)
    else:
        if conservative:
            raise NotImplementedError()
        else:
            alphas_argmax = backend.argmax(scores_mean.mean(1))
            alphas_argmax = backend.full_like(alphas_argmax,
                                              shape=scores_mean.shape[1],
                                              fill_value=alphas_argmax)
    best_scores_mean = backend.apply_argmax(scores_mean, alphas_argmax, axis)

    return alphas_argmax, best_scores_mean


def generate_dirichlet_samples(n_samples, n_kernels, concentration=[.1, 1.],
                               random_state=None):
    """Generate samples from a Dirichlet distribution.

    Parameters
    ----------
    n_samples : int
        Number of samples to generate.
    n_kernels : int
        Number of dimension of the distribution.
    concentration : float, or list of float
        Concentration parameters of the Dirichlet distribution.
        A value of 1 corresponds to uniform sampling over the simplex.
        A value of infinity corresponds to equal weights.
        If a list, samples cycle through the list.
    random_state : int, or None
        Random generator seed. Use an int for deterministic samples.

    Returns
    -------
    gammas : array of shape (n_samples, n_kernels)
        Dirichlet samples.
    """
    import numpy as np
    random_generator = check_random_state(random_state)

    concentration = np.atleast_1d(concentration)
    n_concentrations = len(concentration)
    n_samples_per_concentration = int(
        np.ceil(n_samples / float(n_concentrations)))

    # generate the gammas
    gammas = []
    for conc in concentration:
        if conc == np.inf:
            gamma = np.full(n_kernels, fill_value=1. / n_kernels)[None]
            gamma = np.tile(gamma, (n_samples_per_concentration, 1))
        else:
            gamma = random_generator.dirichlet([conc] * n_kernels,
                                               n_samples_per_concentration)
        gammas.append(gamma)
    gammas = np.vstack(gammas)

    # reorder the gammas to alternate between concentrations:
    # [a0, a1, a2, a0, a1, a2] instead of [a0, a0, a1, a1, a2, a2]
    gammas = gammas.reshape(n_concentrations, n_samples_per_concentration,
                            n_kernels)
    gammas = np.swapaxes(gammas, 0, 1)
    gammas = gammas.reshape(n_concentrations * n_samples_per_concentration,
                            n_kernels)

    # remove extra gammas
    gammas = gammas[:n_samples]

    # cast to current backend
    backend = get_backend()
    gammas = backend.asarray(gammas)

    return gammas


def solve_kernel_ridge_cv_eigenvalues(
        K, Y, alphas=1.0, score_func=l2_neg_loss, cv=5, fit_intercept=False,
        local_alpha=True, n_targets_batch=None, n_targets_batch_refit=None,
        n_alphas_batch=None, conservative=False, Y_in_cpu=False,
        diagonalize_method="auto"):
    """Solve kernel ridge regression with a grid search over alphas.

    Parameters
    ----------
    K : array of shape (n_samples, n_samples)
        Input kernel.
    Y : array of shape (n_samples, n_targets)
        Target data.
    alphas : float or array of shape (n_alphas, )
        Range of ridge regularization parameter.
    score_func : callable
        Function used to compute the score of predictions versus Y.
    cv : int or scikit-learn splitter
        Cross-validation splitter. If an int, KFold is used.
    fit_intercept : boolean
        Whether to fit an intercept. If False, K should be centered
        (see KernelCenterer), and Y must be zero-mean over samples.
    local_alpha : bool
        If True, alphas are selected per target, else shared over all targets.
    n_targets_batch : int or None
        Size of the batch for over targets during cross-validation.
        Used for memory reasons. If None, uses all n_targets at once.
    n_targets_batch_refit : int or None
        Size of the batch for over targets during refit.
        Used for memory reasons. If None, uses ``n_targets_batch`` on CPU and
        a working-memory-bounded batch (up to 8192 targets) on GPU.
    n_alphas_batch : int or None
        Size of the batch for over alphas. Used for memory reasons.
        If None, uses all n_alphas at once.
    conservative : bool
        If True, when selecting the hyperparameter alpha, take the largest one
        that is less than one standard deviation away from the best.
        If False, take the best.
    Y_in_cpu : bool
        If True, keep the target values ``Y`` in CPU memory (slower).
    diagonalize_method : str in {"auto", "eigh", "svd", "cholesky"}
        Method used to diagonalize or factorize the kernel. ``"auto"`` uses
        Cholesky factorization (plus machine-precision Neumann expansion for
        asymptotic alphas) when faster and numerically equivalent to
        ``"eigh"``, and ``"eigh"`` otherwise; ``"eigh"``, ``"svd"``, and
        ``"cholesky"`` explicitly select that factorization.

    Returns
    -------
    best_alphas : array of shape (n_targets, )
        Selected best hyperparameter alphas.
    dual_weights : array of shape (n_samples, n_targets)
        Kernel ridge coefficients refit on the entire dataset, using selected
        best hyperparameters alpha. Always stored on CPU memory.
    cv_scores : array of shape (n_targets, )
        Cross-validation scores averaged over splits, for the best alpha.
    """
    backend = get_backend()

    n_iter = backend.ones_like(K, shape=(1, 1))
    fixed_params = dict(return_weights="dual", Xs=None, progress_bar=False,
                        concentration=None, jitter_alphas=False,
                        random_state=None, n_iter=n_iter)

    copied_params = dict(alphas=alphas, score_func=score_func, cv=cv,
                         local_alpha=local_alpha, fit_intercept=fit_intercept,
                         n_targets_batch=n_targets_batch,
                         n_targets_batch_refit=n_targets_batch_refit,
                         n_alphas_batch=n_alphas_batch,
                         conservative=conservative, Y_in_cpu=Y_in_cpu,
                         diagonalize_method=diagonalize_method)

    tmp = solve_multiple_kernel_ridge_random_search(K[None], Y,
                                                    **copied_params,
                                                    **fixed_params)
    if fit_intercept:
        deltas, dual_weights, cv_scores, intercept = tmp
        best_alphas = backend.exp(-deltas[0])
        dual_weights /= backend.to_cpu(best_alphas)
        return best_alphas, dual_weights, cv_scores, intercept
    else:
        deltas, dual_weights, cv_scores = tmp
        best_alphas = backend.exp(-deltas[0])
        dual_weights /= backend.to_cpu(best_alphas)
        return best_alphas, dual_weights, cv_scores


solve_kernel_ridge_cv_svd = partial(solve_kernel_ridge_cv_eigenvalues,
                                    diagonalize_method="svd")
solve_kernel_ridge_cv_svd.__doc__ = solve_kernel_ridge_cv_eigenvalues.__doc__

KERNEL_RIDGE_CV_SOLVERS = dict(eigenvalues=solve_kernel_ridge_cv_eigenvalues,
                               svd=solve_kernel_ridge_cv_svd)
