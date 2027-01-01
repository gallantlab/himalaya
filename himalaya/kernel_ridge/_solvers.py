import numbers
import time

import numpy as np

from ..backend import get_backend
from ..backend._utils import _array_itemsize, _dtype_to_str
from ..utils import compute_lipschitz_constants
from ..utils import _batch_or_skip
from ._kernels import KernelCenterer

_GPU_REFIT_WORK_BYTES = 256 * 1024 ** 2
_GPU_REFIT_MAX_TARGETS = 8192


def _default_gpu_refit_batch(n_targets_batch, max_dim, itemsize):
    """Bound default GPU refit batch width by both bytes and column cap."""
    by_bytes = max(
        1,
        _GPU_REFIT_WORK_BYTES // max(1, int(max_dim) * max(1, int(itemsize))),
    )
    return min(n_targets_batch, _GPU_REFIT_MAX_TARGETS, by_bytes)


def _demean_finite_columns(W, backend):
    """Enforce 1^T w = 0 on finite columns for centered-kernel KKT."""
    if W.shape[1] == 0:
        return W
    mean_w = backend.copy(W.mean(0))
    mean_w[backend.isnan(mean_w) | backend.isinf(mean_w)] = 0
    return W - mean_w


def _weighted_kernel_ridge_gradient(Ks, Y, dual_weights, exp_deltas, alpha=1.,
                                    double_K=False, return_objective=False):
    """Compute gradient of dual weights over a multi-kernel ridge regression.

    Parameters
    ----------
    Ks : array of shape (n_kernels, n_samples, n_samples)
        Input kernels.
    Y : array of shape (n_samples, n_targets)
        Target data.
    dual_weights : array of shape (n_samples, n_targets)
        Kernel ridge coefficients.
    exp_deltas : array of shape (n_kernels, ) or (n_kernels, n_targets)
        Kernel weights.
    alpha : float, or array of shape (n_targets, )
        Regularization parameter.
    double_K : bool
        If True, multiply the gradient by the kernel to obtain the true
        gradients, which are less well conditioned.
    return_objective : bool
        If True, returns the objective function as well as the gradient.

    Returns
    -------
    dual_weight_gradient : array of shape (n_samples, n_targets)
        Gradients of `dual_weights`.
    objective : array of shape (n_targets, )
        Objective function.
    """
    backend = get_backend()

    if exp_deltas.ndim == 1:
        exp_deltas = exp_deltas[:, None]

    Ks_times_dualweights = backend.stack(
        [backend.matmul(K, dual_weights).T for K in Ks], 2)

    predictions = backend.matmul(Ks_times_dualweights,
                                 exp_deltas.T[..., None])[..., 0].T
    residual = predictions - Y
    dampened_residual = residual + dual_weights * alpha

    if double_K:
        Ks_times_dampened_residual = backend.stack(
            [backend.matmul(K, dampened_residual).T for K in Ks], 2)
        dual_weight_gradient = backend.matmul(
            Ks_times_dampened_residual, exp_deltas.T[..., None])[..., 0].T
    else:
        dual_weight_gradient = dampened_residual

    if return_objective:
        objective = backend.norm(residual, axis=0) ** 2
        objective += alpha * (predictions * dual_weights).sum(0)

        return dual_weight_gradient, objective
    else:
        return dual_weight_gradient


def solve_weighted_kernel_ridge_gradient_descent(
        Ks, Y, deltas, alpha=1., fit_intercept=False, step_sizes=None,
        lipschitz_Ks=None, initial_dual_weights=None, max_iter=100, tol=1e-3,
        double_K=False, random_state=None, debug=False, n_targets_batch=None):
    """Solve weighted kernel ridge regression using gradient descent.

    Solve the kernel ridge regression::

        w* = argmin_w ||K @ w - Y||^2 + alpha (w.T @ K @ w)

    where the kernel K is a weighted sum of multiple kernels::

        K = sum_i exp(deltas[i]) Ks[i]

    Parameters
    ----------
    Ks : array of shape (n_kernels, n_samples, n_samples)
        Input kernels.
    Y : array of shape (n_samples, n_targets)
        Target data.
    deltas : array of shape (n_kernels, ) or (n_kernels, n_targets)
        Kernel weights.
    alpha : float, or array of shape (n_targets, )
        Regularization parameter.
    fit_intercept : boolean
        Whether to fit an intercept. If False, Ks should be centered
        (see KernelCenterer), and Y must be zero-mean over samples.
    step_sizes : float, or array of shape (n_targets), or None
        Step sizes.
        If None, computes a step size based on the Lipschitz constants.
    lipschitz_Ks : float, or array of shape (n_kernels), or None:
        Lipschitz constant.
        Used only if `step_sizes` is None.
        If None, Lipschitz constants are estimated with power iteration on Ks.
    initial_dual_weights : array of shape (n_samples, n_targets)
        Initial kernel ridge coefficients.
    max_iter : int
        Maximum number of gradient step.
    tol : float > 0 or None
        Tolerance for the stopping criterion.
    double_K : bool
        If True, multiply the gradient by the kernel to obtain the true
        gradients, which are less well conditioned.
    random_state : int, or None
        Random generator seed. Use an int for deterministic search.
    debug : bool
        If True, check some intermediate computations.
    n_targets_batch : int or None
        Size of the batch for over targets during cross-validation.
        Used for memory reasons. If None, uses all n_targets at once.

    Returns
    -------
    dual_weights : array of shape (n_samples, n_targets)
        Kernel ridge coefficients.
    intercept : array of shape (n_targets,)
        Intercept. Only returned when fit_intercept is True.
    """
    backend = get_backend()
    n_targets = Y.shape[1]

    if deltas.ndim == 1:
        deltas = deltas[:, None]
    if isinstance(alpha, numbers.Number) or alpha.ndim == 0:
        alpha = backend.ones_like(Y, shape=(1, )) * alpha

    if Ks.shape[1] != Y.shape[0]:
        raise ValueError("Ks and Y must have the same number of samples.")
    if Ks.shape[1] != Ks.shape[2]:
        raise ValueError("Kernels must be square.")

    ###########################################################################
    # Batching over targets by simply calling the same function multiple times.
    if n_targets_batch is not None:
        # precompute the lipschitz constants to save time.
        if step_sizes is None and lipschitz_Ks is None:
            lipschitz_Ks = compute_lipschitz_constants(
                Ks, random_state=random_state)

        dual_weights = backend.zeros_like(Y, device="cpu")
        if fit_intercept:
            intercept = backend.zeros_like(Y, shape=(n_targets, ),
                                           device="cpu")
        for start in range(0, n_targets, n_targets_batch):
            batch = slice(start, start + n_targets_batch)

            # Call on 1 batch of targets
            results = solve_weighted_kernel_ridge_gradient_descent(
                Ks=Ks,
                Y=Y[:, batch],
                deltas=_batch_or_skip(deltas, batch, axis=1),
                alpha=_batch_or_skip(alpha, batch, 0),
                fit_intercept=fit_intercept,
                step_sizes=_batch_or_skip(step_sizes, batch, axis=0),
                lipschitz_Ks=lipschitz_Ks,
                initial_dual_weights=_batch_or_skip(initial_dual_weights,
                                                    batch, axis=2),
                max_iter=max_iter,
                tol=tol,
                double_K=double_K,
                random_state=random_state,
                debug=debug,
                n_targets_batch=None,
            )
            if fit_intercept:
                dual_weights[:, batch] = backend.to_cpu(results[0])
                intercept[batch] = backend.to_cpu(results[1])
            else:
                dual_weights[:, batch] = backend.to_cpu(results)

        if fit_intercept:
            return dual_weights, intercept
        else:
            return dual_weights

    #################################################
    # Perform gradient descent on one batch of target
    Ks, Y, deltas, alpha, step_sizes, lipschitz_Ks, initial_dual_weights = \
        backend.check_arrays(Ks, Y, deltas, alpha, step_sizes, lipschitz_Ks,
                             initial_dual_weights)
    exp_deltas = backend.exp(deltas)

    if fit_intercept:
        Ks, Y, Ks_rows, Y_offset = _helper_intercept(Ks, Y)

    if initial_dual_weights is None:
        dual_weights = backend.zeros_like(Y)
    else:
        dual_weights = backend.copy(initial_dual_weights)

    if step_sizes is None:
        if lipschitz_Ks is None:
            lipschitz_Ks = compute_lipschitz_constants(
                Ks, random_state=random_state)
        if not double_K:
            lipschitz_Ks = backend.sqrt(lipschitz_Ks)

        total_lip = backend.matmul(lipschitz_Ks[None, :],
                                   exp_deltas)[0] + alpha
        step_sizes = 1. / total_lip

        if debug:
            assert not backend.any(backend.isnan(step_sizes))

    if isinstance(step_sizes, numbers.Number) or step_sizes.ndim == 0:
        step_sizes = backend.ones_like(Y, shape=(1, )) * step_sizes

    #######################
    # Gradient descent loop
    converged = backend.zeros_like(Y, dtype=backend.bool, shape=(n_targets))
    for i in range(max_iter):
        grads = _weighted_kernel_ridge_gradient(Ks, Y[:, ~converged],
                                                dual_weights[:, ~converged],
                                                exp_deltas=exp_deltas,
                                                alpha=alpha, double_K=double_K)
        update = step_sizes * grads
        dual_weights[:, ~converged] -= update

        ##########################
        # remove converged targets
        if tol is not None:
            relative_update = backend.abs(update / dual_weights[:, ~converged])
            relative_update[dual_weights[:, ~converged] == 0] = 0
            just_converged = backend.max(relative_update, 0) < tol

            if exp_deltas.shape[1] == just_converged.shape[0]:
                exp_deltas = exp_deltas[:, ~just_converged]
            if alpha.shape[0] == just_converged.shape[0]:
                alpha = alpha[~just_converged]
            if step_sizes.shape[0] == just_converged.shape[0]:
                step_sizes = step_sizes[~just_converged]
            converged[~converged] = just_converged

            if backend.all(converged):
                break

    if fit_intercept:
        intercept = Y_offset
        intercept -= ((Ks_rows @ dual_weights) * backend.exp(deltas)).sum(0)
        return dual_weights, intercept
    else:
        return dual_weights


def solve_weighted_kernel_ridge_conjugate_gradient(Ks, Y, deltas, alpha=1.,
                                                   fit_intercept=False,
                                                   initial_dual_weights=None,
                                                   max_iter=100, tol=1e-4,
                                                   n_targets_batch=None,
                                                   random_state=None):
    """Solve weighted kernel ridge regression using conjugate gradient.

    Solve the kernel ridge regression::

        w* = argmin_w ||K @ w - Y||^2 + alpha (w.T @ K @ w)

    where the kernel K is a weighted sum of multiple kernels::

        K = sum_i exp(deltas[i]) Ks[i]

    Parameters
    ----------
    Ks : array of shape (n_kernels, n_samples, n_samples)
        Input kernels.
    Y : torch.Tensor of shape (n_samples, n_targets)
        Target data.
    deltas : array of shape (n_kernels, ) or (n_kernels, n_targets)
        Kernel weights.
    alpha : float, or array of shape (n_targets, )
        Regularization parameter.
    fit_intercept : boolean
        Whether to fit an intercept. If False, Ks should be centered
        (see KernelCenterer), and Y must be zero-mean over samples.
    initial_dual_weights : array of shape (n_samples, n_targets)
        Initial kernel ridge coefficients.
    max_iter : int
        Maximum number of conjugate gradient step.
    tol : float > 0 or None
        Tolerance for the stopping criterion.
    n_targets_batch : int or None
        Size of the batch for over targets during cross-validation.
        Used for memory reasons. If None, uses all n_targets at once.
    random_state : int, or None
        Random generator seed. Not used.

    Returns
    -------
    dual_weights : array of shape (n_samples, n_targets)
        Kernel ridge coefficients.
    intercept : array of shape (n_targets,)
        Intercept. Only returned when fit_intercept is True.
    """
    backend = get_backend()
    n_targets = Y.shape[1]

    if deltas.ndim == 1:
        deltas = deltas[:, None]
    if isinstance(alpha, numbers.Number) or alpha.ndim == 0:
        alpha = backend.ones_like(Y, shape=(1, )) * alpha

    if Ks.shape[1] != Y.shape[0]:
        raise ValueError("Ks and Y must have the same number of samples.")
    if Ks.shape[1] != Ks.shape[2]:
        raise ValueError("Kernels must be square.")

    ###########################################################################
    # Batching over targets by simply calling the same function multiple times.
    if n_targets_batch is not None:

        dual_weights = backend.zeros_like(Y, device="cpu")
        if fit_intercept:
            intercept = backend.zeros_like(Y, shape=(n_targets, ),
                                           device="cpu")
        for start in range(0, n_targets, n_targets_batch):
            batch = slice(start, start + n_targets_batch)

            # Call on 1 batch of targets
            results = solve_weighted_kernel_ridge_conjugate_gradient(
                Ks=Ks,
                Y=Y[:, batch],
                deltas=_batch_or_skip(deltas, batch, axis=1),
                alpha=_batch_or_skip(alpha, batch, 0),
                fit_intercept=fit_intercept,
                initial_dual_weights=_batch_or_skip(initial_dual_weights,
                                                    batch, axis=2),
                max_iter=max_iter,
                tol=tol,
                random_state=random_state,
                n_targets_batch=None,
            )
            if fit_intercept:
                dual_weights[:, batch] = backend.to_cpu(results[0])
                intercept[batch] = backend.to_cpu(results[1])
            else:
                dual_weights[:, batch] = backend.to_cpu(results)

        if fit_intercept:
            return dual_weights, intercept
        else:
            return dual_weights

    ###################################################
    # Perform conjugate gradient on one batch of target
    Ks, Y, deltas, alpha, initial_dual_weights = backend.check_arrays(
        Ks, Y, deltas, alpha, initial_dual_weights)
    exp_deltas = backend.exp(deltas)

    if fit_intercept:
        Ks, Y, Ks_rows, Y_offset = _helper_intercept(Ks, Y)

    if initial_dual_weights is None:
        dual_weights = backend.zeros_like(Y)
    else:
        dual_weights = backend.copy(initial_dual_weights)

    # compute initial residual
    r = _weighted_kernel_ridge_gradient(Ks, Y, dual_weights,
                                        exp_deltas=exp_deltas, alpha=alpha,
                                        double_K=False)
    r *= -1
    p = backend.copy(r)
    new_squared_residual_norm = backend.norm(r, axis=0) ** 2

    #########################
    # Conjugate gradient loop
    converged = backend.zeros_like(Y, dtype=backend.bool, shape=(n_targets))
    for i in range(max_iter):
        Ks_x_p = backend.matmul(Ks, p)
        tmp = backend.matmul(backend.transpose(Ks_x_p, (2, 1, 0)),
                             backend.transpose(exp_deltas,
                                               (1, 0))[:, :, None])[..., 0]
        K_x_p_plus_reg = backend.transpose(tmp, (1, 0)) + alpha * p

        squared_residual_norm = new_squared_residual_norm
        squared_p_A_norm = backend.matmul(
            backend.transpose(p, (1, 0))[:, None],
            backend.transpose(K_x_p_plus_reg, (1, 0))[..., None])[:, 0, 0]

        squared_p_A_norm[squared_p_A_norm == 0] = 1
        alpha_step = squared_residual_norm / squared_p_A_norm

        update = alpha_step * p
        dual_weights[:, ~converged] += update

        r -= alpha_step * K_x_p_plus_reg

        new_squared_residual_norm = backend.norm(r, axis=0) ** 2

        beta = (new_squared_residual_norm) / (squared_residual_norm)
        p = r + beta * p

        ##########################
        # remove converged targets
        if tol is not None:
            relative_update = backend.abs(update / dual_weights[:, ~converged])
            relative_update[dual_weights[:, ~converged] == 0] = 0
            just_converged = backend.max(relative_update, 0) < tol

            r = r[:, ~just_converged]
            p = p[:, ~just_converged]
            new_squared_residual_norm = \
                new_squared_residual_norm[~just_converged]
            if exp_deltas.shape[1] == just_converged.shape[0]:
                exp_deltas = exp_deltas[:, ~just_converged]
            if alpha.shape[0] == just_converged.shape[0]:
                alpha = alpha[~just_converged]
            converged[~converged] = just_converged
            if backend.all(converged):
                break

    if fit_intercept:
        intercept = Y_offset
        intercept -= ((Ks_rows @ dual_weights) * backend.exp(deltas)).sum(0)
        return dual_weights, intercept
    else:
        return dual_weights


def solve_weighted_kernel_ridge_neumann_series(Ks, Y, deltas, alpha=1.,
                                               fit_intercept=False,
                                               max_iter=10, factor=0.0001,
                                               n_targets_batch=None, tol=None,
                                               random_state=None, debug=False):
    """Solve weighted kernel ridge regression using Neumann series.

    Solve the kernel ridge regression::

        w* = argmin_w ||K @ w - Y||^2 + alpha (w.T @ K @ w)

    where the kernel K is a weighted sum of multiple kernels::

        K = sum_i exp(deltas[i]) Ks[i]

    The Neumann series approximate the invert of K as K^-1 = sum_j (Id - K)^j.
    It is a poor approximation, so this solver should NOT be used to solve
    ridge. It is however useful during hyper-parameter gradient descent, as
    we do not need a good precision of the results, but merely the direction
    of the gradient.

    See [Lorraine, Vicol, & Duvenaud (2019). Optimizing Millions of
    Hyperparameters by Implicit Differentiation. arXiv:1911.02590].

    Parameters
    ----------
    Ks : array of shape (n_kernels, n_samples, n_samples)
        Input kernels.
    Y : torch.Tensor of shape (n_samples, n_targets)
        Target data.
    deltas : array of shape (n_kernels, ) or (n_kernels, n_targets)
        Kernel weights.
    alpha : float, or array of shape (n_targets, )
        Regularization parameter.
    fit_intercept : boolean
        Whether to fit an intercept. If False, Ks should be centered
        (see KernelCenterer), and Y must be zero-mean over samples.
    max_iter : int
        Number of terms in the Neumann series.
    factor : float, or array of shape (n_targets, )
        Factor used to allow convergence of the series. We actually invert
        (factor * K) instead of K, then multiply the result by factor.
    n_targets_batch : int or None
        Size of the batch for over targets during cross-validation.
        Used for memory reasons. If None, uses all n_targets at once.
    tol : None
        Not used.
    random_state : int, or None
        Random generator seed. Not used.
    debug : bool
        If True, check some intermediate computations.

    Returns
    -------
    dual_weights : array of shape (n_samples, n_targets)
        Kernel ridge coefficients.
    intercept : array of shape (n_targets,)
        Intercept. Only returned when fit_intercept is True.
    """
    backend = get_backend()

    if deltas.ndim == 1:
        deltas = deltas[:, None]
    if isinstance(alpha, numbers.Number) or alpha.ndim == 0:
        alpha = backend.ones_like(Y, shape=(1, )) * alpha
    if isinstance(factor, numbers.Number) or factor.ndim == 0:
        factor = backend.ones_like(Y, shape=(1, )) * factor

    if Ks.shape[1] != Y.shape[0]:
        raise ValueError("Ks and Y must have the same number of samples.")
    if Ks.shape[1] != Ks.shape[2]:
        raise ValueError("Kernels must be square.")

    ###########################################################################
    # Batching over targets by simply calling the same function multiple times.
    if n_targets_batch is not None:
        _, n_targets = Y.shape
        dual_weights = backend.zeros_like(Y, device="cpu")
        if fit_intercept:
            intercept = backend.zeros_like(Y, shape=(n_targets, ),
                                           device="cpu")
        for start in range(0, n_targets, n_targets_batch):
            batch = slice(start, start + n_targets_batch)

            # Call on 1 batch of targets
            results = solve_weighted_kernel_ridge_neumann_series(
                Ks=Ks,
                Y=Y[:, batch],
                deltas=_batch_or_skip(deltas, batch, axis=1),
                alpha=_batch_or_skip(alpha, batch, 0),
                fit_intercept=fit_intercept,
                max_iter=max_iter,
                factor=factor,
                tol=tol,
                random_state=random_state,
                n_targets_batch=None,
                debug=debug,
            )
            if fit_intercept:
                dual_weights[:, batch] = backend.to_cpu(results[0])
                intercept[batch] = backend.to_cpu(results[1])
            else:
                dual_weights[:, batch] = backend.to_cpu(results)

        if fit_intercept:
            return dual_weights, intercept
        else:
            return dual_weights

    ###################################################
    # Perform conjugate gradient on one batch of target

    Ks, Y, deltas, alpha, factor = backend.check_arrays(
        Ks, Y, deltas, alpha, factor)
    exp_deltas = backend.exp(deltas)

    if fit_intercept:
        Ks, Y, Ks_rows, Y_offset = _helper_intercept(Ks, Y)

    # product accumulator: product = (id_minus_K ** ii) @ Ys
    product = Y
    # sum accumulator: dual_weights = sum_ii product
    dual_weights = backend.zeros_like(Y)
    for ii in range(max_iter):
        product = (
            product * (1 - factor[None, :] * alpha[None, :]) -
            factor[None, :] * backend.sum(
                exp_deltas[:, None, :] * backend.matmul(Ks, product), axis=0))
        dual_weights += product

    dual_weights *= factor[None, :]

    if debug:
        assert not backend.any(backend.isinf(dual_weights))
        assert not backend.any(backend.isnan(dual_weights))

    if fit_intercept:
        intercept = Y_offset
        intercept -= ((Ks_rows @ dual_weights) * backend.exp(deltas)).sum(0)
        return dual_weights, intercept
    else:
        return dual_weights


_EIGH_CHOLESKY_RATIO_CACHE = {}
_EIGH_CHOLESKY_CACHE_MAX_SIZE = 128
_MPS_CHOLESKY_CACHE = {}

_DEFAULT_DELTAS_TOL_EPS_FACTOR = 16.0
_MIN_CHOL_SHIFTS_CUDA = 6
_MIN_CHOL_SHIFTS_CPU = 4
_CALIBRATION_MIN_SAMPLES = 64
_SMALL_N_MAX_CHOL_SHIFTS = 8
_DIAG_KERNEL_MAX_CHOL_SHIFTS = 12
_PSD_JITTER_EPS_FACTOR = 2.0


def solve_weighted_kernel_ridge_eigenvalues(
        Ks, Y, deltas, alpha=1., method="auto", fit_intercept=False,
        negative_eigenvalues="zeros", n_targets_batch=None, random_state=None,
        deltas_tol=None):
    """Solve weighted kernel ridge regression by grouping deltas.

    Solve the kernel ridge regression::

        w* = argmin_w ||K @ w - Y||^2 + alpha (w.T @ K @ w)

    where the kernel K for each target is a weighted sum of multiple kernels::

        K = sum_i exp(deltas[i]) Ks[i]

    Targets whose effective kernel weights ``exp(deltas)`` are proportional up
    to ``deltas_tol`` share the same normalized kernel ``K_g``. Depending on
    ``method`` and the number of distinct ``(scale, alpha)`` shifts in the
    group, each group is solved either via per-shift Cholesky factorizations or
    via a single kernel eigendecomposition.

    Parameters
    ----------
    Ks : array of shape (n_kernels, n_samples, n_samples)
        Input kernels.
    Y : array of shape (n_samples, n_targets)
        Target data.
    deltas : array of shape (n_kernels, ) or (n_kernels, n_targets)
        Log of kernel weights.
    alpha : float, or array of shape (n_targets, )
        Regularization parameter.
    method : str in {"auto", "cholesky", "eigh", "svd"}, default="auto"
        Method used to solve each grouped kernel:

        - "auto": chooses per group between Cholesky factorizations per
          distinct ``(scale, alpha)`` shift and ``"eigh"`` using a
          hardware-calibrated cost model, falling back to ``"eigh"`` if a
          kernel is not positive semi-definite or shifts are non-positive or
          non-finite.
        - "cholesky": solves via per-shift Cholesky factorizations whenever the
          grouped kernel is positive semi-definite and shifts are finite and
          positive, otherwise falling back to ``"eigh"``.
        - "eigh": diagonalizes every grouped kernel with eigendecomposition.
        - "svd": diagonalizes every grouped kernel via SVD.
    fit_intercept : boolean
        Whether to fit an intercept. If False, Ks should be centered
        (see KernelCenterer), and Y must be zero-mean over samples.
    negative_eigenvalues : str in {"nan", "error", "zeros", "ignore"}
        If the decomposition leads to negative eigenvalues (wrongly emerging
        from float32 errors, or from an indefinite kernel such as sigmoid):

        - "error" raises an error.
        - "zeros" replaces them with zeros.
        - "nan" returns nans if the regularization does not compensate
          twice the smallest negative value, else it ignores the problem.
        - "ignore" keeps them as they are, which gives the direct solution
          ``(K + alpha * I)^-1 @ Y``.
    n_targets_batch : int or None
        Size of the batch over targets when computing dual weights from the
        decomposition. Used for memory reasons. If None, uses all targets in
        each group at once on CPU and a working-memory-bounded batch (up to
        8192 targets) on GPU.
    random_state : int, or None
        Random generator seed. Not used.
    deltas_tol : float >= 0 or None
        Relative L-infinity tolerance on kernel-norm-weighted shares for
        grouping targets together. If None, uses ``16 * finfo(dtype).eps``. Set
        to 0 for strict exact grouping.

    Returns
    -------
    dual_weights : array of shape (n_samples, n_targets)
        Kernel ridge coefficients (stored on CPU memory).
    intercept : array of shape (n_targets,)
        Intercept (stored on CPU memory). Only returned when fit_intercept is
        True.
    """
    backend = get_backend()

    ###########################################################################
    # Validate inputs and center kernels/targets if fitting an intercept.
    Ks, Y, deltas, alpha = _validate_eigenvalues_inputs(
        Ks, Y, deltas, alpha, method=method,
        negative_eigenvalues=negative_eigenvalues,
        n_targets_batch=n_targets_batch, deltas_tol=deltas_tol)

    Ks_rows = None
    Y_offset = None
    if fit_intercept:
        Ks, Y, Ks_rows, Y_offset = _helper_intercept(Ks, Y)

    deltas_np = backend.to_numpy(deltas)
    del deltas
    alpha_np = backend.to_numpy(alpha).astype(np.float64, copy=False)

    ###########################################################################
    # Compute base-kernel norms and group targets with proportional weights.
    kernel_norms_np = _compute_base_kernel_norms(Ks, Ks_rows)
    group_gammas_np, scales_np, inverse_np = _group_deltas(
        deltas_np, deltas_tol=deltas_tol, kernel_norms_np=kernel_norms_np)

    n_kernels, n_samples, _ = Ks.shape
    _, n_targets = Y.shape
    n_groups = group_gammas_np.shape[1]
    device = getattr(Ks, "device", None)

    dtype_str = _dtype_to_str(Ks.dtype)
    finfo = np.finfo(dtype_str)
    eps = float(finfo.eps)
    tiny = float(getattr(finfo, "smallest_normal", finfo.tiny))
    max_float = float(finfo.max)
    shift_rtol = (
        0.0 if deltas_tol == 0 else _DEFAULT_DELTAS_TOL_EPS_FACTOR * eps)
    min_chol_shifts = (
        _MIN_CHOL_SHIFTS_CUDA
        if backend.name in ("torch_cuda", "cupy") else _MIN_CHOL_SHIFTS_CPU)

    if n_targets_batch is None and backend.is_in_gpu(Ks):
        n_targets_batch = _default_gpu_refit_batch(
            n_targets, n_samples, _array_itemsize(Ks))

    group_gammas = backend.asarray_like(group_gammas_np, Ks)
    Ks_flat = Ks.reshape(n_kernels, n_samples * n_samples)

    dual_weights = backend.zeros_like(
        Ks, shape=(n_samples, n_targets), device="cpu")
    Y_offset_cpu = backend.to_cpu(Y_offset) if fit_intercept else None
    intercept = (
        backend.to_cpu(backend.copy(Y_offset)) if fit_intercept else None)

    workspace = None
    base_psd = None
    if method in ("auto", "cholesky"):
        workspace = _make_cholesky_workspace(Ks[0], backend)
        if workspace is not None and n_groups > n_kernels:
            used_kernels = np.any(group_gammas_np > 0, axis=1)
            base_psd = _certify_base_kernels_psd(
                Ks=Ks,
                kernel_norms_np=kernel_norms_np,
                used_kernels=used_kernels,
                negative_eigenvalues=negative_eigenvalues,
                workspace=workspace,
                eps=eps,
                tiny=tiny,
            )

    ###########################################################################
    # Partition targets by group and solve one grouped kernel at a time.
    group_splits = _build_group_splits(inverse_np, n_groups, n_targets)
    remaining_multi_shifts = (
        _count_multi_shift_work(
            group_splits, n_targets, scales_np, alpha_np, min_chol_shifts)
        if method == "auto" else 0)

    for g, group_targets in group_splits:
        remaining_multi_shifts = _solve_single_group(
            g=g,
            group_targets=group_targets,
            Ks_flat=Ks_flat,
            Ks_rows=Ks_rows,
            Y=Y,
            Y_offset_cpu=Y_offset_cpu,
            alpha=alpha,
            alpha_np=alpha_np,
            group_gammas=group_gammas,
            group_gammas_np=group_gammas_np,
            scales_np=scales_np,
            kernel_norms_np=kernel_norms_np,
            n_samples=n_samples,
            n_targets=n_targets,
            device=device,
            dtype_str=dtype_str,
            eps=eps,
            tiny=tiny,
            max_float=max_float,
            shift_rtol=shift_rtol,
            min_chol_shifts=min_chol_shifts,
            remaining_multi_shifts=remaining_multi_shifts,
            method=method,
            negative_eigenvalues=negative_eigenvalues,
            n_targets_batch=n_targets_batch,
            workspace=workspace,
            base_psd=base_psd,
            dual_weights=dual_weights,
            intercept=intercept,
            backend=backend,
        )

    if fit_intercept:
        return dual_weights, intercept
    else:
        return dual_weights


def _validate_eigenvalues_inputs(Ks, Y, deltas, alpha, method,
                                 negative_eigenvalues, n_targets_batch,
                                 deltas_tol):
    """Validate shapes, dtypes, and parameters for the eigenvalues solver."""
    backend = get_backend()

    Ks, Y, deltas, alpha = backend.check_arrays(Ks, Y, deltas, alpha)
    if deltas.ndim == 1:
        deltas = deltas[:, None]
    if alpha.ndim == 0:
        alpha = backend.ones_like(Y, shape=(1, )) * alpha

    if Ks.shape[1] != Y.shape[0]:
        raise ValueError("Ks and Y must have the same number of samples.")
    if Ks.shape[1] != Ks.shape[2]:
        raise ValueError("Kernels must be square.")
    if Ks.shape[0] != deltas.shape[0]:
        raise ValueError("Inconsistent number of kernels.")
    if deltas.shape[1] not in (1, Y.shape[1]):
        raise ValueError("Inconsistent number of targets.")
    if alpha.shape[0] not in (1, Y.shape[1]):
        raise ValueError("Inconsistent number of targets.")
    if method not in ("auto", "cholesky", "eigh", "svd"):
        raise ValueError("Unknown method=%r." % (method, ))
    if negative_eigenvalues not in ("zeros", "error", "nan", "ignore"):
        raise ValueError("Unknown negative_eigenvalues=%r." %
                         (negative_eigenvalues, ))
    if n_targets_batch is not None and n_targets_batch <= 0:
        raise ValueError("n_targets_batch must be > 0, got %r." %
                         (n_targets_batch, ))
    if deltas_tol is not None and deltas_tol < 0:
        raise ValueError("deltas_tol must be >= 0 or None, got %r." %
                         (deltas_tol, ))

    return Ks, Y, deltas, alpha


def _compute_base_kernel_norms(Ks, Ks_rows):
    """Compute overflow-safe Frobenius (plus centering-row) norms per kernel."""
    n_kernels, n_samples, _ = Ks.shape
    sqrt_n = np.sqrt(max(n_samples, 1))
    norms = np.empty(n_kernels, dtype=np.float64)
    for k in range(n_kernels):
        norm_k = _safe_frobenius_norm(Ks[k])
        if Ks_rows is not None:
            norm_k += sqrt_n * _safe_frobenius_norm(Ks_rows[k])
        norms[k] = norm_k
    return norms


def _safe_frobenius_norm(arr):
    """Compute L2 / Frobenius norm without float32 squaring overflow."""
    backend = get_backend()
    max_val = float(backend.to_numpy(backend.max(backend.abs(arr))))
    if not np.isfinite(max_val) or max_val == 0.0:
        return max_val
    if max_val > 1e14:
        return max_val * float(backend.to_numpy(backend.norm(arr / max_val)))
    return float(backend.to_numpy(backend.norm(arr)))


def _group_deltas(deltas_np, deltas_tol=None, kernel_norms_np=None):
    """Group targets whose effective kernel weights exp(deltas) are proportional.

    Decompose ``exp(deltas[:, t]) = scales[t] * group_gammas[:, inverse[t]]``
    where targets whose kernel-norm-weighted shares agree within ``deltas_tol``
    in L-infinity norm are merged into the same group.

    Parameters
    ----------
    deltas_np : numpy.ndarray of shape (n_kernels, n_targets)
        Log kernel weights on CPU.
    deltas_tol : float >= 0 or None
        L-infinity tolerance on normalized kernel weights for merging targets
        into the same group. If None, uses ``16 * finfo(dtype).eps``. Set to 0
        for strict bitwise grouping.
    kernel_norms_np : numpy.ndarray of shape (n_kernels, ) or None
        Optional per-kernel Frobenius norms so tolerance merging bounds the
        relative perturbation ``||dK_t||_F / ||K_t||_F`` across unequal kernel
        scales.

    Returns
    -------
    group_gammas : numpy.ndarray of shape (n_kernels, n_groups)
        Kernel combination weights for each group (in ``deltas_np.dtype``).
    scales : numpy.ndarray of shape (n_targets, )
        Per-target total scale in ``float64``.
    inverse : numpy.ndarray of shape (n_targets, )
        Group index in ``[0, n_groups)`` for each target.
    """
    in_dtype = deltas_np.dtype
    if deltas_tol is None:
        deltas_tol = (
            _DEFAULT_DELTAS_TOL_EPS_FACTOR * float(np.finfo(in_dtype).eps))

    has_custom_norms = False
    rel_norms = None
    if kernel_norms_np is not None:
        norms = np.asarray(kernel_norms_np, dtype=np.float64)
        if np.all(np.isfinite(norms)) and np.any(norms > 0.0):
            has_custom_norms = True
            pos_med = float(np.median(norms[norms > 0.0]))
            rel_norms = np.where(norms > 0.0, norms / pos_med, 0.0)

    eff_gammas, eff_scales = _normalize_deltas(
        deltas_np, rel_norms=rel_norms)
    group_eff_gammas, inverse = _merge_close_gammas(
        eff_gammas, deltas_tol=deltas_tol)

    if not has_custom_norms:
        return (
            group_eff_gammas.astype(in_dtype, copy=False),
            eff_scales,
            inverse,
        )

    return _unscale_grouped_gammas(
        group_eff_gammas, eff_scales, inverse, rel_norms, in_dtype)


def _normalize_deltas(deltas_np, rel_norms=None):
    """Decompose exp(deltas_np) into float64 normalized shares and scales."""
    n_kernels, n_targets = deltas_np.shape
    gammas = np.full((n_kernels, n_targets), 1.0 / n_kernels, dtype=np.float64)
    scales = np.zeros(n_targets, dtype=np.float64)

    zero_kernels = (
        (rel_norms <= 0.0) if rel_norms is not None
        else np.zeros(n_kernels, dtype=bool))
    log_rel_norms = (
        np.where(
            zero_kernels, -np.inf,
            np.log(np.where(zero_kernels, 1.0, rel_norms)))
        if rel_norms is not None else None)

    # Classify columns while keeping NaN > +inf > all-(-inf) > finite precedence.
    nan_cols = np.any(np.isnan(deltas_np), axis=0)
    posinf_entries = deltas_np == np.inf
    posinf_cols = ~nan_cols & np.any(posinf_entries, axis=0)
    neginf_cols = ~nan_cols & ~posinf_cols & np.all(deltas_np == -np.inf, axis=0)
    finite_cols = ~(nan_cols | posinf_cols | neginf_cols)

    if np.any(nan_cols):
        scales[nan_cols] = np.nan

    if np.any(posinf_cols):
        inf_mask = posinf_entries[:, posinf_cols].astype(np.float64)
        if rel_norms is not None:
            weighted_inf = inf_mask * rel_norms[:, None]
            w_sum = np.sum(weighted_inf, axis=0, keepdims=True)
            use_weighted = w_sum[0] > 0.0
            if np.any(use_weighted):
                inf_mask[:, use_weighted] = weighted_inf[:, use_weighted]
        gammas[:, posinf_cols] = (
            inf_mask / np.sum(inf_mask, axis=0, keepdims=True))
        scales[posinf_cols] = np.inf

    if np.any(finite_cols):
        d_fin = deltas_np[:, finite_cols].astype(np.float64)
        if log_rel_norms is not None:
            d_fin = d_fin + log_rel_norms[:, None]
        d_max = np.max(d_fin, axis=0, keepdims=True)
        active = d_max[0] > -np.inf
        if np.any(active):
            d_act = d_fin[:, active]
            d_act_max = d_max[:, active]
            with np.errstate(over="ignore", under="ignore"):
                weights = np.exp(d_act - d_act_max)
                weight_sum = np.sum(weights, axis=0, keepdims=True)
                active_cols = np.flatnonzero(finite_cols)[active]
                gammas[:, active_cols] = weights / weight_sum
                scales[active_cols] = np.exp(
                    d_act_max[0] + np.log(weight_sum[0]))

    return gammas, scales


def _unscale_grouped_gammas(group_eff_gammas, eff_scales, inverse, rel_norms,
                            in_dtype):
    """Map norm-weighted group shares back to raw kernel combination weights."""
    n_kernels, n_groups = group_eff_gammas.shape
    tiny_in = float(getattr(
        np.finfo(in_dtype), "smallest_normal", np.finfo(in_dtype).tiny))
    zero_kernels = rel_norms <= 0.0

    group_weights_64 = np.zeros((n_kernels, n_groups), dtype=np.float64)
    scale_mult = np.ones(n_groups, dtype=np.float64)

    for g in range(n_groups):
        col = group_eff_gammas[:, g]
        pos_k = (col > 0.0) & (~zero_kernels)
        if not np.any(pos_k):
            group_weights_64[:, g] = col
            continue
        r_act = rel_norms[pos_k]
        mid_g = np.sqrt(np.min(r_act) * np.max(r_act))
        raw_w = col[pos_k] * (mid_g / r_act)
        w_sum = float(np.sum(raw_w))
        if float(np.min(raw_w)) / w_sum >= tiny_in:
            group_weights_64[pos_k, g] = raw_w / w_sum
            scale_mult[g] = w_sum / mid_g
        else:
            group_weights_64[pos_k, g] = raw_w
            scale_mult[g] = 1.0 / mid_g

    scales_64 = eff_scales * scale_mult[inverse]
    return group_weights_64.astype(in_dtype, copy=False), scales_64, inverse


def _merge_close_gammas(gammas, deltas_tol):
    """Deduplicate normalized kernel-weight columns within L-inf tolerance."""
    n_kernels, n_targets = gammas.shape
    dtype = gammas.dtype

    if n_targets == 1:
        return gammas, np.zeros(1, dtype=np.int64)
    if n_kernels == 1:
        return (
            np.ones((1, 1), dtype=dtype),
            np.zeros(n_targets, dtype=np.int64),
        )

    uniq_gammas_T, uniq_inv, uniq_counts = np.unique(
        np.ascontiguousarray(gammas.T),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    uniq_inv = np.reshape(uniq_inv, (-1, ))
    uniq_gammas = uniq_gammas_T.T
    n_uniq = uniq_gammas.shape[1]
    if deltas_tol == 0 or n_uniq == 1:
        return uniq_gammas.astype(dtype, copy=False), uniq_inv

    # Project onto positive normalized weights (sum = 1). By the triangle
    # inequality, |w @ x - w @ y| <= ||x - y||_inf, so L-inf neighbors stay
    # within deltas_tol along the sorted 1D projection.
    proj_weights = np.sqrt(np.arange(1, n_kernels + 1, dtype=np.float64))
    proj_weights /= proj_weights.sum()
    proj = proj_weights @ uniq_gammas.astype(np.float64)
    order = np.argsort(proj, kind="mergesort")
    proj_sorted = proj[order]
    gammas_sorted = uniq_gammas[:, order]
    proj_tol = float(deltas_tol) * (1.0 + 1e-12)

    cluster_of_uniq = np.empty(n_uniq, dtype=np.int64)
    rep_projs = []
    rep_cols = []
    for pos in range(n_uniq):
        col = gammas_sorted[:, pos]
        p_val = proj_sorted[pos]
        matched = -1
        for r_id in range(len(rep_projs) - 1, -1, -1):
            if p_val - rep_projs[r_id] > proj_tol:
                break
            if np.max(np.abs(col - rep_cols[r_id])) <= deltas_tol:
                matched = r_id
                break
        if matched == -1:
            matched = len(rep_projs)
            rep_projs.append(p_val)
            rep_cols.append(col)
        cluster_of_uniq[order[pos]] = matched

    n_groups = len(rep_cols)
    group_gammas_64 = np.zeros((n_kernels, n_groups), dtype=np.float64)
    np.add.at(
        group_gammas_64.T,
        cluster_of_uniq,
        uniq_gammas_T.astype(np.float64) * uniq_counts[:, None],
    )
    group_gammas_64 /= np.sum(group_gammas_64, axis=0, keepdims=True)
    return group_gammas_64.astype(dtype, copy=False), cluster_of_uniq[uniq_inv]


def _build_group_splits(inverse_np, n_groups, n_targets):
    """Return list of (group_index, group_targets_or_None) for non-empty groups."""
    if n_groups == 1:
        return [(0, None)]

    order = np.argsort(inverse_np, kind="mergesort")
    counts = np.bincount(inverse_np, minlength=n_groups)
    starts = np.concatenate([[0], np.cumsum(counts)])
    splits = []
    for g in range(n_groups):
        lo, hi = int(starts[g]), int(starts[g + 1])
        if hi > lo:
            splits.append((g, order[lo:hi]))
    return splits


def _count_multi_shift_work(group_splits, n_targets, scales_np, alpha_np,
                            min_chol_shifts):
    """Count total unique shifts across groups that have > min_chol_shifts shifts."""
    total_multi_shifts = 0
    for _, group_targets in group_splits:
        n_group = n_targets if group_targets is None else len(group_targets)
        if n_group <= min_chol_shifts:
            continue
        k_est = _estimate_group_unique_shifts(
            group_targets, n_targets, scales_np, alpha_np)
        if k_est > min_chol_shifts:
            total_multi_shifts += k_est
    return total_multi_shifts


def _estimate_group_unique_shifts(group_targets, n_targets, scales_np,
                                  alpha_np):
    """Estimate number of distinct positive finite shifts in a group on CPU."""
    scales_g, alphas_g = _extract_group_scales_and_alphas(
        group_targets, n_targets, scales_np, alpha_np)
    pos = (
        np.isfinite(scales_g)
        & np.isfinite(alphas_g)
        & (scales_g > 0.0)
        & (alphas_g > 0.0)
    )
    if not np.any(pos):
        return 0
    with np.errstate(over="ignore"):
        shifts = alphas_g[pos] / scales_g[pos]
    return int(len(np.unique(shifts)))


def _solve_single_group(
        g, group_targets, Ks_flat, Ks_rows, Y, Y_offset_cpu, alpha, alpha_np,
        group_gammas, group_gammas_np, scales_np, kernel_norms_np, n_samples,
        n_targets, device, dtype_str, eps, tiny, max_float, shift_rtol,
        min_chol_shifts, remaining_multi_shifts, method, negative_eigenvalues,
        n_targets_batch, workspace, base_psd, dual_weights, intercept,
        backend):
    """Solve one grouped kernel via shortcut, Cholesky, or eigendecomp."""
    scales_g, alphas_g = _extract_group_scales_and_alphas(
        group_targets, n_targets, scales_np, alpha_np)
    nan_mask = (
        np.isnan(scales_g)
        | np.isnan(alphas_g)
        | (np.isinf(scales_g) & np.isinf(alphas_g))
    )
    valid = ~nan_mask
    has_pos_scale = bool(np.any((scales_g[valid] > 0.0)
                                & ~np.isinf(alphas_g[valid])))

    # Fast path across all methods when every valid target has scale == 0 or
    # alpha == +inf: w = Y / alpha and intercept = Y_offset with 0 kernel ops.
    if not has_pos_scale and np.all(alphas_g[valid] > 0.0):
        _write_trivial_group_targets(
            Y=Y,
            Y_offset_cpu=Y_offset_cpu,
            alpha=alpha,
            device=device,
            n_targets_batch=n_targets_batch,
            dual_weights=dual_weights,
            intercept=intercept,
            nan_targets=_global_indices(group_targets, nan_mask),
            zero_targets=_global_indices(group_targets, valid),
            backend=backend,
        )
        return remaining_multi_shifts

    K_group = backend.matmul(group_gammas[:, g], Ks_flat).reshape(
        n_samples, n_samples)
    K_group_rows = (
        backend.matmul(group_gammas[:, g], Ks_rows)
        if Ks_rows is not None else None)

    eig_decomp = None
    if method in ("auto", "cholesky") and workspace is not None:
        n_group = n_targets if group_targets is None else len(group_targets)
        k_est = (
            _estimate_group_unique_shifts(
                group_targets, n_targets, scales_np, alpha_np)
            if method == "auto" and n_group > min_chol_shifts else 0)

        weights_g_64 = group_gammas_np[:, g].astype(np.float64, copy=False)
        psd_ok, strict_spd, kernel_norm_g, jitter_g = _check_group_psd(
            K_group=K_group,
            K_group_rows=K_group_rows,
            weights_g_64=weights_g_64,
            kernel_norms_np=kernel_norms_np,
            n_samples=n_samples,
            negative_eigenvalues=negative_eigenvalues,
            workspace=workspace,
            base_psd=base_psd,
            eps=eps,
            tiny=tiny,
        )

        plan = None
        if psd_ok:
            plan = _classify_group_shifts(
                group_targets=group_targets,
                scales_g=scales_g,
                alphas_g=alphas_g,
                nan_mask=nan_mask,
                valid=valid,
                strict_spd=strict_spd,
                kernel_norm_g=kernel_norm_g,
                jitter_g=jitter_g,
                scales_np=scales_np,
                negative_eigenvalues=negative_eigenvalues,
                eps=eps,
                tiny=tiny,
                max_float=max_float,
                shift_rtol=shift_rtol,
            )

        solver_choice = "eigh"
        if plan is not None:
            solver_choice, eig_decomp = _choose_group_solver(
                K_group=K_group,
                k_g=len(plan["unique_shifts"]),
                strict_spd=strict_spd,
                kernel_norm_g=kernel_norm_g,
                jitter_g=jitter_g,
                has_pos_scale=has_pos_scale,
                n_samples=n_samples,
                device=device,
                dtype_str=dtype_str,
                eps=eps,
                tiny=tiny,
                min_chol_shifts=min_chol_shifts,
                remaining_multi_shifts=remaining_multi_shifts,
                method=method,
                negative_eigenvalues=negative_eigenvalues,
                workspace=workspace,
                backend=backend,
            )

        if k_est > min_chol_shifts:
            remaining_multi_shifts -= k_est

        if solver_choice == "cholesky":
            if _try_solve_group_cholesky(
                    K_group=K_group,
                    K_group_rows=K_group_rows,
                    plan=plan,
                    Y=Y,
                    Y_offset_cpu=Y_offset_cpu,
                    alpha=alpha,
                    n_targets=n_targets,
                    device=device,
                    n_targets_batch=n_targets_batch,
                    workspace=workspace,
                    dual_weights=dual_weights,
                    intercept=intercept,
                    backend=backend):
                del K_group
                return remaining_multi_shifts

    diag_method = "svd" if method == "svd" else "eigh"
    if eig_decomp is None:
        eig_decomp = _diagonalize_symmetric_kernel(
            K_group, method=diag_method,
            negative_eigenvalues=negative_eigenvalues,
            has_positive_scale=has_pos_scale, K_rows=K_group_rows)
    del K_group

    _solve_group_with_eigendecomp(
        eig_decomp=eig_decomp,
        K_group_rows=K_group_rows,
        group_targets=group_targets,
        scales_g=scales_g,
        alphas_g=alphas_g,
        Y=Y,
        Y_offset_cpu=Y_offset_cpu,
        n_targets=n_targets,
        device=device,
        tiny=tiny,
        max_float=max_float,
        n_targets_batch=n_targets_batch,
        dual_weights=dual_weights,
        intercept=intercept,
        backend=backend,
    )
    del eig_decomp
    return remaining_multi_shifts


def _certify_base_kernels_psd(Ks, kernel_norms_np, used_kernels,
                              negative_eigenvalues, workspace, eps, tiny):
    """Pre-certify base kernels (strict SPD and jittered PSD) via Cholesky."""
    n_kernels = Ks.shape[0]
    strict_ok = np.zeros(n_kernels, dtype=bool)
    psd_ok = np.zeros(n_kernels, dtype=bool)
    jitters = np.zeros(n_kernels, dtype=np.float64)

    for k in range(n_kernels):
        if not used_kernels[k]:
            continue
        norm_k = kernel_norms_np[k]
        if not np.isfinite(norm_k):
            continue
        jitter_k = max(_PSD_JITTER_EPS_FACTOR * eps * norm_k, tiny)
        jitters[k] = jitter_k
        if workspace["check_psd"](Ks[k], -2.0 * jitter_k):
            strict_ok[k] = True
            psd_ok[k] = True
        elif (negative_eigenvalues != "error"
              and workspace["check_psd"](Ks[k], jitter_k)):
            psd_ok[k] = True

    return {"strict_ok": strict_ok, "psd_ok": psd_ok, "jitters": jitters}


def _check_group_psd(K_group, K_group_rows, weights_g_64, kernel_norms_np,
                     n_samples, negative_eigenvalues, workspace, base_psd,
                     eps, tiny):
    """Check positive semi-definiteness (strict SPD first, then jittered)."""
    if base_psd is not None:
        active = weights_g_64 > 0.0
        if np.any(active) and np.all(base_psd["psd_ok"][active]):
            strict_spd = bool(np.all(base_psd["strict_ok"][active]))
            kernel_norm_g = float(weights_g_64 @ kernel_norms_np)
            jitter_g = (
                0.0 if strict_spd else max(
                    float(weights_g_64 @ base_psd["jitters"]) * 1.25, tiny))
            return True, strict_spd, kernel_norm_g, jitter_g

    kernel_norm_g = _safe_frobenius_norm(K_group)
    if K_group_rows is not None:
        kernel_norm_g += (
            np.sqrt(max(n_samples, 1)) * _safe_frobenius_norm(K_group_rows))
    if not np.isfinite(kernel_norm_g):
        return False, False, np.nan, np.nan

    jitter_g = max(_PSD_JITTER_EPS_FACTOR * eps * kernel_norm_g, tiny)
    if workspace["check_psd"](K_group, -2.0 * jitter_g):
        return True, True, kernel_norm_g, 0.0
    if negative_eigenvalues == "error":
        return False, False, kernel_norm_g, jitter_g

    ok = workspace["check_psd"](K_group, jitter_g)
    return ok, False, kernel_norm_g, jitter_g


def _choose_group_solver(K_group, k_g, strict_spd, kernel_norm_g, jitter_g,
                         has_pos_scale, n_samples, device, dtype_str, eps,
                         tiny, min_chol_shifts, remaining_multi_shifts, method,
                         negative_eigenvalues, workspace, backend):
    """Choose between Cholesky and eigh, calibrating hardware ratio once."""
    if method == "cholesky" or k_g <= min_chol_shifts:
        return "cholesky", None
    if n_samples < _CALIBRATION_MIN_SAMPLES:
        return ("cholesky" if k_g <= _SMALL_N_MAX_CHOL_SHIFTS else "eigh"), None

    half_octave = int(round(2.0 * np.log2(n_samples)))
    threads = _get_backend_threads(backend)
    cache_key = (backend.name, str(device), dtype_str, threads, half_octave)
    cached_ratio = _EIGH_CHOLESKY_RATIO_CACHE.get(cache_key)
    if cached_ratio is not None:
        return ("cholesky" if k_g <= cached_ratio else "eigh"), None

    if remaining_multi_shifts <= 2 * min_chol_shifts:
        return "cholesky", None

    # Do not calibrate global ratio on diagonal matrices where syevd skips QR.
    diag_norm = _safe_frobenius_norm(backend.diagonal_view(K_group))
    if kernel_norm_g <= 1.0001 * diag_norm:
        return (
            ("cholesky" if k_g <= _DIAG_KERNEL_MAX_CHOL_SHIFTS else "eigh"),
            None,
        )

    calib_shift = (
        max(_PSD_JITTER_EPS_FACTOR * eps * kernel_norm_g, tiny)
        if strict_spd else jitter_g)
    n_chol_trials = (
        2 if n_samples < 1024
        and backend.name not in ("torch_cuda", "cupy") else 1)
    t_chol = float("inf")
    for _ in range(n_chol_trials):
        workspace["sync"]()
        t0 = time.perf_counter()
        workspace["check_psd"](K_group, calib_shift)
        workspace["sync"]()
        t_chol = min(t_chol, time.perf_counter() - t0)

    calib_neg_ev = "zeros" if strict_spd else negative_eigenvalues
    t1 = time.perf_counter()
    eig_decomp = _diagonalize_symmetric_kernel(
        K_group, method="eigh", negative_eigenvalues=calib_neg_ev,
        has_positive_scale=has_pos_scale)
    workspace["sync"]()
    t_eigh = time.perf_counter() - t1

    ratio = max(float(min_chol_shifts), t_eigh / max(t_chol, 1e-9))
    if len(_EIGH_CHOLESKY_RATIO_CACHE) >= _EIGH_CHOLESKY_CACHE_MAX_SIZE:
        _EIGH_CHOLESKY_RATIO_CACHE.pop(next(iter(_EIGH_CHOLESKY_RATIO_CACHE)))
    _EIGH_CHOLESKY_RATIO_CACHE[cache_key] = ratio
    return "eigh", eig_decomp


def _get_backend_threads(backend):
    """Return active CPU thread count for CPU backends, or 0 for GPU."""
    if backend.name == "torch":
        import torch
        return int(torch.get_num_threads())
    return 0


def _extract_group_scales_and_alphas(group_targets, n_targets, scales_np,
                                     alpha_np):
    """Extract 1D float64 scales and alphas arrays for one group."""
    n_group = n_targets if group_targets is None else len(group_targets)
    if scales_np.shape[0] == 1:
        scales_g = np.full(n_group, float(scales_np[0]), dtype=np.float64)
    elif group_targets is None:
        scales_g = scales_np
    else:
        scales_g = scales_np[group_targets]

    if alpha_np.shape[0] == 1:
        alphas_g = np.full(n_group, float(alpha_np[0]), dtype=np.float64)
    elif group_targets is None:
        alphas_g = alpha_np
    else:
        alphas_g = alpha_np[group_targets]

    return scales_g, alphas_g


def _global_indices(group_targets, local_mask):
    """Map a local boolean mask onto global target indices."""
    local_idx = np.flatnonzero(local_mask)
    if group_targets is None:
        return local_idx
    return group_targets[local_idx]


def _to_index_pair(idx_np, device):
    """Create (device_indices, cpu_indices) without cross-GPU leaks."""
    backend = get_backend()
    return (
        backend.asarray(idx_np, device=device),
        backend.asarray(idx_np, device="cpu"),
    )


def _classify_group_shifts(group_targets, scales_g, alphas_g, nan_mask, valid,
                           strict_spd, kernel_norm_g, jitter_g, scales_np,
                           negative_eigenvalues, eps, tiny, max_float,
                           shift_rtol):
    """Partition group targets into NaN, zero/asymptotic, and Cholesky shifts.

    Returns None when Cholesky is inapplicable (infinite scales, non-positive
    alphas, extreme subnormal/overflowing working-dtype scales, or shifts too
    close to zero relative to roundoff jitter).
    """
    if np.any(np.isinf(scales_g[valid])) or np.any(alphas_g[valid] <= 0.0):
        return None

    inf_alpha = valid & np.isinf(alphas_g)
    zero_mask = (valid & (scales_g == 0.0)) | inf_alpha
    pos_mask = valid & (scales_g > 0.0) & (~inf_alpha)
    asymptotic_cutoff = max(kernel_norm_g, tiny) / (eps * eps)

    if strict_spd or negative_eigenvalues == "error":
        min_shift_allowed = 0.0
    elif negative_eigenvalues in ("nan", "ignore"):
        min_shift_allowed = 4.0 * jitter_g
    else:
        min_shift_allowed = (50.0 if eps > 1e-10 else 1e4) * jitter_g

    pos_local_idx = np.flatnonzero(pos_mask)
    with np.errstate(over="ignore"):
        raw_shifts = alphas_g[pos_local_idx] / scales_g[pos_local_idx]
    asymp_local = raw_shifts > asymptotic_cutoff
    if np.any(asymp_local):
        zero_mask[pos_local_idx[asymp_local]] = True
        keep = ~asymp_local
        pos_local_idx = pos_local_idx[keep]
        raw_shifts = raw_shifts[keep]

    nan_targets = _global_indices(group_targets, nan_mask)
    zero_targets = _global_indices(group_targets, zero_mask)

    if len(pos_local_idx) == 0:
        return {
            "nan_targets": nan_targets,
            "zero_targets": zero_targets,
            "pos_targets": np.empty(0, dtype=np.int64),
            "pos_scales": np.empty(0, dtype=np.float64),
            "unique_shifts": np.empty(0, dtype=np.float64),
            "shift_bounds": np.zeros(1, dtype=np.int64),
            "is_contiguous": False,
        }

    kept_scales = scales_g[pos_local_idx]
    min_shift = float(np.min(raw_shifts))
    max_shift = float(np.max(raw_shifts))
    min_scale = float(np.min(kept_scales))
    max_scale = float(np.max(kept_scales))
    if (min_shift <= 0.0
            or min_shift < min_shift_allowed
            or max_shift > 0.1 * max_float
            or (kernel_norm_g + max_shift) > 0.5 * max_float
            or min_scale < tiny
            or max_scale > 0.1 * max_float):
        return None

    order = np.argsort(raw_shifts, kind="mergesort")
    sorted_shifts = raw_shifts[order]
    sorted_local = pos_local_idx[order]
    sorted_scales = kept_scales[order]
    unique_shifts, shift_bounds = _merge_shift_clusters(
        sorted_shifts, shift_rtol)

    is_contiguous = (
        group_targets is None
        and len(nan_targets) == 0
        and len(zero_targets) == 0
        and len(unique_shifts) == 1
        and scales_np.shape[0] == 1
    )
    pos_targets = (
        None if is_contiguous else (
            sorted_local if group_targets is None
            else group_targets[sorted_local]))

    return {
        "nan_targets": nan_targets,
        "zero_targets": zero_targets,
        "pos_targets": pos_targets,
        "pos_scales": sorted_scales,
        "unique_shifts": unique_shifts,
        "shift_bounds": shift_bounds,
        "is_contiguous": is_contiguous,
    }


def _merge_shift_clusters(sorted_shifts, shift_rtol):
    """Collapse exact and relatively-close sorted Cholesky shifts."""
    n_pos = len(sorted_shifts)
    if n_pos == 1:
        return sorted_shifts, np.array([0, 1], dtype=np.int64)

    exact_splits = np.flatnonzero(sorted_shifts[1:] != sorted_shifts[:-1]) + 1
    run_starts = np.concatenate([[0], exact_splits])
    run_shifts = sorted_shifts[run_starts]

    if (shift_rtol == 0.0
            or len(run_shifts) == 1
            or np.all((run_shifts[1:] - run_shifts[:-1])
                      > shift_rtol * run_shifts[:-1])):
        return run_shifts, np.concatenate([run_starts, [n_pos]])

    kept_shifts = [float(run_shifts[0])]
    kept_starts = [int(run_starts[0])]
    head_shift = kept_shifts[0]
    for idx in range(1, len(run_shifts)):
        s_val = float(run_shifts[idx])
        if (s_val - head_shift) > shift_rtol * head_shift:
            kept_shifts.append(s_val)
            kept_starts.append(int(run_starts[idx]))
            head_shift = s_val
    kept_starts.append(n_pos)
    return (
        np.asarray(kept_shifts, dtype=np.float64),
        np.asarray(kept_starts, dtype=np.int64),
    )


def _try_solve_group_cholesky(K_group, K_group_rows, plan, Y, Y_offset_cpu,
                              alpha, n_targets, device, n_targets_batch,
                              workspace, dual_weights, intercept, backend):
    """Solve one group using Cholesky factorizations; return False on fail."""
    unique_shifts = plan["unique_shifts"]
    bounds = plan["shift_bounds"]

    if plan["is_contiguous"]:
        step = n_targets if n_targets_batch is None else n_targets_batch
        workspace["reset"]()
        workspace["factor"](K_group, float(unique_shifts[0]))
        if not workspace["succeeded"]():
            return False
        inv_scale = float(1.0 / plan["pos_scales"][0])
        for start in range(0, n_targets, step):
            batch = slice(start, min(start + step, n_targets))
            W_tilde = workspace["solve"](Y[:, batch])
            if K_group_rows is not None:
                # Enforce 1^T w = 0 on centered kernel's constant nullspace.
                W_tilde = W_tilde - W_tilde.mean(0)
                shift_b = backend.matmul(K_group_rows[None, :], W_tilde)[0]
                intercept[batch] = (
                    Y_offset_cpu[batch] - backend.to_cpu(shift_b))
            dual_weights[:, batch] = backend.to_cpu(W_tilde * inv_scale)
            del W_tilde
        return True

    pos_cpu = plan["pos_targets"]
    pos_scales = plan["pos_scales"]
    n_pos = len(pos_cpu)
    if n_pos > 0:
        step = n_pos if n_targets_batch is None else n_targets_batch
        if n_pos <= step:
            pos_dev, pos_idx_cpu = _to_index_pair(pos_cpu, device)
            # Fancy indexing creates a fresh buffer; overwrite slices in-place
            # to avoid allocating a second (n_samples, n_pos) tensor on GPU.
            W_group = Y[:, pos_dev]
            shift_vec = (
                backend.zeros_like(W_group, shape=(n_pos, ))
                if K_group_rows is not None else None)

            workspace["reset"]()
            for shift_val, s_lo, s_hi in zip(
                    unique_shifts, bounds[:-1], bounds[1:]):
                lo, hi = int(s_lo), int(s_hi)
                workspace["factor"](K_group, float(shift_val))
                W_tilde = workspace["solve"](W_group[:, lo:hi])
                if shift_vec is not None:
                    W_tilde = W_tilde - W_tilde.mean(0)
                    shift_vec[lo:hi] = backend.matmul(
                        K_group_rows[None, :], W_tilde)[0]
                W_group[:, lo:hi] = W_tilde
                del W_tilde

            if not workspace["succeeded"]():
                return False

            scale_dev = backend.asarray_like(pos_scales, W_group)
            W_group /= scale_dev[None, :]
            dual_weights[:, pos_idx_cpu] = backend.to_cpu(W_group)
            if shift_vec is not None:
                intercept[pos_idx_cpu] = (
                    Y_offset_cpu[pos_idx_cpu] - backend.to_cpu(shift_vec))
            del W_group
        else:
            for shift_val, s_lo, s_hi in zip(
                    unique_shifts, bounds[:-1], bounds[1:]):
                lo, hi = int(s_lo), int(s_hi)
                workspace["reset"]()
                workspace["factor"](K_group, float(shift_val))
                if not workspace["succeeded"]():
                    return False
                for start in range(lo, hi, step):
                    end = min(start + step, hi)
                    sub_dev, sub_idx_cpu = _to_index_pair(
                        pos_cpu[start:end], device)
                    W_tilde = workspace["solve"](Y[:, sub_dev])
                    if K_group_rows is not None:
                        W_tilde = W_tilde - W_tilde.mean(0)
                        shift_b = backend.matmul(
                            K_group_rows[None, :], W_tilde)[0]
                        intercept[sub_idx_cpu] = (
                            Y_offset_cpu[sub_idx_cpu]
                            - backend.to_cpu(shift_b))
                    scale_b = backend.asarray_like(
                        pos_scales[start:end], W_tilde)
                    W_tilde /= scale_b[None, :]
                    dual_weights[:, sub_idx_cpu] = backend.to_cpu(W_tilde)
                    del W_tilde

    _write_trivial_group_targets(
        Y=Y,
        Y_offset_cpu=Y_offset_cpu,
        alpha=alpha,
        device=device,
        n_targets_batch=n_targets_batch,
        dual_weights=dual_weights,
        intercept=intercept,
        nan_targets=plan["nan_targets"],
        zero_targets=plan["zero_targets"],
        backend=backend,
    )
    return True


def _write_trivial_group_targets(Y, Y_offset_cpu, alpha, device,
                                 n_targets_batch, dual_weights, intercept,
                                 nan_targets, zero_targets, backend):
    """Write dual weights and intercepts for NaN and zero/asymptotic targets."""
    if len(nan_targets) > 0:
        nan_idx_cpu = backend.asarray(nan_targets, device="cpu")
        dual_weights[:, nan_idx_cpu] = float("nan")
        if intercept is not None:
            intercept[nan_idx_cpu] = float("nan")

    if len(zero_targets) > 0:
        step = (len(zero_targets)
                if n_targets_batch is None else n_targets_batch)
        for start in range(0, len(zero_targets), step):
            idx_np = zero_targets[start:start + step]
            idx_dev, idx_cpu_arr = _to_index_pair(idx_np, device)
            alpha_b = _batch_or_skip(alpha, idx_dev, 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                w_zero = Y[:, idx_dev] / alpha_b[None, :]
            dual_weights[:, idx_cpu_arr] = backend.to_cpu(w_zero)
            if intercept is not None:
                intercept[idx_cpu_arr] = Y_offset_cpu[idx_cpu_arr]


def _make_torch_cholesky_workspace(K_ref):
    """Allocate reusable single-(n, n) PyTorch Cholesky workspace."""
    import torch

    n = K_ref.shape[0]
    state = {"failed": False}
    orig_device = K_ref.device
    work_device = orig_device
    if orig_device.type == "mps" and not _mps_supports_cholesky(K_ref):
        work_device = torch.device("cpu")
    L_buf = torch.empty((n, n), dtype=K_ref.dtype, device=work_device)
    info_buf = torch.zeros((), dtype=torch.int32, device=work_device)
    bad_info = torch.zeros((), dtype=torch.int32, device=work_device)

    def reset():
        state["failed"] = False
        bad_info.zero_()

    def _run_cholesky(K_mat, shift, store_factor):
        L_buf.copy_(K_mat)
        if shift != 0.0:
            L_buf.diagonal().add_(float(shift))
        torch.linalg.cholesky_ex(
            L_buf, check_errors=False, out=(L_buf, info_buf))
        if store_factor:
            bad_info.bitwise_or_(info_buf)
            return True
        return int(info_buf.item()) == 0

    def check_psd(K_mat, shift=0.0):
        return _run_cholesky(K_mat, shift, store_factor=False)

    def factor(K_mat, shift=0.0):
        if state["failed"]:
            return
        if not _run_cholesky(K_mat, shift, store_factor=True):
            state["failed"] = True

    def solve(Y_rhs):
        if state["failed"]:
            return Y_rhs
        rhs = (
            Y_rhs.to(work_device)
            if work_device != orig_device else Y_rhs)
        # Two triangular solves avoid torch.cholesky_solve's (n, n) L clone
        # and per-call GPU->CPU _linalg_check_errors synchronization.
        tmp = torch.linalg.solve_triangular(L_buf, rhs, upper=False)
        sol = torch.linalg.solve_triangular(
            L_buf.t(), tmp, upper=True, out=tmp)
        if work_device != orig_device:
            return sol.to(orig_device)
        return sol

    def solve_right_batch(K_mat, Ktest, shifts_np, H_out_3d):
        if len(shifts_np) == 0:
            return True
        Kte_src = (
            Ktest.to(work_device)
            if work_device != orig_device else Ktest)
        Tmp_buf = torch.empty_like(Kte_src)
        H_dst = (
            torch.empty(
                (len(shifts_np), Kte_src.shape[0], n),
                dtype=Kte_src.dtype, device=work_device)
            if work_device != orig_device else H_out_3d)
        reset()
        for j, shift in enumerate(shifts_np):
            factor(K_mat, float(shift))
            torch.linalg.solve_triangular(
                L_buf.t(), Kte_src, upper=True, left=False, out=Tmp_buf)
            torch.linalg.solve_triangular(
                L_buf, Tmp_buf, upper=False, left=False, out=H_dst[j])
        if not succeeded():
            return False
        if work_device != orig_device:
            H_out_3d[:len(shifts_np)].copy_(H_dst.to(orig_device))
        return True

    def succeeded():
        if state["failed"]:
            return False
        if int(bad_info.item()) != 0:
            state["failed"] = True
            return False
        return True

    def sync():
        if orig_device.type == "cuda":
            torch.cuda.synchronize(orig_device)
        elif (orig_device.type == "mps"
              and hasattr(torch, "mps")
              and hasattr(torch.mps, "synchronize")):
            torch.mps.synchronize()

    return {
        "reset": reset,
        "check_psd": check_psd,
        "factor": factor,
        "solve": solve,
        "solve_right_batch": solve_right_batch,
        "succeeded": succeeded,
        "sync": sync,
    }


def _make_numpy_cholesky_workspace(K_ref):
    """Allocate reusable single-(n, n) NumPy/SciPy Cholesky workspace."""
    import scipy.linalg as scipy_linalg

    n = K_ref.shape[0]
    dtype = K_ref.dtype
    state = {"failed": False, "c_and_lower": None}
    L_buf = np.empty((n, n), dtype=dtype, order="F")

    def reset():
        state["failed"] = False

    def _run_cholesky(K_mat, shift, store_factor):
        np.copyto(L_buf, K_mat)
        if shift != 0.0:
            diag = np.einsum("ii->i", L_buf)
            diag += dtype.type(shift)
        try:
            c_and_lower = scipy_linalg.cho_factor(
                L_buf, lower=True, overwrite_a=True, check_finite=False)
        except scipy_linalg.LinAlgError:
            if store_factor:
                state["c_and_lower"] = None
            return False
        if store_factor:
            state["c_and_lower"] = c_and_lower
        return True

    def check_psd(K_mat, shift=0.0):
        return _run_cholesky(K_mat, shift, store_factor=False)

    def factor(K_mat, shift=0.0):
        if state["failed"]:
            return
        if not _run_cholesky(K_mat, shift, store_factor=True):
            state["failed"] = True

    def solve(Y_rhs):
        if state["failed"]:
            return Y_rhs
        return scipy_linalg.cho_solve(
            state["c_and_lower"], Y_rhs, check_finite=False)

    def solve_right_batch(K_mat, Ktest, shifts_np, H_out_3d):
        if len(shifts_np) == 0:
            return True
        Kte_T = np.ascontiguousarray(Ktest.T)
        for j, shift in enumerate(shifts_np):
            if not _run_cholesky(K_mat, float(shift), store_factor=True):
                return False
            H_out_3d[j] = scipy_linalg.cho_solve(
                state["c_and_lower"], Kte_T, check_finite=False).T
        return True

    def succeeded():
        return not state["failed"]

    def sync():
        pass

    return {
        "reset": reset,
        "check_psd": check_psd,
        "factor": factor,
        "solve": solve,
        "solve_right_batch": solve_right_batch,
        "succeeded": succeeded,
        "sync": sync,
    }


def _make_cupy_cholesky_workspace(K_ref):  # pragma: no cover
    """Allocate reusable single-(n, n) CuPy Cholesky workspace."""
    import cupy
    import cupyx
    import cupyx.scipy.linalg as cupy_scipy_linalg

    n = K_ref.shape[0]
    dtype = K_ref.dtype
    state = {"failed": False, "L": None}
    K_work = cupy.empty((n, n), dtype=dtype)

    def reset():
        state["failed"] = False

    def _run_cholesky(K_mat, shift, store_factor):
        if store_factor:
            state["L"] = None
        cupy.copyto(K_work, K_mat)
        if shift != 0.0:
            K_work.ravel()[::n + 1] += dtype.type(shift)
        try:
            with cupyx.errstate(linalg="raise"):
                L = cupy.linalg.cholesky(K_work)
        except cupy.linalg.LinAlgError:
            return False
        if not bool(cupy.all(cupy.isfinite(L))):
            return False
        if store_factor:
            state["L"] = cupy.asfortranarray(L)
        else:
            del L
        return True

    def check_psd(K_mat, shift=0.0):
        return _run_cholesky(K_mat, shift, store_factor=False)

    def factor(K_mat, shift=0.0):
        if state["failed"]:
            return
        if not _run_cholesky(K_mat, shift, store_factor=True):
            state["failed"] = True

    def solve(Y_rhs):
        if state["failed"]:
            return Y_rhs
        tmp = cupy_scipy_linalg.solve_triangular(
            state["L"], Y_rhs, lower=True, check_finite=False)
        return cupy_scipy_linalg.solve_triangular(
            state["L"], tmp, lower=True, trans="T", check_finite=False)

    def solve_right_batch(K_mat, Ktest, shifts_np, H_out_3d):
        if len(shifts_np) == 0:
            return True
        Kte_T = cupy.ascontiguousarray(Ktest.T)
        for j, shift in enumerate(shifts_np):
            if not _run_cholesky(K_mat, float(shift), store_factor=True):
                return False
            Z = cupy_scipy_linalg.solve_triangular(
                state["L"], Kte_T, lower=True, check_finite=False)
            H_out_3d[j] = cupy_scipy_linalg.solve_triangular(
                state["L"], Z, trans="T", lower=True,
                check_finite=False).T
        return True

    def succeeded():
        return not state["failed"]

    def sync():
        cupy.cuda.get_current_stream().synchronize()

    return {
        "reset": reset,
        "check_psd": check_psd,
        "factor": factor,
        "solve": solve,
        "solve_right_batch": solve_right_batch,
        "succeeded": succeeded,
        "sync": sync,
    }


def _make_cholesky_workspace(K_ref, backend):
    """Allocate reusable single-(n, n) Cholesky factorization workspace."""
    if backend.name in ("torch", "torch_cuda", "torch_mps"):
        return _make_torch_cholesky_workspace(K_ref)
    if backend.name == "numpy":
        return _make_numpy_cholesky_workspace(K_ref)
    if backend.name == "cupy":  # pragma: no cover
        return _make_cupy_cholesky_workspace(K_ref)
    return None  # pragma: no cover


def _mps_supports_cholesky(K_ref):
    """Probe whether PyTorch MPS supports cholesky_ex and triangular solves."""
    import torch

    dtype_key = str(K_ref.dtype)
    if dtype_key in _MPS_CHOLESKY_CACHE:
        return _MPS_CHOLESKY_CACHE[dtype_key]

    try:
        probe_A = torch.full(
            (2, 2), 0.5, dtype=K_ref.dtype, device=K_ref.device)
        probe_A.diagonal().add_(2.0)
        probe_b = torch.ones((2, 3), dtype=K_ref.dtype, device=K_ref.device)
        probe_c = torch.ones((3, 2), dtype=K_ref.dtype, device=K_ref.device)
        info = torch.zeros((), dtype=torch.int32, device=K_ref.device)
        bad = torch.zeros((), dtype=torch.int32, device=K_ref.device)
        torch.linalg.cholesky_ex(probe_A, check_errors=False,
                                 out=(probe_A, info))
        bad.bitwise_or_(info)
        tmp = torch.linalg.solve_triangular(
            probe_A, probe_b[:, 1:], upper=False)
        torch.linalg.solve_triangular(
            probe_A.t(), tmp, upper=True, out=tmp)
        tmp_r = torch.empty_like(probe_c)
        out_r = torch.empty_like(probe_c)
        torch.linalg.solve_triangular(
            probe_A.t(), probe_c, upper=True, left=False, out=tmp_r)
        torch.linalg.solve_triangular(
            probe_A, tmp_r, upper=False, left=False, out=out_r)
        supported = int(bad.item()) == 0
    except (NotImplementedError, RuntimeError):
        supported = False

    _MPS_CHOLESKY_CACHE[dtype_key] = supported
    return supported


def _diagonalize_symmetric_kernel(K, method="eigh",
                                  negative_eigenvalues="zeros",
                                  has_positive_scale=True, K_rows=None):
    """Diagonalize symmetric kernel and handle negative eigenvalues."""
    backend = get_backend()
    if negative_eigenvalues not in ("zeros", "error", "nan", "ignore"):
        raise ValueError(
            "Unknown negative_eigenvalues=%r." % (negative_eigenvalues, ))

    if method == "eigh":
        eigenvalues, V = backend.eigh(K)
        s_max, eps = 0.0, 0.0
    elif method == "svd":
        eigenvalues, V, s_max, eps = _eigh_from_svd(K, return_s_max=True)
    else:
        raise ValueError("Unknown method=%r." % (method, ))

    min_ev = backend.min(eigenvalues)
    check_nan = False
    if min_ev < 0:
        is_neg = True
        if (method == "svd"
                and negative_eigenvalues in ("error", "nan")
                and np.isfinite(s_max) and s_max > 0.0):
            row_norm = (
                _safe_frobenius_norm(K_rows) if K_rows is not None else 0.0)
            neg_tol = float(eps * (3.0 * s_max + 32.0 * row_norm))
            min_ev_f = float(backend.to_numpy(min_ev))
            tiny = float(np.finfo(_dtype_to_str(K.dtype)).tiny)
            if min_ev_f >= -neg_tol:
                is_neg = False
            elif tiny <= s_max <= 0.1 / tiny:
                idx_min = int(backend.to_numpy(
                    backend.argmax(-eigenvalues, 0)))
                u_min = V[:, idx_min]
                scale_inv = float(1.0 / s_max)
                Ku_scaled = backend.matmul(K, u_min * scale_inv)
                rq_scaled = float(backend.to_numpy(
                    backend.sum(u_min * Ku_scaled)))
                is_neg = rq_scaled < -float(neg_tol * scale_inv)

        if not is_neg:
            eigenvalues = backend.clip(eigenvalues, 0, None)
            min_ev = backend.min(eigenvalues)
        elif negative_eigenvalues == "zeros":
            eigenvalues = backend.clip(eigenvalues, 0, None)
        elif negative_eigenvalues == "ignore":
            pass
        elif negative_eigenvalues == "error":
            if has_positive_scale:
                raise RuntimeError(
                    "Negative eigenvalues. Make sure the kernel is "
                    "positive semi-definite, increase the regularization "
                    "alpha, or use another solver.")
        elif negative_eigenvalues == "nan":
            check_nan = True

    return eigenvalues, V, min_ev, check_nan


def _eigh_from_svd(K_group, return_s_max=False):
    """Compute eigendecomposition (eigenvalues, V) of symmetric K via SVD."""
    backend = get_backend()
    U, S, Vt = backend.svd(K_group)
    V_svd = backend.transpose(Vt)

    S_np = backend.to_numpy(S)
    n_samples = K_group.shape[0]
    eps = float(np.finfo(S_np.dtype).eps)
    s_max = float(S_np[0]) if S_np.size else 0.0

    dots = backend.sum(U * V_svd, axis=0)
    signs = backend.ones_like(S)
    signs[dots < 0] = -1

    # Check eigenpair consistency to detect tied +sigma / -sigma SVD mixing.
    vec_diff = backend.sqrt(
        backend.sum((U - signs[None, :] * V_svd) ** 2, axis=0))
    res_tol = float(4.0 * np.sqrt(max(n_samples, 1)) * eps * s_max)
    mixed = (S * vec_diff) > res_tol

    # Keep exact magnitudes where singular vectors align, and use S * dots
    # (Rayleigh quotient) on unaligned near-null noise modes.
    aligned = vec_diff <= 0.5
    eigenvalues = backend.copy(S * dots)
    eigenvalues[aligned] = (signs * S)[aligned]

    if backend.any(mixed):
        U, eigenvalues = _resolve_tied_svd_subspaces(
            K_group, U, eigenvalues, S_np, mixed, s_max=s_max, eps=eps)

    if return_s_max:
        return eigenvalues, U, s_max, eps
    return eigenvalues, U


def _resolve_tied_svd_subspaces(K_group, U, eigenvalues, S_np, mixed,
                                s_max, eps):
    """Diagonalize K_group within mixed +/-sigma singular subspaces."""
    backend = get_backend()
    U = backend.copy(U)
    eigenvalues = backend.copy(eigenvalues)

    pos_tol = float(K_group.shape[0] * eps * s_max)
    gaps = (S_np[:-1] - S_np[1:]) <= (1e-2 * S_np[:-1] + pos_tol)
    visited = np.zeros(len(S_np), dtype=bool)

    for ii in np.flatnonzero(backend.to_numpy(mixed)):
        if visited[ii]:
            continue
        start = int(ii)
        while start > 0 and gaps[start - 1]:
            start -= 1
        end = int(ii) + 1
        while end < len(S_np) and gaps[end - 1]:
            end += 1
        visited[start:end] = True

        sub = slice(start, end)
        U_sub = U[:, sub]
        K_sub = backend.matmul(
            backend.transpose(U_sub), backend.matmul(K_group, U_sub))
        K_sub = 0.5 * (K_sub + backend.transpose(K_sub))
        ev_sub, W = backend.eigh(K_sub)
        U[:, sub] = backend.matmul(U_sub, W)
        eigenvalues[sub] = ev_sub

    return U, eigenvalues


def _solve_group_with_eigendecomp(eig_decomp, K_group_rows, group_targets,
                                  scales_g, alphas_g, Y, Y_offset_cpu,
                                  n_targets, device, tiny, max_float,
                                  n_targets_batch, dual_weights, intercept,
                                  backend):
    """Solve one group's target batches using a precomputed eigendecomp."""
    eigenvalues, V, min_ev, check_nan = eig_decomp
    min_ev_f = float(backend.to_numpy(min_ev))

    n_group = n_targets if group_targets is None else len(group_targets)
    step = n_group if n_targets_batch is None else n_targets_batch

    for start in range(0, n_group, step):
        end = min(start + step, n_group)
        if group_targets is None:
            batch_dev = batch_cpu = slice(start, end)
        else:
            batch_dev, batch_cpu = _to_index_pair(
                group_targets[start:end], device)

        weights_b, intercept_shift_b = _solve_eigen_ridge_batch(
            eigenvalues=eigenvalues,
            V=V,
            Y_batch=Y[:, batch_dev],
            scale_b_64=scales_g[start:end],
            alpha_b_64=alphas_g[start:end],
            min_ev_f=min_ev_f,
            check_nan_targets=check_nan,
            device=device,
            tiny=tiny,
            max_float=max_float,
            backend=backend,
            K_group_rows=K_group_rows,
        )
        dual_weights[:, batch_cpu] = backend.to_cpu(weights_b)
        if intercept is not None:
            intercept[batch_cpu] = (
                Y_offset_cpu[batch_cpu] - backend.to_cpu(intercept_shift_b))
        del weights_b, intercept_shift_b


def _solve_eigen_ridge_batch(eigenvalues, V, Y_batch, scale_b_64, alpha_b_64,
                             min_ev_f, check_nan_targets, device, tiny,
                             max_float, backend, K_group_rows=None):
    """Solve (scale * V diag(eigenvalues) V^T + alpha I) W = Y for a batch."""
    nan_cols = (
        np.isnan(scale_b_64)
        | np.isnan(alpha_b_64)
        | (np.isinf(scale_b_64) & np.isinf(alpha_b_64))
    )
    if check_nan_targets:
        with np.errstate(invalid="ignore", over="ignore"):
            under_reg = (alpha_b_64 + scale_b_64 * (2.0 * min_ev_f)) < 0.0
        nan_cols = nan_cols | (~nan_cols & under_reg)

    std_ok = (
        ~nan_cols
        & np.isfinite(scale_b_64)
        & np.isfinite(alpha_b_64)
        & (scale_b_64 >= tiny)
        & (scale_b_64 <= 0.1 * max_float)
        & (alpha_b_64 > 0.0)
    )
    if np.all(std_ok):
        shifts_64 = alpha_b_64 / scale_b_64
        if np.all(shifts_64 <= 0.1 * max_float):
            shifts_dev = backend.asarray_like(shifts_64, eigenvalues)
            scales_dev = backend.asarray_like(scale_b_64, eigenvalues)
            VT_Y = backend.matmul(backend.transpose(V), Y_batch)
            VT_Y = VT_Y / (eigenvalues[:, None] + shifts_dev[None, :])
            W_tilde = backend.matmul(V, VT_Y)
            if K_group_rows is not None:
                W_tilde = _demean_finite_columns(W_tilde, backend)
                intercept_shift = backend.matmul(
                    K_group_rows[None, :], W_tilde)[0]
            else:
                intercept_shift = None
            weights_batch = W_tilde / scales_dev[None, :]
            return weights_batch, intercept_shift

    inv_denom, scaled_inv_denom = _build_extreme_spectral_filters(
        backend, eigenvalues, scale_b_64, alpha_b_64, nan_cols,
        need_scaled=(K_group_rows is not None))

    VT_Y = backend.matmul(backend.transpose(V), Y_batch)
    weights_batch = backend.matmul(V, inv_denom * VT_Y)
    if K_group_rows is not None:
        weights_batch = _demean_finite_columns(weights_batch, backend)
        W_scaled = _demean_finite_columns(
            backend.matmul(V, scaled_inv_denom * VT_Y), backend)
        intercept_shift = backend.matmul(K_group_rows[None, :], W_scaled)[0]
    else:
        intercept_shift = None

    if np.any(nan_cols):
        nan_mask_dev = backend.asarray(nan_cols, device=device)
        weights_batch[:, nan_mask_dev] = float("nan")
        if intercept_shift is not None:
            intercept_shift[nan_mask_dev] = float("nan")

    return weights_batch, intercept_shift


def _build_extreme_spectral_filters(backend, eigenvalues, scale_b_64,
                                    alpha_b_64, nan_cols, need_scaled):
    """Compute float64 spectral filters for extreme, zero, or infinite scales."""
    ev_np = backend.to_numpy(eigenvalues)
    ev_64 = ev_np.astype(np.float64, copy=False)
    n_samples = len(ev_64)
    n_batch = len(scale_b_64)

    inv_64 = np.zeros((n_samples, n_batch), dtype=np.float64)
    scaled_64 = (
        np.zeros((n_samples, n_batch), dtype=np.float64)
        if need_scaled else None)

    finfo_ev = np.finfo(ev_np.dtype)
    eps = float(finfo_ev.eps)
    max_ev_float = float(finfo_ev.max)
    max_abs_ev = float(np.max(np.abs(ev_64))) if n_samples else 0.0
    tol_ev = n_samples * eps * max_abs_ev

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ovf_ridgeless = (
            (scale_b_64 > max_ev_float)
            & (alpha_b_64 > 0.0)
            & ((alpha_b_64 / scale_b_64) <= tol_ev)
        )
    inf_cols = (~nan_cols) & ((scale_b_64 == np.inf) | ovf_ridgeless)
    fin_cols = (~nan_cols) & (~inf_cols) & (~np.isinf(alpha_b_64))

    if np.any(fin_cols):
        s_f = scale_b_64[fin_cols]
        a_f = alpha_b_64[fin_cols]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            prod = ev_64[:, None] * s_f[None, :]
            denom = prod + a_f[None, :]
            ovf = np.isinf(prod) & (s_f[None, :] > 0.0)
            if np.any(ovf):
                shift_f = np.broadcast_to(
                    a_f[None, :]
                    / np.where(s_f[None, :] > 0.0, s_f[None, :], 1.0),
                    denom.shape)
                ev_b = np.broadcast_to(ev_64[:, None], denom.shape)
                s_b = np.broadcast_to(s_f[None, :], denom.shape)
                inv_f = np.where(
                    ovf, (1.0 / (ev_b + shift_f)) / s_b, 1.0 / denom)
            else:
                inv_f = 1.0 / denom
            inv_64[:, fin_cols] = inv_f
            if need_scaled:
                if np.any(ovf):
                    scaled_f = np.where(
                        ovf, 1.0 / (ev_b + shift_f),
                        np.where(
                            s_f[None, :] == 0.0, 0.0, s_f[None, :] / denom))
                else:
                    scaled_f = np.where(
                        s_f[None, :] == 0.0, 0.0, s_f[None, :] / denom)
                scaled_64[:, fin_cols] = scaled_f

    if np.any(inf_cols):
        zero_ev = np.abs(ev_64) <= tol_ev
        if np.any(zero_ev):
            with np.errstate(divide="ignore", invalid="ignore"):
                inv_64[np.ix_(zero_ev, inf_cols)] = (
                    1.0 / alpha_b_64[inf_cols][None, :])
        if need_scaled and np.any(~zero_ev):
            inv_ev = 1.0 / ev_64[~zero_ev]
            scaled_64[np.ix_(~zero_ev, inf_cols)] = inv_ev[:, None]

    with np.errstate(over="ignore"):
        inv_dev = backend.asarray_like(inv_64, eigenvalues)
        scaled_dev = (
            backend.asarray_like(scaled_64, eigenvalues)
            if need_scaled else None)
    return inv_dev, scaled_dev


def _helper_intercept(Ks, Y):
    """Transform Ks and Y if we fit an intercept."""
    backend = get_backend()

    # unfortunate, but we need to preserve the input. XXX add a copy parameter
    Ks = backend.copy(Ks)
    centerer = KernelCenterer()
    Ks_rows = backend.zeros_like(Ks, shape=(Ks.shape[0], Ks.shape[1]))
    for ii in range(Ks.shape[0]):
        Ks[ii] = centerer.fit_transform(Ks[ii])
        Ks_rows[ii] = centerer.K_fit_rows_

    Y = backend.copy(Y)
    Y_offset = Y.mean(0)
    Y -= Y_offset
    return Ks, Y, Ks_rows, Y_offset


#: Dictionary with all weighted kernel ridge solvers.
WEIGHTED_KERNEL_RIDGE_SOLVERS = {
    "eigenvalues": solve_weighted_kernel_ridge_eigenvalues,
    "neumann_series": solve_weighted_kernel_ridge_neumann_series,
    "conjugate_gradient": solve_weighted_kernel_ridge_conjugate_gradient,
    "gradient_descent": solve_weighted_kernel_ridge_gradient_descent,
}
###############################################################################


def solve_kernel_ridge_conjugate_gradient(K, Y, alpha=1., fit_intercept=False,
                                          initial_dual_weights=None,
                                          max_iter=100, tol=1e-3,
                                          random_state=None,
                                          n_targets_batch=None):
    """Solve kernel ridge regression using conjugate gradient.

    Solve the kernel ridge regression::

        w* = argmin_w ||K @ w - Y||^2 + alpha (w.T @ K @ w)

    Parameters
    ----------
    K : array of shape (n_samples, n_samples)
        Input kernel.
    Y : array of shape (n_samples, n_targets)
        Target data.
    alpha : float, or array of shape (n_targets, )
        Regularization parameter.
    fit_intercept : boolean
        Whether to fit an intercept. If False, K should be centered
        (see KernelCenterer), and Y must be zero-mean over samples.
    initial_dual_weights : array of shape (n_samples, n_targets)
        Initial kernel ridge coefficients.
    max_iter : int
        Maximum number of conjugate gradient step.
    tol : float > 0 or None
        Tolerance for the stopping criterion.
    random_state : int, or None
        Random generator seed. Not used.
    n_targets_batch : int or None
        Size of the batch for over targets during cross-validation.
        Used for memory reasons. If None, uses all n_targets at once.

    Returns
    -------
    dual_weights : array of shape (n_samples, n_targets)
        Kernel ridge coefficients.
    intercept : array of shape (n_targets,)
        Intercept. Only returned when fit_intercept is True.
    """
    backend = get_backend()
    deltas = backend.zeros_like(K, shape=(1, ))
    return solve_weighted_kernel_ridge_conjugate_gradient(
        K[None], Y=Y, deltas=deltas, alpha=alpha, fit_intercept=fit_intercept,
        initial_dual_weights=initial_dual_weights, max_iter=max_iter, tol=tol,
        n_targets_batch=n_targets_batch)


def solve_kernel_ridge_gradient_descent(K, Y, alpha=1., fit_intercept=False,
                                        step_sizes=None, lipschitz_Ks=None,
                                        initial_dual_weights=None,
                                        max_iter=100, tol=1e-3, double_K=False,
                                        random_state=None, debug=False,
                                        n_targets_batch=None):
    """Solve kernel ridge regression using conjugate gradient.

    Solve the kernel ridge regression

        w* = argmin_w ||K @ w - Y||^2 + alpha (w.T @ K @ w)

    Parameters
    ----------
    K : array of shape (n_samples, n_samples)
        Input kernel.
    Y : array of shape (n_samples, n_targets)
        Target data.
    alpha : float, or array of shape (n_targets, )
        Regularization parameter.
    fit_intercept : boolean
        Whether to fit an intercept. If False, K should be centered
        (see KernelCenterer), and Y must be zero-mean over samples.
    step_sizes : float, or array of shape (n_targets), or None
        Step sizes.
        If None, computes a step size based on the Lipschitz constants.
    lipschitz_Ks : float, or array of shape (n_kernels), or None:
        Lipschitz constant.
        Used only if `step_sizes` is None.
        If None, Lipschitz constants are estimated with power iteration on Ks.
    initial_dual_weights : array of shape (n_samples, n_targets)
        Initial kernel ridge coefficients.
    max_iter : int
        Maximum number of gradient step.
    tol : float > 0 or None
        Tolerance for the stopping criterion.
    double_K : bool
        If True, multiply the gradient by the kernel to obtain the true
        gradients, which are less well conditioned.
    random_state : int, or None
        Random generator seed. Use an int for deterministic search.
    debug : bool
        If True, check some intermediate computations.
    n_targets_batch : int or None
        Size of the batch for over targets during cross-validation.
        Used for memory reasons. If None, uses all n_targets at once.

    Returns
    -------
    dual_weights : array of shape (n_samples, n_targets)
        Kernel ridge coefficients.
    intercept : array of shape (n_targets,)
        Intercept. Only returned when fit_intercept is True.
    """
    backend = get_backend()
    deltas = backend.zeros_like(K, shape=(1, ))
    return solve_weighted_kernel_ridge_gradient_descent(
        K[None], Y=Y, deltas=deltas, alpha=alpha, step_sizes=step_sizes,
        lipschitz_Ks=lipschitz_Ks, initial_dual_weights=initial_dual_weights,
        max_iter=max_iter, tol=tol, double_K=double_K,
        random_state=random_state, debug=debug, fit_intercept=fit_intercept,
        n_targets_batch=n_targets_batch)


def solve_kernel_ridge_eigenvalues(K, Y, alpha=1., method="eigh",
                                   fit_intercept=False,
                                   negative_eigenvalues="zeros",
                                   n_targets_batch=None, random_state=None):
    """Solve kernel ridge regression using eigenvalues decomposition.

    Solve the kernel ridge regression::

        w* = argmin_w ||K @ w - Y||^2 + alpha (w.T @ K @ w)

    Parameters
    ----------
    K : array of shape (n_samples, n_samples)
        Input kernel.
    Y : array of shape (n_samples, n_targets)
        Target data.
    alpha : float, or array of shape (n_targets, )
        Regularization parameter.
    method : str in {"eigh", "svd"}
        Method used to diagonalize the kernel.
    fit_intercept : boolean
        Whether to fit an intercept. If False, K should be centered
        (see KernelCenterer), and Y must be zero-mean over samples.
    negative_eigenvalues : str in {"nan", "error", "zeros", "ignore"}
        If the decomposition leads to negative eigenvalues (wrongly emerging
        from float32 errors, or from an indefinite kernel such as sigmoid):
        - "error" raises an error.
        - "zeros" replaces them with zeros.
        - "nan" returns nans if the regularization does not compensate
        twice the smallest negative value, else it ignores the problem.
        - "ignore" keeps them as they are, which gives the direct solution
        (K + alpha * I)^-1 @ Y.
    n_targets_batch : int or None
        Size of the batch for over targets during cross-validation.
        Used for memory reasons. If None, uses all n_targets at once.
    random_state : int, or None
        Random generator seed. Not used.

    Returns
    -------
    dual_weights : array of shape (n_samples, n_targets)
        Kernel ridge coefficients.
    intercept : array of shape (n_targets,)
        Intercept. Only returned when fit_intercept is True.
    """
    backend = get_backend()
    if isinstance(alpha, numbers.Number) or alpha.ndim == 0:
        alpha = backend.ones_like(Y, shape=(1, )) * alpha

    K, Y, alpha = backend.check_arrays(K, Y, alpha)

    if K.shape[0] != Y.shape[0]:
        raise ValueError("K and Y must have the same number of samples.")
    if K.shape[0] != K.shape[1]:
        raise ValueError("Kernels must be square.")

    centerer, Y_offset = None, None
    if fit_intercept:
        centerer = KernelCenterer()
        K = centerer.fit_transform(K)
        Y_offset = Y.mean(0)
        Y = Y - Y_offset

    K_rows = centerer.K_fit_rows_ if centerer is not None else None
    eigenvalues, V, min_ev, check_nan = _diagonalize_symmetric_kernel(
        K, method=method, negative_eigenvalues=negative_eigenvalues,
        K_rows=K_rows)
    too_small_alpha = alpha < -min_ev * 2 if check_nan else None

    inverse = 1 / (alpha[None] + eigenvalues[:, None])
    if too_small_alpha is not None and backend.any(too_small_alpha):
        inverse[:, too_small_alpha] = backend.asarray_like(
            backend.nan, inverse)

    n_samples, n_targets = Y.shape
    dual_weights = backend.zeros_like(K, shape=(n_samples, n_targets),
                                      device="cpu")
    if n_targets_batch is None:
        if backend.is_in_gpu(K):
            n_targets_batch = _default_gpu_refit_batch(
                n_targets, n_samples, _array_itemsize(K))
        else:
            n_targets_batch = n_targets

    if inverse.shape[1] == 1 and n_samples < n_targets:
        resolution = backend.matmul(V, inverse * V.T)
    else:
        resolution = None

    for start in range(0, n_targets, n_targets_batch):
        batch = slice(start, start + n_targets_batch)
        if resolution is not None:
            weights_batch = backend.matmul(resolution, Y[:, batch])
        else:
            Vt_Y = backend.matmul(V.T, Y[:, batch])
            Vt_Y *= _batch_or_skip(inverse, batch, 1)
            weights_batch = backend.matmul(V, Vt_Y)
        if fit_intercept:
            weights_batch = _demean_finite_columns(weights_batch, backend)
        dual_weights[:, batch] = backend.to_cpu(weights_batch)

    if fit_intercept:
        intercept = backend.to_cpu(Y_offset) - backend.to_cpu(
            centerer.K_fit_rows_) @ dual_weights
        return dual_weights, intercept
    else:
        return dual_weights


#: Dictionary with all kernel ridge solvers
KERNEL_RIDGE_SOLVERS = {
    "eigenvalues": solve_kernel_ridge_eigenvalues,
    "conjugate_gradient": solve_kernel_ridge_conjugate_gradient,
    "gradient_descent": solve_kernel_ridge_gradient_descent,
}
