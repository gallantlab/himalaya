import numbers
import time

import numpy as np

from ..backend import get_backend
from ..utils import compute_lipschitz_constants
from ..utils import _batch_or_skip
from ._kernels import KernelCenterer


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
    negative_eigenvalues : str in {"nan", "error", "zeros"}
        If the decomposition leads to negative eigenvalues (wrongly emerging
        from float32 errors):
        - "error" raises an error.
        - "zeros" replaces them with zeros.
        - "nan" returns nans if the regularization does not compensate
          twice the smallest negative value, else it ignores the problem.
    n_targets_batch : int or None
        Size of the batch over targets when computing dual weights from the
        decomposition. Used for memory reasons. If None, uses all targets in
        each group at once.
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

    ctx = _GroupedSolveContext(
        backend=backend,
        Ks=Ks,
        Ks_rows=Ks_rows,
        Y=Y,
        Y_offset=Y_offset,
        alpha=alpha,
        alpha_np=alpha_np,
        group_gammas_np=group_gammas_np,
        scales_np=scales_np,
        kernel_norms_np=kernel_norms_np,
        method=method,
        fit_intercept=fit_intercept,
        negative_eigenvalues=negative_eigenvalues,
        n_targets_batch=n_targets_batch,
        deltas_tol=deltas_tol,
    )

    ###########################################################################
    # Partition targets by group and solve one grouped kernel at a time.
    group_splits = _build_group_splits(
        inverse_np, group_gammas_np.shape[1], ctx.n_targets)
    if method == "auto":
        ctx.remaining_multi_shifts = _count_multi_shift_work(
            group_splits, ctx.n_targets, scales_np, alpha_np,
            ctx.min_chol_shifts)

    for g, group_targets in group_splits:
        _solve_single_group(ctx, g, group_targets)

    if fit_intercept:
        return ctx.dual_weights, ctx.intercept
    else:
        return ctx.dual_weights


class _GroupedSolveContext:
    """Shared state and precision constants for grouped weighted kernel solves."""

    def __init__(self, backend, Ks, Ks_rows, Y, Y_offset, alpha, alpha_np,
                 group_gammas_np, scales_np, kernel_norms_np, method,
                 fit_intercept, negative_eigenvalues, n_targets_batch,
                 deltas_tol):
        self.backend = backend
        self.Ks = Ks
        self.Ks_rows = Ks_rows
        self.Y = Y
        self.alpha = alpha
        self.alpha_np = alpha_np
        self.group_gammas_np = group_gammas_np
        self.scales_np = scales_np
        self.kernel_norms_np = kernel_norms_np
        self.method = method
        self.negative_eigenvalues = negative_eigenvalues
        self.n_targets_batch = n_targets_batch

        self.n_kernels, self.n_samples, _ = Ks.shape
        _, self.n_targets = Y.shape
        self.n_groups = group_gammas_np.shape[1]
        self.device = getattr(Ks, "device", None)

        Ks_dtype_np = np.dtype(backend.to_numpy(Ks[0, :1, :1]).dtype)
        finfo = np.finfo(Ks_dtype_np)
        self.dtype_str = str(Ks_dtype_np)
        self.eps = float(finfo.eps)
        self.tiny = float(getattr(finfo, "smallest_normal", finfo.tiny))
        self.max_float = float(finfo.max)
        self.shift_rtol = 0.0 if deltas_tol == 0 else 16.0 * self.eps
        self.min_chol_shifts = (
            6 if backend.name in ("torch_cuda", "cupy") else 4)
        self.remaining_multi_shifts = 0

        self.group_gammas = backend.asarray_like(group_gammas_np, Ks)
        self.Ks_flat = Ks.reshape(
            self.n_kernels, self.n_samples * self.n_samples)

        self.dual_weights = backend.zeros_like(
            Ks, shape=(self.n_samples, self.n_targets), device="cpu")
        self.Y_offset_cpu = (
            backend.to_cpu(Y_offset) if fit_intercept else None)
        self.intercept = (
            backend.to_cpu(backend.copy(Y_offset)) if fit_intercept else None)

        self.workspace = None
        self.base_psd = None
        if method in ("auto", "cholesky"):
            self.workspace = _CholeskyWorkspace(Ks[0], backend)
            if self.n_groups > self.n_kernels:
                used_kernels = np.any(group_gammas_np > 0, axis=1)
                self.base_psd = _certify_base_kernels_psd(
                    Ks=Ks,
                    kernel_norms_np=kernel_norms_np,
                    used_kernels=used_kernels,
                    negative_eigenvalues=negative_eigenvalues,
                    workspace=self.workspace,
                    eps=self.eps,
                    tiny=self.tiny,
                )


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
    if negative_eigenvalues not in ("zeros", "error", "nan"):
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
        deltas_tol = 16.0 * float(np.finfo(in_dtype).eps)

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


def _solve_single_group(ctx, g, group_targets):
    """Solve one grouped kernel via trivial shortcut, Cholesky, or eigendecomp."""
    scales_g, alphas_g = _extract_group_scales_and_alphas(
        group_targets, ctx.n_targets, ctx.scales_np, ctx.alpha_np)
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
            ctx=ctx,
            nan_targets=_global_indices(group_targets, nan_mask),
            zero_targets=_global_indices(group_targets, valid),
        )
        return

    K_group = ctx.backend.matmul(
        ctx.group_gammas[:, g], ctx.Ks_flat).reshape(
            ctx.n_samples, ctx.n_samples)
    K_group_rows = (
        ctx.backend.matmul(ctx.group_gammas[:, g], ctx.Ks_rows)
        if ctx.Ks_rows is not None else None)

    eig_decomp = None
    if ctx.method in ("auto", "cholesky"):
        n_group = (ctx.n_targets
                   if group_targets is None else len(group_targets))
        k_est = (
            _estimate_group_unique_shifts(
                group_targets, ctx.n_targets, ctx.scales_np, ctx.alpha_np)
            if ctx.method == "auto" and n_group > ctx.min_chol_shifts else 0)

        weights_g_64 = ctx.group_gammas_np[:, g].astype(np.float64, copy=False)
        psd_ok, strict_spd, kernel_norm_g, jitter_g = _check_group_psd(
            ctx, K_group, K_group_rows, weights_g_64)

        plan = None
        if psd_ok:
            plan = _classify_group_shifts(
                ctx=ctx,
                group_targets=group_targets,
                scales_g=scales_g,
                alphas_g=alphas_g,
                nan_mask=nan_mask,
                valid=valid,
                strict_spd=strict_spd,
                kernel_norm_g=kernel_norm_g,
                jitter_g=jitter_g,
            )

        solver_choice = "eigh"
        if plan is not None:
            solver_choice, eig_decomp = _choose_group_solver(
                ctx=ctx,
                K_group=K_group,
                k_g=len(plan["unique_shifts"]),
                strict_spd=strict_spd,
                kernel_norm_g=kernel_norm_g,
                jitter_g=jitter_g,
                has_pos_scale=has_pos_scale,
            )

        if k_est > ctx.min_chol_shifts:
            ctx.remaining_multi_shifts -= k_est

        if solver_choice == "cholesky":
            if _try_solve_group_cholesky(ctx, K_group, K_group_rows, plan):
                del K_group
                return

    diag_method = "svd" if ctx.method == "svd" else "eigh"
    if eig_decomp is None:
        eig_decomp = _diagonalize_group_kernel(
            K_group, method=diag_method,
            negative_eigenvalues=ctx.negative_eigenvalues,
            has_positive_scale=has_pos_scale)
    del K_group

    _solve_group_with_eigendecomp(
        ctx, eig_decomp, K_group_rows, group_targets, scales_g, alphas_g)
    del eig_decomp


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
        jitter_k = max(2.0 * eps * norm_k, tiny)
        jitters[k] = jitter_k
        if workspace.check_psd(Ks[k], -2.0 * jitter_k):
            strict_ok[k] = True
            psd_ok[k] = True
        elif (negative_eigenvalues != "error"
              and workspace.check_psd(Ks[k], jitter_k)):
            psd_ok[k] = True

    return {"strict_ok": strict_ok, "psd_ok": psd_ok, "jitters": jitters}


def _check_group_psd(ctx, K_group, K_group_rows, weights_g_64):
    """Check positive semi-definiteness (strict SPD first, then jittered PSD)."""
    if ctx.base_psd is not None:
        active = weights_g_64 > 0.0
        if np.any(active) and np.all(ctx.base_psd["psd_ok"][active]):
            strict_spd = bool(np.all(ctx.base_psd["strict_ok"][active]))
            kernel_norm_g = float(weights_g_64 @ ctx.kernel_norms_np)
            jitter_g = (
                0.0 if strict_spd else max(
                    float(weights_g_64 @ ctx.base_psd["jitters"]) * 1.25,
                    ctx.tiny))
            return True, strict_spd, kernel_norm_g, jitter_g

    kernel_norm_g = _safe_frobenius_norm(K_group)
    if K_group_rows is not None:
        kernel_norm_g += (
            np.sqrt(max(ctx.n_samples, 1))
            * _safe_frobenius_norm(K_group_rows))
    if not np.isfinite(kernel_norm_g):
        return False, False, np.nan, np.nan

    jitter_g = max(2.0 * ctx.eps * kernel_norm_g, ctx.tiny)
    if ctx.workspace.check_psd(K_group, -2.0 * jitter_g):
        return True, True, kernel_norm_g, 0.0
    if ctx.negative_eigenvalues == "error":
        return False, False, kernel_norm_g, jitter_g

    ok = ctx.workspace.check_psd(K_group, jitter_g)
    return ok, False, kernel_norm_g, jitter_g


def _choose_group_solver(ctx, K_group, k_g, strict_spd, kernel_norm_g,
                         jitter_g, has_pos_scale):
    """Choose between Cholesky and eigh, calibrating hardware ratio once."""
    if ctx.method == "cholesky" or k_g <= ctx.min_chol_shifts:
        return "cholesky", None
    if ctx.n_samples < 64:
        return ("cholesky" if k_g <= 8 else "eigh"), None

    half_octave = int(round(2.0 * np.log2(ctx.n_samples)))
    threads = _get_backend_threads(ctx.backend)
    cache_key = (
        ctx.backend.name, str(ctx.device), ctx.dtype_str, threads, half_octave)
    cached_ratio = _EIGH_CHOLESKY_RATIO_CACHE.get(cache_key)
    if cached_ratio is not None:
        return ("cholesky" if k_g <= cached_ratio else "eigh"), None

    if ctx.remaining_multi_shifts <= 2 * ctx.min_chol_shifts:
        return "cholesky", None

    # Do not calibrate global ratio on diagonal matrices where syevd skips QR.
    diag_norm = _safe_frobenius_norm(ctx.backend.diagonal_view(K_group))
    if kernel_norm_g <= 1.0001 * diag_norm:
        return ("cholesky" if k_g <= 12 else "eigh"), None

    calib_shift = (
        max(2.0 * ctx.eps * kernel_norm_g, ctx.tiny)
        if strict_spd else jitter_g)
    n_chol_trials = (
        2 if ctx.n_samples < 1024
        and ctx.backend.name not in ("torch_cuda", "cupy") else 1)
    t_chol = float("inf")
    for _ in range(n_chol_trials):
        ctx.workspace.sync()
        t0 = time.perf_counter()
        ctx.workspace.check_psd(K_group, calib_shift)
        ctx.workspace.sync()
        t_chol = min(t_chol, time.perf_counter() - t0)

    calib_neg_ev = "zeros" if strict_spd else ctx.negative_eigenvalues
    t1 = time.perf_counter()
    eig_decomp = _diagonalize_group_kernel(
        K_group, method="eigh", negative_eigenvalues=calib_neg_ev,
        has_positive_scale=has_pos_scale)
    ctx.workspace.sync()
    t_eigh = time.perf_counter() - t1

    ratio = max(float(ctx.min_chol_shifts), t_eigh / max(t_chol, 1e-9))
    if len(_EIGH_CHOLESKY_RATIO_CACHE) >= _EIGH_CHOLESKY_CACHE_MAX_SIZE:
        _EIGH_CHOLESKY_RATIO_CACHE.pop(next(iter(_EIGH_CHOLESKY_RATIO_CACHE)))
    _EIGH_CHOLESKY_RATIO_CACHE[cache_key] = ratio
    return "eigh", eig_decomp


def _get_backend_threads(backend):
    """Return active CPU thread count for CPU backends, or 0 for GPU backends."""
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
    """Create (device_indices, cpu_indices) without cross-GPU leaks or D2H syncs."""
    backend = get_backend()
    return (
        backend.asarray(idx_np, device=device),
        backend.asarray(idx_np, device="cpu"),
    )


def _classify_group_shifts(ctx, group_targets, scales_g, alphas_g, nan_mask,
                           valid, strict_spd, kernel_norm_g, jitter_g):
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
    asymptotic_cutoff = max(kernel_norm_g, ctx.tiny) / (ctx.eps * ctx.eps)

    if strict_spd or ctx.negative_eigenvalues == "error":
        min_shift_allowed = 0.0
    elif ctx.negative_eigenvalues == "nan":
        min_shift_allowed = 4.0 * jitter_g
    else:
        min_shift_allowed = (50.0 if ctx.eps > 1e-10 else 1e4) * jitter_g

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
            or max_shift > 0.1 * ctx.max_float
            or (kernel_norm_g + max_shift) > 0.5 * ctx.max_float
            or min_scale < ctx.tiny
            or max_scale > 0.1 * ctx.max_float):
        return None

    order = np.argsort(raw_shifts, kind="mergesort")
    sorted_shifts = raw_shifts[order]
    sorted_local = pos_local_idx[order]
    sorted_scales = kept_scales[order]
    unique_shifts, shift_bounds = _merge_shift_clusters(
        sorted_shifts, ctx.shift_rtol)

    is_contiguous = (
        group_targets is None
        and len(nan_targets) == 0
        and len(zero_targets) == 0
        and len(unique_shifts) == 1
        and ctx.scales_np.shape[0] == 1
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


def _try_solve_group_cholesky(ctx, K_group, K_group_rows, plan):
    """Solve one group using Cholesky factorizations; return False on failure."""
    unique_shifts = plan["unique_shifts"]
    bounds = plan["shift_bounds"]

    if plan["is_contiguous"]:
        step = (ctx.n_targets
                if ctx.n_targets_batch is None else ctx.n_targets_batch)
        ctx.workspace.reset()
        ctx.workspace.factor(K_group, float(unique_shifts[0]))
        if not ctx.workspace.succeeded():
            return False
        inv_scale = float(1.0 / plan["pos_scales"][0])
        for start in range(0, ctx.n_targets, step):
            batch = slice(start, min(start + step, ctx.n_targets))
            W_tilde = ctx.workspace.solve(ctx.Y[:, batch])
            if ctx.intercept is not None:
                shift_b = ctx.backend.matmul(K_group_rows[None, :], W_tilde)[0]
                ctx.intercept[batch] = (
                    ctx.Y_offset_cpu[batch] - ctx.backend.to_cpu(shift_b))
            ctx.dual_weights[:, batch] = ctx.backend.to_cpu(
                W_tilde * inv_scale)
            del W_tilde
        return True

    pos_cpu = plan["pos_targets"]
    pos_scales = plan["pos_scales"]
    n_pos = len(pos_cpu)
    if n_pos > 0:
        step = n_pos if ctx.n_targets_batch is None else ctx.n_targets_batch
        if n_pos <= step:
            pos_dev, pos_idx_cpu = _to_index_pair(pos_cpu, ctx.device)
            # Fancy indexing creates a fresh buffer; overwrite slices in-place
            # to avoid allocating a second (n_samples, n_pos) tensor on GPU.
            W_group = ctx.Y[:, pos_dev]
            shift_vec = (
                ctx.backend.zeros_like(W_group, shape=(n_pos, ))
                if ctx.intercept is not None else None)

            ctx.workspace.reset()
            for shift_val, s_lo, s_hi in zip(
                    unique_shifts, bounds[:-1], bounds[1:]):
                lo, hi = int(s_lo), int(s_hi)
                ctx.workspace.factor(K_group, float(shift_val))
                W_tilde = ctx.workspace.solve(W_group[:, lo:hi])
                W_group[:, lo:hi] = W_tilde
                if shift_vec is not None:
                    shift_vec[lo:hi] = ctx.backend.matmul(
                        K_group_rows[None, :], W_tilde)[0]
                del W_tilde

            if not ctx.workspace.succeeded():
                return False

            scale_dev = ctx.backend.asarray_like(pos_scales, W_group)
            W_group /= scale_dev[None, :]
            ctx.dual_weights[:, pos_idx_cpu] = ctx.backend.to_cpu(W_group)
            if ctx.intercept is not None:
                ctx.intercept[pos_idx_cpu] = (
                    ctx.Y_offset_cpu[pos_idx_cpu]
                    - ctx.backend.to_cpu(shift_vec))
            del W_group
        else:
            for shift_val, s_lo, s_hi in zip(
                    unique_shifts, bounds[:-1], bounds[1:]):
                lo, hi = int(s_lo), int(s_hi)
                ctx.workspace.reset()
                ctx.workspace.factor(K_group, float(shift_val))
                if not ctx.workspace.succeeded():
                    return False
                for start in range(lo, hi, step):
                    end = min(start + step, hi)
                    sub_dev, sub_idx_cpu = _to_index_pair(
                        pos_cpu[start:end], ctx.device)
                    W_tilde = ctx.workspace.solve(ctx.Y[:, sub_dev])
                    if ctx.intercept is not None:
                        shift_b = ctx.backend.matmul(
                            K_group_rows[None, :], W_tilde)[0]
                        ctx.intercept[sub_idx_cpu] = (
                            ctx.Y_offset_cpu[sub_idx_cpu]
                            - ctx.backend.to_cpu(shift_b))
                    scale_b = ctx.backend.asarray_like(
                        pos_scales[start:end], W_tilde)
                    W_tilde /= scale_b[None, :]
                    ctx.dual_weights[:, sub_idx_cpu] = ctx.backend.to_cpu(
                        W_tilde)
                    del W_tilde

    _write_trivial_group_targets(
        ctx, plan["nan_targets"], plan["zero_targets"])
    return True


def _write_trivial_group_targets(ctx, nan_targets, zero_targets):
    """Write dual weights and intercepts for NaN and zero/asymptotic targets."""
    if len(nan_targets) > 0:
        nan_idx_cpu = ctx.backend.asarray(nan_targets, device="cpu")
        ctx.dual_weights[:, nan_idx_cpu] = float("nan")
        if ctx.intercept is not None:
            ctx.intercept[nan_idx_cpu] = float("nan")

    if len(zero_targets) > 0:
        step = (len(zero_targets)
                if ctx.n_targets_batch is None else ctx.n_targets_batch)
        for start in range(0, len(zero_targets), step):
            idx_np = zero_targets[start:start + step]
            idx_dev, idx_cpu_arr = _to_index_pair(idx_np, ctx.device)
            alpha_b = _batch_or_skip(ctx.alpha, idx_dev, 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                w_zero = ctx.Y[:, idx_dev] / alpha_b[None, :]
            ctx.dual_weights[:, idx_cpu_arr] = ctx.backend.to_cpu(w_zero)
            if ctx.intercept is not None:
                ctx.intercept[idx_cpu_arr] = ctx.Y_offset_cpu[idx_cpu_arr]


class _CholeskyWorkspace:
    """Reusable single-(n, n) Cholesky factorization workspace across backends."""

    def __init__(self, K_ref, backend):
        self._backend_name = backend.name
        self._n = K_ref.shape[0]
        self._failed = False

        if backend.name in ("torch", "torch_cuda", "torch_mps"):
            import torch

            self._torch = torch
            self._orig_device = K_ref.device
            self._work_device = self._orig_device
            if (self._orig_device.type == "mps"
                    and not _mps_supports_cholesky(K_ref)):
                self._work_device = torch.device("cpu")
            self._L_buf = torch.empty(
                (self._n, self._n), dtype=K_ref.dtype, device=self._work_device)
            self._info_buf = torch.zeros(
                (), dtype=torch.int32, device=self._work_device)
            self._bad_info = torch.zeros(
                (), dtype=torch.int32, device=self._work_device)
        elif backend.name == "numpy":
            import scipy.linalg as scipy_linalg

            self._scipy_linalg = scipy_linalg
            self._dtype = K_ref.dtype
            self._L_buf = np.empty(
                (self._n, self._n), dtype=self._dtype, order="F")
            self._c_and_lower = None
        elif backend.name == "cupy":
            import cupy
            import cupyx.scipy.linalg as cupy_scipy_linalg

            self._cupy = cupy
            self._cupy_scipy_linalg = cupy_scipy_linalg
            self._dtype = K_ref.dtype
            self._K_work = cupy.empty((self._n, self._n), dtype=self._dtype)
            self._L = None
        else:
            raise ValueError("Unsupported backend=%r." % (backend.name, ))

    def reset(self):
        """Reset asynchronous failure status before factoring shifts."""
        self._failed = False
        if self._backend_name in ("torch", "torch_cuda", "torch_mps"):
            self._bad_info.zero_()

    def _run_cholesky(self, K_mat, shift, store_factor):
        """Copy K_mat + shift * I into the buffer and run Cholesky."""
        if self._backend_name in ("torch", "torch_cuda", "torch_mps"):
            self._L_buf.copy_(K_mat)
            if shift != 0.0:
                self._L_buf.diagonal().add_(float(shift))
            self._torch.linalg.cholesky_ex(
                self._L_buf,
                check_errors=False,
                out=(self._L_buf, self._info_buf),
            )
            if store_factor:
                self._bad_info.bitwise_or_(self._info_buf)
                return True
            return int(self._info_buf.item()) == 0

        if self._backend_name == "numpy":
            np.copyto(self._L_buf, K_mat)
            if shift != 0.0:
                diag = np.einsum("ii->i", self._L_buf)
                diag += self._dtype.type(shift)
            try:
                c_and_lower = self._scipy_linalg.cho_factor(
                    self._L_buf,
                    lower=True,
                    overwrite_a=True,
                    check_finite=False,
                )
            except self._scipy_linalg.LinAlgError:
                self._c_and_lower = None
                return False
            if store_factor:
                self._c_and_lower = c_and_lower
            return True

        self._L = None
        self._cupy.copyto(self._K_work, K_mat)
        if shift != 0.0:
            self._K_work.ravel()[::self._n + 1] += self._dtype.type(shift)
        try:
            L = self._cupy.linalg.cholesky(self._K_work)
        except self._cupy.linalg.LinAlgError:
            return False
        if store_factor:
            self._L = self._cupy.asfortranarray(L)
        else:
            del L
        return True

    def factor(self, K_mat, shift):
        """Factorize K_mat + shift * I into the reusable workspace buffer."""
        if self._failed:
            return
        if not self._run_cholesky(K_mat, shift, store_factor=True):
            self._failed = True

    def check_psd(self, K_mat, shift):
        """Return True iff Cholesky succeeds on K_mat + shift * I."""
        return self._run_cholesky(K_mat, shift, store_factor=False)

    def solve(self, Y_rhs):
        """Solve (K_mat + shift * I) @ X = Y_rhs using the current factor."""
        if self._failed:
            return Y_rhs

        if self._backend_name in ("torch", "torch_cuda", "torch_mps"):
            rhs = (
                Y_rhs.to(self._work_device)
                if self._work_device != self._orig_device else Y_rhs)
            # Two triangular solves avoid torch.cholesky_solve's (n, n) L clone
            # and per-call GPU->CPU _linalg_check_errors stream synchronization.
            tmp = self._torch.linalg.solve_triangular(
                self._L_buf, rhs, upper=False)
            sol = self._torch.linalg.solve_triangular(
                self._L_buf.t(), tmp, upper=True, out=tmp)
            if self._work_device != self._orig_device:
                return sol.to(self._orig_device)
            return sol
        if self._backend_name == "numpy":
            return self._scipy_linalg.cho_solve(
                self._c_and_lower, Y_rhs, check_finite=False)

        tmp = self._cupy_scipy_linalg.solve_triangular(
            self._L, Y_rhs, lower=True, check_finite=False)
        return self._cupy_scipy_linalg.solve_triangular(
            self._L, tmp, lower=True, trans="T", check_finite=False)

    def succeeded(self):
        """Check whether all queued factorizations since reset() succeeded."""
        if self._failed:
            return False
        if self._backend_name in ("torch", "torch_cuda", "torch_mps"):
            if int(self._bad_info.item()) != 0:
                self._failed = True
                return False
        return True

    def sync(self):
        """Synchronize active GPU stream for accurate calibration timing."""
        if self._backend_name in ("torch_cuda", "torch_mps"):
            if self._orig_device.type == "cuda":
                self._torch.cuda.synchronize(self._orig_device)
            elif (self._orig_device.type == "mps"
                  and hasattr(self._torch, "mps")
                  and hasattr(self._torch.mps, "synchronize")):
                self._torch.mps.synchronize()
        elif self._backend_name == "cupy":
            self._cupy.cuda.get_current_stream().synchronize()


def _mps_supports_cholesky(K_ref):
    """Probe whether PyTorch MPS supports strided cholesky_ex & triangular solves."""
    import torch

    dtype_key = str(K_ref.dtype)
    if dtype_key in _MPS_CHOLESKY_CACHE:
        return _MPS_CHOLESKY_CACHE[dtype_key]

    try:
        probe_A = torch.full(
            (2, 2), 0.5, dtype=K_ref.dtype, device=K_ref.device)
        probe_A.diagonal().add_(2.0)
        probe_b = torch.ones((2, 3), dtype=K_ref.dtype, device=K_ref.device)
        info = torch.zeros((), dtype=torch.int32, device=K_ref.device)
        bad = torch.zeros((), dtype=torch.int32, device=K_ref.device)
        torch.linalg.cholesky_ex(probe_A, check_errors=False,
                                 out=(probe_A, info))
        bad.bitwise_or_(info)
        tmp = torch.linalg.solve_triangular(
            probe_A, probe_b[:, 1:], upper=False)
        torch.linalg.solve_triangular(
            probe_A.t(), tmp, upper=True, out=tmp)
        supported = int(bad.item()) == 0
    except (NotImplementedError, RuntimeError):
        supported = False

    _MPS_CHOLESKY_CACHE[dtype_key] = supported
    return supported


def _diagonalize_group_kernel(K_group, method, negative_eigenvalues,
                              has_positive_scale):
    """Diagonalize a grouped symmetric kernel and check negative eigenvalues."""
    backend = get_backend()

    if method == "eigh":
        eigenvalues, V = backend.eigh(K_group)
    else:
        eigenvalues, V = _eigh_from_svd(K_group)

    min_ev = backend.min(eigenvalues)
    check_nan = False
    if min_ev < 0:
        if negative_eigenvalues == "zeros":
            eigenvalues = backend.copy(eigenvalues)
            eigenvalues[eigenvalues < 0] = 0
        elif negative_eigenvalues == "error":
            if has_positive_scale:
                raise RuntimeError(
                    "Negative eigenvalues. Make sure the kernel is "
                    "positive semi-definite, increase the regularization "
                    "alpha, or use another solver.")
        elif negative_eigenvalues == "nan":
            check_nan = True

    return eigenvalues, V, min_ev, check_nan


def _eigh_from_svd(K_group):
    """Compute eigendecomposition (eigenvalues, V) of symmetric K_group via SVD."""
    backend = get_backend()
    U, S, Vt = backend.svd(K_group)
    V_svd = backend.transpose(Vt)

    signs = backend.ones_like(S)
    signs[backend.sum(U * V_svd, axis=0) < 0] = -1
    eigenvalues = signs * S

    # Check eigenpair consistency to detect tied +sigma / -sigma SVD mixing.
    S_np = backend.to_numpy(S)
    n_samples = K_group.shape[0]
    eps = np.finfo(S_np.dtype).eps
    s_max = float(S_np[0]) if S_np.size else 0.0
    vec_diff = backend.sqrt(
        backend.sum((U - signs[None, :] * V_svd) ** 2, axis=0))
    res_tol = 4.0 * np.sqrt(max(n_samples, 1)) * eps * s_max
    mixed = (S * vec_diff) > res_tol

    if backend.any(mixed):
        U, eigenvalues = _resolve_tied_svd_subspaces(
            K_group, U, eigenvalues, S_np, mixed, s_max=s_max, eps=eps)

    return eigenvalues, U


def _resolve_tied_svd_subspaces(K_group, U, eigenvalues, S_np, mixed,
                                s_max, eps):
    """Diagonalize K_group directly within mixed +/-sigma singular subspaces."""
    backend = get_backend()
    U = backend.copy(U)
    eigenvalues = backend.copy(eigenvalues)

    pos_tol = K_group.shape[0] * eps * s_max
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


def _solve_group_with_eigendecomp(ctx, eig_decomp, K_group_rows, group_targets,
                                  scales_g, alphas_g):
    """Solve one group's target batches using a precomputed eigendecomposition."""
    eigenvalues, V, min_ev, check_nan = eig_decomp
    min_ev_f = float(ctx.backend.to_numpy(min_ev))
    row_mean_proj = (
        ctx.backend.matmul(K_group_rows, V)
        if K_group_rows is not None else None)

    n_group = ctx.n_targets if group_targets is None else len(group_targets)
    step = n_group if ctx.n_targets_batch is None else ctx.n_targets_batch

    for start in range(0, n_group, step):
        end = min(start + step, n_group)
        if group_targets is None:
            batch_dev = batch_cpu = slice(start, end)
        else:
            batch_dev, batch_cpu = _to_index_pair(
                group_targets[start:end], ctx.device)

        weights_b, intercept_shift_b = _solve_eigen_ridge_batch(
            ctx=ctx,
            eigenvalues=eigenvalues,
            V=V,
            Y_batch=ctx.Y[:, batch_dev],
            scale_b_64=scales_g[start:end],
            alpha_b_64=alphas_g[start:end],
            min_ev_f=min_ev_f,
            check_nan_targets=check_nan,
            row_mean_proj=row_mean_proj,
        )
        ctx.dual_weights[:, batch_cpu] = ctx.backend.to_cpu(weights_b)
        if ctx.intercept is not None:
            ctx.intercept[batch_cpu] = (
                ctx.Y_offset_cpu[batch_cpu]
                - ctx.backend.to_cpu(intercept_shift_b))
        del weights_b, intercept_shift_b


def _solve_eigen_ridge_batch(ctx, eigenvalues, V, Y_batch, scale_b_64,
                             alpha_b_64, min_ev_f, check_nan_targets,
                             row_mean_proj=None):
    """Solve (scale * V diag(eigenvalues) V^T + alpha I) W = Y for a batch."""
    backend = ctx.backend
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
        & (scale_b_64 >= ctx.tiny)
        & (scale_b_64 <= 0.1 * ctx.max_float)
        & (alpha_b_64 > 0.0)
    )
    if np.all(std_ok):
        shifts_64 = alpha_b_64 / scale_b_64
        if np.all(shifts_64 <= 0.1 * ctx.max_float):
            shifts_dev = backend.asarray_like(shifts_64, eigenvalues)
            scales_dev = backend.asarray_like(scale_b_64, eigenvalues)
            VT_Y = backend.matmul(backend.transpose(V), Y_batch)
            VT_Y = VT_Y / (eigenvalues[:, None] + shifts_dev[None, :])
            intercept_shift = (
                backend.matmul(row_mean_proj[None, :], VT_Y)[0]
                if row_mean_proj is not None else None)
            VT_Y = VT_Y / scales_dev[None, :]
            weights_batch = backend.matmul(V, VT_Y)
            return weights_batch, intercept_shift

    inv_denom, scaled_inv_denom = _build_extreme_spectral_filters(
        backend, eigenvalues, scale_b_64, alpha_b_64, nan_cols,
        need_scaled=(row_mean_proj is not None))

    VT_Y = backend.matmul(backend.transpose(V), Y_batch)
    weights_batch = backend.matmul(V, inv_denom * VT_Y)
    intercept_shift = (
        backend.matmul(row_mean_proj[None, :], scaled_inv_denom * VT_Y)[0]
        if row_mean_proj is not None else None)

    if np.any(nan_cols):
        nan_mask_dev = backend.asarray(nan_cols, device=ctx.device)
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

    if method == "eigh":
        # diagonalization: K = V @ np.diag(eigenvalues) @ V.T
        eigenvalues, V = backend.eigh(K)
        # match SVD notations: K = U @ np.diag(eigenvalues) @ Vt
        U = V
        Vt = V.T
    elif method == "svd":
        # SVD: K = U @ np.diag(eigenvalues) @ Vt
        U, eigenvalues, Vt = backend.svd(K)
    else:
        raise ValueError("Unknown method=%r." % (method, ))

    too_small_alpha = None
    # negative eigenvalues can emerge from incorrect kernels, or from float32
    if eigenvalues[0] < 0:
        if negative_eigenvalues == "nan":
            too_small_alpha = alpha < -eigenvalues[0] * 2

        elif negative_eigenvalues == "zeros":
            eigenvalues = backend.clip(eigenvalues, 0, None)

        elif negative_eigenvalues == "ignore":
            pass

        elif negative_eigenvalues == "error":
            raise RuntimeError(
                "Negative eigenvalues. Make sure the kernel is positive "
                "semi-definite, increase the regularization alpha, or use"
                "another solver.")
        else:
            raise ValueError("Unknown negative_eigenvalues=%r." %
                             (negative_eigenvalues, ))

    inverse = 1 / (alpha[None] + eigenvalues[:, None])
    if too_small_alpha is not None and backend.any(too_small_alpha):
        inverse[:, too_small_alpha] = backend.asarray_like(
            backend.nan, inverse)

    n_samples, n_targets = Y.shape
    dual_weights = backend.zeros_like(K, shape=(n_samples, n_targets),
                                      device="cpu")
    if n_targets_batch is None:
        n_targets_batch = n_targets

    if inverse.shape[1] == 1 and n_samples < n_targets:
        resolution = backend.matmul(Vt.T, inverse * U.T)
    else:
        resolution = None

    for start in range(0, n_targets, n_targets_batch):
        batch = slice(start, start + n_targets_batch)
        if resolution is not None:
            weights_batch = backend.matmul(resolution, Y[:, batch])
        else:
            Ut_Y = backend.matmul(U.T, Y[:, batch])
            Ut_Y *= _batch_or_skip(inverse, batch, 1)
            weights_batch = backend.matmul(Vt.T, Ut_Y)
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
