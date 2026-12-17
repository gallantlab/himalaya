import numbers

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


def _group_deltas(deltas_np, deltas_tol=None):
    """Group targets whose kernel weights exp(deltas) are proportional.

    Decompose ``exp(deltas[:, t]) = scales[t] * group_gammas[:, inverse[t]]``
    where each column of ``group_gammas`` is non-negative and sums to 1.
    Targets whose normalized kernel weights agree within ``deltas_tol`` in
    L-infinity norm are assigned to the same group so that their normalized
    weighted kernel only needs to be diagonalized once.

    Non-finite entries are handled consistently with the limit of
    ``exp(deltas)``:
    - Any ``NaN`` in ``deltas[:, t]`` sets ``scales[t] = NaN`` so ``NaN``
      propagates to the corresponding target's weights (and intercept).
    - ``+inf`` entries in ``deltas[:, t]`` (with no ``NaN``) set
      ``scales[t] = +inf`` and distribute ``group_gammas`` equally across the
      ``+inf`` kernels for that target.
    - All ``-inf`` entries in ``deltas[:, t]`` set ``scales[t] = 0``.

    Parameters
    ----------
    deltas_np : numpy.ndarray of shape (n_kernels, n_targets)
        Log kernel weights on CPU.
    deltas_tol : float >= 0 or None
        L-infinity tolerance on normalized kernel weights
        ``exp(deltas) / sum(exp(deltas))`` for merging targets into the same
        group. If None, uses ``16 * finfo(dtype).eps`` to absorb floating-point
        roundoff from ``deltas = log(gammas) - log(alphas)``. Set to 0 for
        strict bitwise grouping.

    Returns
    -------
    group_gammas : numpy.ndarray of shape (n_kernels, n_groups)
        Normalized kernel weights for each group (columns sum to 1).
    scales : numpy.ndarray of shape (n_targets, )
        Per-target total kernel weight ``sum_i exp(deltas[i, t])``.
    inverse : numpy.ndarray of shape (n_targets, )
        Group index in ``[0, n_groups)`` for each target.
    """
    n_kernels, n_targets = deltas_np.shape
    dtype = deltas_np.dtype
    if deltas_tol is None:
        deltas_tol = 16 * np.finfo(dtype).eps

    gammas = np.full((n_kernels, n_targets), 1.0 / n_kernels, dtype=dtype)
    scales = np.zeros(n_targets, dtype=dtype)

    nan_col = np.any(np.isnan(deltas_np), axis=0)
    posinf_entry = deltas_np == np.inf
    posinf_col = ~nan_col & np.any(posinf_entry, axis=0)
    neginf_col = ~nan_col & ~posinf_col & np.all(deltas_np == -np.inf, axis=0)
    normal_col = ~(nan_col | posinf_col | neginf_col)

    if np.any(nan_col):
        scales[nan_col] = np.nan

    if np.any(posinf_col):
        inf_ind = posinf_entry[:, posinf_col].astype(dtype)
        gammas[:, posinf_col] = (
            inf_ind / np.sum(inf_ind, axis=0, keepdims=True)
        ).astype(dtype, copy=False)
        scales[posinf_col] = np.inf

    if np.any(normal_col):
        d_norm = deltas_np[:, normal_col]
        d_max = np.max(d_norm, axis=0, keepdims=True)
        with np.errstate(over="ignore", under="ignore"):
            u = np.exp(d_norm - d_max)
            u_sum = np.sum(u, axis=0, keepdims=True)
            gammas[:, normal_col] = (u / u_sum).astype(dtype, copy=False)
            scales[normal_col] = np.exp(
                d_max[0] + np.log(u_sum[0])
            ).astype(dtype, copy=False)

    if n_targets == 1:
        return gammas, scales, np.zeros(1, dtype=np.int64)
    if n_kernels == 1:
        return (
            np.ones((1, 1), dtype=dtype),
            scales,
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
        return uniq_gammas.astype(dtype, copy=False), scales, uniq_inv

    # Project unique columns onto deterministic incommensurable weights so
    # nearby columns in L-infinity norm lie within a narrow 1D projection window.
    proj_weights = np.sin(
        np.arange(1, n_kernels + 1, dtype=np.float64) * 12.9898 + 78.233)
    proj = proj_weights @ uniq_gammas.astype(np.float64)
    p_order = np.argsort(proj, kind="mergesort")
    p_sorted = proj[p_order]
    g_sorted = uniq_gammas[:, p_order]

    max_proj_gap = (
        float(deltas_tol) * float(np.sum(np.abs(proj_weights))) * 1.000001)
    cluster_of_uniq = np.empty(n_uniq, dtype=np.int64)
    rep_projs = []
    rep_cols = []
    for pos in range(n_uniq):
        col = g_sorted[:, pos]
        p_val = p_sorted[pos]
        matched = -1
        for r_id in range(len(rep_projs) - 1, -1, -1):
            if p_val - rep_projs[r_id] > max_proj_gap:
                break
            if np.max(np.abs(col - rep_cols[r_id])) <= deltas_tol:
                matched = r_id
                break
        if matched == -1:
            matched = len(rep_projs)
            rep_projs.append(p_val)
            rep_cols.append(col)
        cluster_of_uniq[p_order[pos]] = matched

    n_groups = len(rep_cols)
    group_gammas_64 = np.zeros((n_kernels, n_groups), dtype=np.float64)
    np.add.at(
        group_gammas_64.T,
        cluster_of_uniq,
        uniq_gammas_T.astype(np.float64) * uniq_counts[:, None],
    )
    group_gammas_64 /= np.sum(group_gammas_64, axis=0, keepdims=True)
    group_gammas = group_gammas_64.astype(dtype, copy=False)
    inverse = cluster_of_uniq[uniq_inv]
    return group_gammas, scales, inverse


def _svd_symmetric_eigen(K_g):
    """Recover orthonormal eigenvectors and signed eigenvalues of symmetric K_g via SVD."""
    backend = get_backend()
    U, S, Vt = backend.svd(K_g)
    V = backend.transpose(Vt)
    uv = backend.sum(U * V, axis=0)

    signs = backend.ones_like(S)
    signs[uv < 0] = -1
    eigenvalues = signs * S

    # Handle the degenerate case where +sigma and -sigma share (or nearly
    # share) a singular value subspace so ||S_k * (u_k - signs_k * v_k)||_2
    # exceeds machine precision. Project K_g onto each contiguous cluster of
    # close singular values and diagonalize the small symmetric block directly.
    S_np = backend.to_numpy(S)
    n = K_g.shape[0]
    eps = np.finfo(S_np.dtype).eps
    s_max = float(S_np[0]) if S_np.size else 0.0
    vec_diff = backend.sqrt(backend.sum((U - signs[None, :] * V) ** 2, axis=0))
    res_tol = 4.0 * np.sqrt(max(n, 1)) * eps * s_max
    mixed = (S * vec_diff) > res_tol
    if backend.any(mixed):
        mixed_np = backend.to_numpy(mixed)
        U = backend.copy(U)
        eigenvalues = backend.copy(eigenvalues)
        pos_tol = n * eps * s_max
        gaps = (S_np[:-1] - S_np[1:]) <= (1e-2 * S_np[:-1] + pos_tol)
        visited = np.zeros(len(S_np), dtype=bool)
        for ii in np.flatnonzero(mixed_np):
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
                backend.transpose(U_sub), backend.matmul(K_g, U_sub))
            K_sub = 0.5 * (K_sub + backend.transpose(K_sub))
            ev_sub, W = backend.eigh(K_sub)
            U[:, sub] = backend.matmul(U_sub, W)
            eigenvalues[sub] = ev_sub

    return U, eigenvalues, backend.transpose(U)


def _solve_decomposed_kernel_batch(U, eigenvalues, Vt, min_ev, Y_batch,
                                   scale_batch, alpha_batch,
                                   check_nan_targets, kv=None):
    """Solve (scale * U diag(eigenvalues) Vt + alpha I) W = Y for a batch."""
    backend = get_backend()
    nan_scale = backend.isnan(scale_batch)
    inf_scale = backend.isinf(scale_batch)
    has_nan_scale = bool(backend.any(nan_scale))
    has_inf_scale = bool(backend.any(inf_scale))

    safe_scale = scale_batch
    if has_nan_scale or has_inf_scale:
        safe_scale = backend.copy(scale_batch)
        if has_nan_scale:
            safe_scale[nan_scale] = 0
        if has_inf_scale:
            safe_scale[inf_scale] = 0

    denom = safe_scale[None, :] * eigenvalues[:, None] + alpha_batch[None, :]
    inv_ev = 1.0 / denom

    if has_inf_scale:
        ev_np = backend.to_numpy(eigenvalues)
        eps = np.finfo(ev_np.dtype).eps
        max_abs_ev = float(np.max(np.abs(ev_np))) if ev_np.size else 0.0
        tol_ev = eigenvalues.shape[0] * eps * max_abs_ev
        zero_ev_np = np.abs(ev_np) <= tol_ev
        zero_ev = backend.abs(eigenvalues) <= tol_ev

        inf_inv = backend.zeros_like(inv_ev)
        if backend.any(zero_ev):
            inf_inv[zero_ev, :] = (
                backend.ones_like(inv_ev, shape=(1, inv_ev.shape[1]))
                / alpha_batch[None, :])
        if inf_scale.shape[0] == 1:
            inv_ev = inf_inv
        else:
            inv_ev[:, inf_scale] = inf_inv[:, inf_scale]

    UT_Y = backend.matmul(backend.transpose(U), Y_batch)
    weights_batch = backend.matmul(backend.transpose(Vt), inv_ev * UT_Y)

    intercept_shift = None
    if kv is not None:
        scaled_inv_ev = safe_scale[None, :] * inv_ev
        if has_inf_scale:
            pinv_np = np.where(
                ~zero_ev_np,
                1.0 / np.where(~zero_ev_np, ev_np, 1.0),
                0.0,
            ).astype(ev_np.dtype, copy=False)
            pinv_ev = backend.asarray_like(pinv_np, eigenvalues)
            if inf_scale.shape[0] == 1:
                scaled_inv_ev = (
                    pinv_ev[:, None]
                    * backend.ones_like(inv_ev, shape=(1, inv_ev.shape[1])))
            else:
                scaled_inv_ev[:, inf_scale] = pinv_ev[:, None]
        intercept_shift = backend.matmul(
            kv[None, :], scaled_inv_ev * UT_Y)[0]

    nan_mask = nan_scale
    if check_nan_targets:
        under_reg = (alpha_batch + scale_batch * (min_ev * 2)) < 0
        nan_mask = nan_mask | under_reg

    if backend.any(nan_mask):
        if nan_mask.shape[0] == 1:
            weights_batch = backend.full_like(weights_batch, float("nan"))
            if intercept_shift is not None:
                intercept_shift = backend.full_like(
                    intercept_shift, float("nan"))
        else:
            weights_batch[:, nan_mask] = float("nan")
            if intercept_shift is not None:
                intercept_shift[nan_mask] = float("nan")

    return weights_batch, intercept_shift


def solve_weighted_kernel_ridge_eigenvalues(
        Ks, Y, deltas, alpha=1., method="eigh", fit_intercept=False,
        negative_eigenvalues="zeros", n_targets_batch=None, random_state=None,
        deltas_tol=None):
    """Solve weighted kernel ridge regression by grouping deltas and diagonalizing.

    Solve the kernel ridge regression::

        w* = argmin_w ||K @ w - Y||^2 + alpha (w.T @ K @ w)

    where the kernel K for each target is a weighted sum of multiple kernels::

        K = sum_i exp(deltas[i]) Ks[i]

    Targets whose kernel weights ``exp(deltas)`` are proportional (i.e. share
    the same normalized kernel weights ``exp(deltas) / sum(exp(deltas))`` up to
    ``deltas_tol``) share the same eigenvectors and are solved jointly with a
    single kernel diagonalization. This is much faster than iterative solvers
    when many targets share kernel weight ratios, such as when refitting from
    ``MultipleKernelRidgeCV(solver="random_search")`` or when ``deltas`` has
    few unique columns.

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
    method : str in {"eigh", "svd"}
        Method used to diagonalize each grouped kernel.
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
        L-infinity tolerance on normalized kernel weights
        ``exp(deltas) / sum(exp(deltas))`` for grouping targets together.
        If None, uses ``16 * finfo(dtype).eps``. Set to 0 for strict exact
        grouping.

    Returns
    -------
    dual_weights : array of shape (n_samples, n_targets)
        Kernel ridge coefficients (stored on CPU memory).
    intercept : array of shape (n_targets,)
        Intercept. Only returned when fit_intercept is True.
    """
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
    if method not in ("eigh", "svd"):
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

    if fit_intercept:
        Ks, Y, Ks_rows, Y_offset = _helper_intercept(Ks, Y)

    n_kernels, n_samples, _ = Ks.shape
    _, n_targets = Y.shape
    device = getattr(Ks, "device", None)

    deltas_np = backend.to_numpy(deltas)
    group_gammas_np, scales_np, inverse_np = _group_deltas(
        deltas_np, deltas_tol=deltas_tol)
    n_groups = group_gammas_np.shape[1]

    group_gammas = backend.asarray_like(group_gammas_np, Ks)
    scales = backend.asarray_like(scales_np, Ks)
    Ks_flat = Ks.reshape(n_kernels, n_samples * n_samples)

    def _has_positive_scale(scale_slice_np):
        valid = scale_slice_np[~np.isnan(scale_slice_np)]
        return bool(np.any(valid > 0))

    def _decompose_group_kernel(K_g, has_positive_scale):
        if method == "eigh":
            eigenvalues, V = backend.eigh(K_g)
            U = V
            Vt = backend.transpose(V)
        else:
            U, eigenvalues, Vt = _svd_symmetric_eigen(K_g)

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
        return U, eigenvalues, Vt, min_ev, check_nan

    dual_weights = backend.zeros_like(Ks, shape=(n_samples, n_targets),
                                      device="cpu")
    intercept = (backend.copy(backend.to_cpu(Y_offset))
                 if fit_intercept else None)

    if n_groups == 1:
        K_0 = backend.matmul(group_gammas[:, 0], Ks_flat).reshape(
            n_samples, n_samples)
        has_pos = _has_positive_scale(scales_np)
        U, eigenvalues, Vt, min_ev, check_nan = _decompose_group_kernel(
            K_0, has_pos)
        del K_0
        kv = (backend.matmul(backend.matmul(group_gammas[:, 0], Ks_rows),
                             backend.transpose(Vt))
              if fit_intercept else None)
        step = n_targets if n_targets_batch is None else n_targets_batch
        for start in range(0, n_targets, step):
            batch = slice(start, start + step)
            weights_batch, intercept_shift = _solve_decomposed_kernel_batch(
                U, eigenvalues, Vt, min_ev, Y[:, batch],
                _batch_or_skip(scales, batch, 0),
                _batch_or_skip(alpha, batch, 0), check_nan, kv=kv)
            dual_weights[:, batch] = backend.to_cpu(weights_batch)
            if fit_intercept:
                intercept[batch] -= backend.to_cpu(intercept_shift)
    else:
        order = np.argsort(inverse_np, kind="mergesort")
        counts = np.bincount(inverse_np, minlength=n_groups)
        starts = np.concatenate([[0], np.cumsum(counts)])

        for g in range(n_groups):
            g_start = int(starts[g])
            g_end = int(starts[g + 1])
            K_g = backend.matmul(group_gammas[:, g], Ks_flat).reshape(
                n_samples, n_samples)
            has_pos = _has_positive_scale(scales_np[order[g_start:g_end]])
            U, eigenvalues, Vt, min_ev, check_nan = _decompose_group_kernel(
                K_g, has_pos)
            del K_g
            kv = (backend.matmul(backend.matmul(group_gammas[:, g], Ks_rows),
                                 backend.transpose(Vt))
                  if fit_intercept else None)
            step = ((g_end - g_start)
                    if n_targets_batch is None else n_targets_batch)
            for b_start in range(g_start, g_end, step):
                b_end = min(b_start + step, g_end)
                b_idx_np = order[b_start:b_end]
                b_idx_dev = backend.to_gpu(backend.asarray(b_idx_np),
                                           device=device)
                b_idx_cpu = backend.to_cpu(b_idx_dev)
                alpha_b = (alpha[b_idx_dev] if alpha.shape[0] > 1 else alpha)
                weights_b, intercept_shift_b = _solve_decomposed_kernel_batch(
                    U, eigenvalues, Vt, min_ev, Y[:, b_idx_dev],
                    scales[b_idx_dev], alpha_b, check_nan, kv=kv)
                dual_weights[:, b_idx_cpu] = backend.to_cpu(weights_b)
                if fit_intercept:
                    intercept[b_idx_cpu] -= backend.to_cpu(intercept_shift_b)

    if fit_intercept:
        return dual_weights, intercept
    else:
        return dual_weights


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
