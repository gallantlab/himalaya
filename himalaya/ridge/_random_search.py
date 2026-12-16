import warnings
import numbers

import numpy as np

from ..backend import get_backend
from ..backend._utils import _dtype_to_str
from ..progress_bar import bar
from ..scoring import l2_neg_loss
from ..validation import check_random_state
from ..validation import check_cv
from ..kernel_ridge import generate_dirichlet_samples
from ..kernel_ridge._random_search import (
    _prepare_cv_splits,
    _score_cv_fold_from_decomposition,
    _select_best_alphas,
)


def solve_group_ridge_random_search(
    Xs, Y, n_iter=100, concentration=[0.1,
                                      1.0], alphas=1.0, fit_intercept=False,
    score_func=l2_neg_loss, cv=5, return_weights=False, local_alpha=True,
    jitter_alphas=False, random_state=None, n_targets_batch=None,
    n_targets_batch_refit=None, n_alphas_batch=None, progress_bar=True,
    conservative=False, Y_in_cpu=False, diagonalize_method="svd", warn=True):
    """Solve group ridge regression using random search on the simplex.

    Solve the group-regularized ridge regression::

        b* = argmin_b ||Z @ b - Y||^2 + ||b||^2

    where the feature space X_i is scaled by a group scaling ::

        Z_i = exp(deltas[i] / 2) X_i

    Parameters
    ----------
    Xs : list of len (n_spaces), with arrays of shape (n_samples, n_features)
        Input features.
    Y : array of shape (n_samples, n_targets)
        Target data.
    n_iter : int, or array of shape (n_iter, n_spaces)
        Number of feature-space weights combination to search.
        If an array is given, the solver uses it as the list of weights
        to try, instead of sampling from a Dirichlet distribution.
    concentration : float, or list of float
        Concentration parameters of the Dirichlet distribution.
        If a list, iteratively cycle through the list.
        Not used if n_iter is an array.
    alphas : float or array of shape (n_alphas, )
        Range of ridge regularization parameter. The log group-weights
        ``deltas`` are equal to log(gamma/alpha), where gamma is randomly
        sampled on the simplex, and alpha is selected from a list of
        candidates.
    fit_intercept : boolean
        Whether to fit an intercept.
        If False, Xs and Y must be zero-mean over samples.
    score_func : callable
        Function used to compute the score of predictions versus Y.
    cv : int or scikit-learn splitter
        Cross-validation splitter. If an int, KFold is used.
    return_weights : bool
        Whether to refit on the entire dataset and return the weights.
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
        Used for memory reasons. If None, uses all n_targets at once.
    n_alphas_batch : int or None
        Size of the batch for over alphas. Used for memory reasons.
        If None, uses all n_alphas at once.
    progress_bar : bool
        If True, display a progress bar over gammas.
    conservative : bool
        If True, when selecting the hyperparameter alpha, take the largest one
        that is less than one standard deviation away from the best.
        If False, take the best.
    Y_in_cpu : bool
        If True, keep the target values ``Y`` in CPU memory (slower).
    diagonalize_method : str in {"svd"}
        Method used to diagonalize the features.
    warn : bool
        If True, warn if the number of samples is smaller than the number of
        features.

    Returns
    -------
    deltas : array of shape (n_spaces, n_targets)
        Best log feature-space weights for each target.
    refit_weights : array of shape (n_features, n_targets), or None
        Refit regression weights on the entire dataset, using selected best
        hyperparameters. Refit weights are always stored on CPU memory.
    cv_scores : array of shape (n_iter, n_targets)
        Cross-validation scores per iteration, averaged over splits, for the
        best alpha. Cross-validation scores will always be on CPU memory.
    intercept : array of shape (n_targets,)
        Intercept. Only returned when fit_intercept is True.
    """
    backend = get_backend()
    n_spaces = len(Xs)
    if isinstance(n_iter, int):
        gammas = generate_dirichlet_samples(n_samples=n_iter,
                                            n_kernels=n_spaces,
                                            concentration=concentration,
                                            random_state=random_state)
        gammas[0] = 1 / n_spaces
    elif n_iter.ndim == 2:
        gammas = n_iter
        assert gammas.shape[1] == n_spaces
    else:
        raise ValueError("Unknown parameter n_iter=%r." % (n_iter, ))

    if isinstance(alphas, numbers.Number) or alphas.ndim == 0:
        alphas = backend.ones_like(Y, shape=(1, )) * alphas

    dtype = Xs[0].dtype
    gammas = backend.copy(backend.asarray(gammas, dtype=dtype))
    dtype = gammas.dtype
    # A weight that casts to zero, or whose sqrt is flushed to zero, zeroes X_
    # and then fills it with NaNs when the scaling is undone. In float32, this
    # happens with weights sampled from a Dirichlet distribution with a small
    # concentration, and on MPS, which flushes subnormals to zero in sqrt.
    min_normal = backend.asarray_like(
        np.finfo(_dtype_to_str(dtype)).tiny, gammas)
    small_nonnegative = (gammas >= 0) & (gammas < min_normal)
    gammas[small_nonnegative] = min_normal
    device = getattr(gammas, "device", None)
    gammas, alphas = backend.check_arrays(gammas, alphas)
    Y = backend.asarray(Y, dtype=dtype, device="cpu" if Y_in_cpu else device)
    Xs = [backend.asarray(X, dtype=dtype, device=device) for X in Xs]

    # stack all features
    X_raw = backend.concatenate(Xs, 1)
    n_features_list = [X.shape[1] for X in Xs]
    n_features = X_raw.shape[1]
    start_and_end = np.concatenate([[0], np.cumsum(n_features_list)])
    slices = [
        slice(int(start), int(end))
        for start, end in zip(start_and_end[:-1], start_and_end[1:])
    ]
    del Xs

    n_samples, n_features = X_raw.shape
    if n_samples < n_features and warn:
        warnings.warn(
            "Solving banded ridge is slower than solving multiple-kernel ridge"
            f" when n_samples < n_features (here {n_samples} < {n_features}). "
            "Using linear kernels in "
            "himalaya.kernel_ridge.MultipleKernelRidgeCV or "
            "himalaya.kernel_ridge.solve_multiple_kernel_ridge_random_search "
            "would be faster. Use warn=False to silence this warning.",
            UserWarning)
    if X_raw.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have the same number of samples.")

    if diagonalize_method != "svd":
        raise ValueError("Unknown method=%r." % (diagonalize_method, ))

    X_offset, Y_offset = None, None
    if fit_intercept:
        X_offset = X_raw.mean(0)
        Y_offset = Y.mean(0)
        X_raw = X_raw - X_offset
        Y = Y - Y_offset

    n_samples, n_targets = Y.shape
    if n_targets_batch is None:
        n_targets_batch = n_targets
    if n_targets_batch_refit is None:
        n_targets_batch_refit = n_targets_batch
    if n_alphas_batch is None:
        n_alphas_batch = len(alphas)

    cv = check_cv(cv, Y)
    n_splits = cv.get_n_splits()
    splits = _prepare_cv_splits(cv, Y, device, Y_in_cpu, backend)

    random_generator, given_alphas = None, None
    if jitter_alphas:
        random_generator = check_random_state(random_state)
        given_alphas = backend.copy(alphas)

    best_gammas = backend.full_like(gammas, fill_value=1.0 / n_spaces,
                                    shape=(n_spaces, n_targets))
    best_alphas = backend.ones_like(gammas, shape=n_targets)
    cv_scores = backend.zeros_like(gammas, shape=(len(gammas), n_targets),
                                   device="cpu")
    current_best_scores = backend.full_like(gammas, fill_value=-backend.inf,
                                            shape=n_targets)
    best_gamma_indices = np.full(n_targets, -1, dtype=np.int64)

    # initialize refit ridge weights
    refit_weights = None
    if return_weights:
        refit_weights = backend.zeros_like(gammas,
                                           shape=(n_features, n_targets),
                                           device="cpu")

    feature_scales = backend.ones_like(X_raw, shape=(n_features, ))
    epsilon = np.finfo(_dtype_to_str(dtype)).eps
    scores = backend.zeros_like(gammas,
                                shape=(n_splits, len(alphas), n_targets))

    def _scale_features(gamma_vec):
        sqrt_g = backend.sqrt(gamma_vec)
        for kk in range(n_spaces):
            feature_scales[slices[kk]] = sqrt_g[kk]
        return X_raw * feature_scales

    for ii, gamma in enumerate(
            bar(gammas, '%d random sampling with cv' % len(gammas),
                use_it=progress_bar)):

        X_ = _scale_features(gamma)

        if jitter_alphas:
            noise = backend.asarray_like(random_generator.rand(), alphas)
            alphas = given_alphas * (10 ** (noise - 0.5))

        for jj, (train_dev, test_dev, train_y, test_y) in enumerate(splits):
            if isinstance(train_dev, tuple):
                s1, s2 = train_dev
                Xtrain = backend.concatenate([X_[s1], X_[s2]], 0)
            else:
                Xtrain = X_[train_dev]
            Xtest = X_[test_dev]

            if fit_intercept:
                Xtrain_mean = Xtrain.mean(0)
                Xtrain = Xtrain - Xtrain_mean
                Xtest = Xtest - Xtrain_mean

            U, eigenvalues, Vt = backend.svd(Xtrain, full_matrices=False)
            C = backend.matmul(Xtest, Vt.T)
            ev_weighting = eigenvalues[None, :] / (
                alphas[:, None] + (eigenvalues ** 2)[None, :])
            too_small_alphas = None
            if eigenvalues[0] < 0:
                too_small_alphas = alphas < -eigenvalues[0] * 2

            _score_cv_fold_from_decomposition(
                C=C, U=U, ev_weighting=ev_weighting,
                too_small_alphas=too_small_alphas, Y=Y,
                train_y=train_y, test_y=test_y,
                fit_intercept=fit_intercept, score_func=score_func,
                scores_fold=scores[jj], n_targets_batch=n_targets_batch,
                n_alphas_batch=n_alphas_batch, device=device, backend=backend,
                Y_in_cpu=Y_in_cpu)
            del Xtrain, Xtest, U, eigenvalues, Vt, C, ev_weighting

        # select best alphas
        alphas_argmax, cv_scores_ii = _select_best_alphas(
            scores, alphas, local_alpha, conservative)
        cv_scores[ii, :] = backend.to_cpu(cv_scores_ii)

        # update best_gammas and best_alphas
        if local_alpha:
            mask = cv_scores_ii > current_best_scores + epsilon
        else:
            update = cv_scores_ii.mean() > current_best_scores.mean() + epsilon
            mask = backend.full_like(cv_scores_ii, fill_value=update,
                                     dtype=bool)
        if backend.any(mask):
            current_best_scores[mask] = cv_scores_ii[mask]
            best_gammas[:, mask] = gamma[:, None]
            best_alphas[mask] = alphas[alphas_argmax[mask]]
            best_gamma_indices[backend.to_numpy(mask)] = ii

        del X_, mask
    del scores

    # Refit primal weights on the entire dataset once per winning gamma.
    if return_weights:
        valid_winners = best_gamma_indices >= 0
        if np.any(valid_winners):
            for ii in np.unique(best_gamma_indices[valid_winners]):
                gamma = gammas[int(ii)]
                target_indices_np = np.flatnonzero(best_gamma_indices == ii)
                target_indices_dev = backend.to_gpu(
                    target_indices_np, device=device)
                target_indices_y = (target_indices_np
                                    if Y_in_cpu else target_indices_dev)
                alphas_ii = best_alphas[target_indices_dev]

                X_ = _scale_features(gamma)
                U, s, Vt = backend.svd(X_, full_matrices=False)
                del X_
                if s[0] < 0:
                    s = backend.clip(s, 0, None)
                s2 = s ** 2

                primal_weights = backend.zeros_like(
                    gammas, shape=(n_features, len(target_indices_np)),
                    device="cpu")
                Ut = U.T
                Vt_T = Vt.T
                for start in range(0, len(target_indices_np),
                                   n_targets_batch_refit):
                    batch = slice(start, start + n_targets_batch_refit)
                    Y_sub = backend.to_gpu(
                        Y[:, target_indices_y[batch]], device=device)
                    Ut_Y = backend.matmul(Ut, Y_sub)
                    Ut_Y *= s[:, None] / (
                        s2[:, None] + alphas_ii[batch][None, :])
                    weights_sub = backend.matmul(Vt_T, Ut_Y)
                    primal_weights[:, batch] = backend.to_cpu(weights_sub)
                    del Y_sub, Ut_Y, weights_sub
                del U, s, s2, Vt, Vt_T

                # multiply again by np.sqrt(g), as we then want to use
                # the primal weights on the unscaled features Xs, and not
                # on the scaled features (np.sqrt(g) * Xs)
                primal_weights *= backend.to_cpu(feature_scales)[:, None]
                refit_weights[:, target_indices_np] = primal_weights
                del primal_weights

    deltas = backend.log(best_gammas) - backend.log(best_alphas[None, :])

    if fit_intercept:
        intercept = (backend.to_cpu(Y_offset) -
                     backend.to_cpu(X_offset) @ refit_weights
                     ) if return_weights else None
        return deltas, refit_weights, cv_scores, intercept
    else:
        return deltas, refit_weights, cv_scores


def _decompose_ridge(Xtrain, alphas, n_alphas_batch=None, method="svd",
                     negative_eigenvalues="zeros"):
    """Precompute resolution matrices for ridge predictions.

    To compute the prediction::

        Ytest_hat = Xtest @ (XTX + alphas * Id)^-1 @ Xtrain^T @ Ytrain

        where XTX = Xtrain^T @ Xtrain,

    this function precomputes::

        matrices = (XTX + alphas * Id)^-1 @ Xtrain^T.

    Parameters
    ----------
    Xtrain : array of shape (n_samples_train, n_features)
        Concatenated input features.
    alphas : float, or array of shape (n_alphas, )
        Range of ridge regularization parameter.
    n_alphas_batch : int or None
        If not None, returns a generator over batches of alphas.
    method : str in {"svd"}
        Method used to diagonalize the kernel.
    negative_eigenvalues : str in {"nan", "error", "zeros"}
        If the decomposition leads to negative eigenvalues (wrongly emerging
        from float32 errors):
            - "error" raises an error.
            - "zeros" replaces them with zeros.
            - "nan" returns nans if the regularization does not compensate
                twice the smallest negative value, else it ignores the problem.

    Returns
    -------
    matrices : array of shape (n_alphas, n_samples_test, n_samples_train) or \
        (n_alphas, n_features, n_samples_train) if test is not None
        Precomputed resolution matrices.
    alpha_batch : slice
        Slice of the batch of alphas.
    """
    backend = get_backend()

    use_alpha_batch = n_alphas_batch is not None
    if n_alphas_batch is None:
        n_alphas_batch = len(alphas)

    if method == "svd":
        # SVD: X = U @ np.diag(eigenvalues) @ Vt
        U, eigenvalues, Vt = backend.svd(Xtrain, full_matrices=False)
    else:
        raise ValueError("Unknown method=%r." % (method, ))

    for start in range(0, len(alphas), n_alphas_batch):
        batch = slice(start, start + n_alphas_batch)

        ev_weighting = eigenvalues / (alphas[batch, None] + eigenvalues ** 2)

        # negative eigenvalues can emerge from incorrect kernels,
        # or from float32
        if eigenvalues[0] < 0:
            if negative_eigenvalues == "nan":
                ev_weighting[alphas[batch] < -eigenvalues[0] * 2, :] = \
                    backend.asarray(backend.nan, type=ev_weighting.dtype)

            elif negative_eigenvalues == "zeros":
                eigenvalues[eigenvalues < 0] = 0

            elif negative_eigenvalues == "error":
                raise RuntimeError(
                    "Negative eigenvalues. Make sure the kernel is positive "
                    "semi-definite, increase the regularization alpha, or use"
                    "another solver.")
            else:
                raise ValueError("Unknown negative_eigenvalues=%r." %
                                 (negative_eigenvalues, ))

        matrices = backend.matmul(Vt.T, ev_weighting[:, :, None] * U.T)

        if use_alpha_batch:
            yield matrices, batch
        else:
            return matrices, batch

        del matrices


#: Dictionary with all group ridge solvers
GROUP_RIDGE_SOLVERS = {
    "random_search": solve_group_ridge_random_search,
}


def solve_ridge_cv_svd(X, Y, alphas=1.0, fit_intercept=False,
                       score_func=l2_neg_loss, cv=5, local_alpha=True,
                       n_targets_batch=None, n_targets_batch_refit=None,
                       n_alphas_batch=None, conservative=False, Y_in_cpu=False,
                       warn=True):
    """Solve ridge regression with a grid search over alphas.

    Parameters
    ----------
    X : array of shape (n_samples, n_features)
        Input features.
    Y : array of shape (n_samples, n_targets)
        Target data.
    alphas : float or array of shape (n_alphas, )
        Range of ridge regularization parameter.
    fit_intercept : boolean
        Whether to fit an intercept.
        If False, X and Y must be zero-mean over samples.
    score_func : callable
        Function used to compute the score of predictions versus Y.
    cv : int or scikit-learn splitter
        Cross-validation splitter. If an int, KFold is used.
    local_alpha : bool
        If True, alphas are selected per target, else shared over all targets.
    n_targets_batch : int or None
        Size of the batch for over targets during cross-validation.
        Used for memory reasons. If None, uses all n_targets at once.
    n_targets_batch_refit : int or None
        Size of the batch for over targets during refit.
        Used for memory reasons. If None, uses all n_targets at once.
    n_alphas_batch : int or None
        Size of the batch for over alphas. Used for memory reasons.
        If None, uses all n_alphas at once.
    conservative : bool
        If True, when selecting the hyperparameter alpha, take the largest one
        that is less than one standard deviation away from the best.
        If False, take the best.
    Y_in_cpu : bool
        If True, keep the target values ``Y`` in CPU memory (slower).
    warn : bool
        If True, warn if the number of samples is smaller than the number of
        features.

    Returns
    -------
    best_alphas : array of shape (n_targets, )
        Selected best hyperparameter alphas.
    coefs : array of shape (n_samples, n_targets)
        Ridge coefficients refit on the entire dataset, using selected
        best hyperparameters alpha. Always stored on CPU memory.
    cv_scores : array of shape (n_targets, )
        Cross-validation scores averaged over splits, for the best alpha.
    intercept : array of shape (n_targets,)
        Intercept. Only returned when fit_intercept is True.
    """
    backend = get_backend()

    n_samples, n_features = X.shape
    if n_samples < n_features and warn:
        warnings.warn(
            "Solving ridge is slower than solving kernel ridge when n_samples "
            f"< n_features (here {n_samples} < {n_features}). "
            "Using a linear kernel in himalaya.kernel_ridge.KernelRidgeCV or "
            "himalaya.kernel_ridge.solve_kernel_ridge_cv_eigenvalues would be "
            "faster. Use warn=False to silence this warning.", UserWarning)

    n_iter = backend.ones_like(X, shape=(1, 1))
    fixed_params = dict(return_weights=True, progress_bar=False,
                        concentration=None, jitter_alphas=False,
                        random_state=None, n_iter=n_iter, warn=False)

    copied_params = dict(alphas=alphas, score_func=score_func, cv=cv,
                         local_alpha=local_alpha, fit_intercept=fit_intercept,
                         n_targets_batch=n_targets_batch,
                         n_targets_batch_refit=n_targets_batch_refit,
                         n_alphas_batch=n_alphas_batch,
                         conservative=conservative, Y_in_cpu=Y_in_cpu)

    tmp = solve_group_ridge_random_search([X], Y, **copied_params,
                                          **fixed_params)

    if fit_intercept:
        deltas, coefs, cv_scores, intercept = tmp
        best_alphas = backend.exp(-deltas[0])
        return best_alphas, coefs, cv_scores, intercept
    else:
        deltas, coefs, cv_scores = tmp
        best_alphas = backend.exp(-deltas[0])
        return best_alphas, coefs, cv_scores
