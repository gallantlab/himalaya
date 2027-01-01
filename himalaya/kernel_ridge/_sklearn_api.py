from abc import ABC, abstractmethod
import warnings

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, MultiOutputMixin
from sklearn.utils.validation import check_is_fitted

from ._solvers import KERNEL_RIDGE_SOLVERS
from ._solvers import WEIGHTED_KERNEL_RIDGE_SOLVERS
from ._hyper_gradient import MULTIPLE_KERNEL_RIDGE_SOLVERS
from ._nested_cv import KERNEL_RIDGE_NESTED_CV_SOLVERS
from ._nested_cv import MULTIPLE_KERNEL_RIDGE_NESTED_CV_SOLVERS
from ._nested_cv import _check_nested_cv_splits
from ._random_search import KERNEL_RIDGE_CV_SOLVERS
from ._kernels import pairwise_kernels
from ._kernels import PAIRWISE_KERNEL_FUNCTIONS
from ._predictions import predict_weighted_kernel_ridge
from ._predictions import predict_and_score_weighted_kernel_ridge
from ._predictions import primal_weights_weighted_kernel_ridge

from ..validation import check_array
from ..validation import check_cv
from ..validation import validate_data
from ..validation import issparse
from ..validation import _get_string_dtype
from ..backend import get_backend
from ..backend import force_cpu_backend
from ..scoring import r2_score
from ..scoring import r2_score_split


def _default_eigenvalues_solver_params(kernels, solver, solver_params):
    """Return default eigenvalues solver kwargs for indefinite sigmoid kernels."""
    # The sigmoid kernel is not positive semi-definite, so its negative
    # eigenvalues are real and not float32 errors. Keep them to match the
    # direct solution (K + alpha * I)^-1 @ Y unless overridden by the caller.
    if solver != "eigenvalues":
        return {}
    if solver_params is not None and "negative_eigenvalues" in solver_params:
        return {}
    has_sigmoid = (
        kernels == "sigmoid"
        or (isinstance(kernels, (list, tuple)) and "sigmoid" in kernels)
    )
    return {"negative_eigenvalues": "ignore"} if has_sigmoid else {}


class _BaseKernelRidge(ABC, MultiOutputMixin, RegressorMixin, BaseEstimator):
    """Base class for kernel ridge estimators"""

    ALL_KERNELS = PAIRWISE_KERNEL_FUNCTIONS

    @property
    @classmethod
    @abstractmethod
    def ALL_SOLVERS(cls):
        ...

    def _call_solver(self, **direct_params):
        """Helper function common to all classes, merging solver parameters."""

        # use self.solver_ if it exists, otherwise use self.solver
        solver = getattr(self, "solver_", self.solver)

        if solver not in self.ALL_SOLVERS:
            raise ValueError("Unknown solver=%r." % solver)

        function = self.ALL_SOLVERS[solver]
        solver_params = self.solver_params or {}

        # check duplicated parameters
        intersection = set(direct_params.keys()).intersection(
            set(solver_params.keys()))
        if intersection:
            raise ValueError(
                'Parameters %s should not be given in solver_params, since '
                'they are either fixed or have a direct parameter in %s.' %
                (intersection, self.__class__.__name__))

        return function(**direct_params, **solver_params)

    def _call_solver_with_overrides(self, solver_overrides=None, **direct_params):
        """Call solver with internal overrides without mutating solver_params."""
        solver = getattr(self, "solver_", self.solver)
        if solver not in self.ALL_SOLVERS:
            raise ValueError("Unknown solver=%r." % solver)
        function = self.ALL_SOLVERS[solver]
        user_solver_params = dict(self.solver_params or {})
        intersection = set(direct_params.keys()).intersection(
            set(user_solver_params.keys()))
        if intersection:
            raise ValueError(
                'Parameters %s should not be given in solver_params, since '
                'they are either fixed or have a direct parameter in %s.' %
                (intersection, self.__class__.__name__))
        call_solver_params = dict(user_solver_params)
        if solver_overrides:
            call_solver_params.update(solver_overrides)
        return function(**direct_params, **call_solver_params)

    def _more_tags(self):
        return {'requires_y': True}

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        return tags


class KernelRidge(_BaseKernelRidge):
    """Kernel ridge regression.

    Solve the kernel ridge regression::

        w* = argmin_w ||K @ w - Y||^2 + alpha (w.T @ K @ w)

    where K is a kernel computed on the input X.
    The default kernel is linear (K = X @ X.T).

    Parameters
    ----------
    alpha : float, or array of shape (n_targets, )
        L2 regularization parameter.

    kernel : str or callable, default="linear"
        Kernel mapping. Available kernels are: 'linear',
        'polynomial, 'poly', 'rbf', 'sigmoid', 'cosine', or 'precomputed'.
        Set to 'precomputed' in order to pass a precomputed kernel matrix to
        the estimator methods instead of samples.
        A callable should accept two arguments and the keyword arguments passed
        to this object as kernel_params, and should return a floating point
        number.

    kernel_params : dict or None
        Additional parameters for the kernel function.
        See more details in the docstring of the function:
        ``KernelRidge.ALL_KERNELS[kernel]``

    solver : str
        Algorithm used during the fit, "eigenvalues", "conjugate_gradient",
        "gradient_descent", or "auto".
        If "auto", use "eigenvalues" if ``alpha`` is a float, and
        "conjugate_gradient" is ``alpha`` is an array.

    solver_params : dict or None
        Additional parameters for the solver.
        See more details in the docstring of the function:
        ``KernelRidge.ALL_SOLVERS[solver]``

    fit_intercept : boolean
        Whether to fit an intercept.
        If False, X and Y must be zero-mean over samples.

    force_cpu : bool
        If True, computations will be performed on CPU, ignoring the
        current backend. If False, use the current backend.

    warn : bool
        If True, warn if the number of samples is larger than the number of
        features, and if the kernel is linear.

    Attributes
    ----------
    dual_coef_ : array of shape (n_samples) or (n_samples, n_targets)
        Representation of weight vectors in kernel space.

    intercept_ : float or array of shape (n_targets, )
        Intercept. Only present if fit_intercept is True.

    X_fit_ : array of shape (n_samples, n_features)
        Training data. If kernel == "precomputed" this is None.

    n_features_in_ : int
        Number of features (or number of samples if kernel == "precomputed")
        used during the fit.

    dtype_ : str
        Dtype of input data.

    Examples
    --------
    >>> from himalaya.kernel_ridge import KernelRidge
    >>> import numpy as np
    >>> n_samples, n_features, n_targets = 10, 5, 3
    >>> X = np.random.randn(n_samples, n_features)
    >>> Y = np.random.randn(n_samples, n_targets)
    >>> model = KernelRidge()
    >>> model.fit(X, Y)
    KernelRidge()
    """
    ALL_SOLVERS = KERNEL_RIDGE_SOLVERS

    def __init__(self, alpha=1, kernel="linear", kernel_params=None,
                 solver="auto", solver_params=None, fit_intercept=False,
                 force_cpu=False, warn=True):
        self.alpha = alpha
        self.kernel = kernel
        self.kernel_params = kernel_params
        self.solver = solver
        self.solver_params = solver_params
        self.fit_intercept = fit_intercept
        self.force_cpu = force_cpu
        self.warn = warn

    @force_cpu_backend
    def fit(self, X, y=None, sample_weight=None):
        """Fit the model.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data. If kernel == "precomputed" this is instead
            a precomputed kernel array of shape (n_samples, n_samples).

        y : array of shape (n_samples,) or (n_samples, n_targets)
            Target values.

        sample_weight : None, or array of shape (n_samples, )
            Individual weights for each sample, ignored if None is passed.

        Returns
        -------
        self : returns an instance of self.
        """
        backend = get_backend()
        accept_sparse = False if self.kernel == "precomputed" else ("csr",
                                                                    "csc")
        X = validate_data(self, X, reset=True, accept_sparse=accept_sparse, ndim=2)
        self.dtype_ = _get_string_dtype(X)
        y = check_array(y, dtype=self.dtype_, ndim=[1, 2])
        if X.shape[0] != y.shape[0]:
            raise ValueError("Inconsistent number of samples.")

        if sample_weight is not None:
            sample_weight = check_array(sample_weight, dtype=self.dtype_,
                                        ndim=1)
            if sample_weight.shape[0] != y.shape[0]:
                raise ValueError("Inconsistent number of samples.")

        n_samples, n_features = X.shape
        if n_samples > n_features and self.kernel == "linear" and self.warn:
            warnings.warn(
                "Solving linear kernel ridge is slower than solving ridge when"
                f" n_samples > n_features (here {n_samples} > {n_features}). "
                "Using himalaya.ridge.Ridge would be faster. Use warn=False to"
                " silence this warning.", UserWarning)

        K = self._get_kernel(X)

        self.X_fit_ = _to_cpu(X) if self.kernel != "precomputed" else None
        del X

        ravel = False
        if y.ndim == 1:
            y = y[:, None]
            ravel = True

        if sample_weight is not None:
            # We need to support sample_weight directly because K might be a
            # precomputed kernel.
            sample_weight = backend.asarray(sample_weight)
            sw = backend.sqrt(sample_weight)[:, None]
            y = y * sw
            K *= sw @ sw.T

        # select solver based on the presence of multiple alphas
        if self.solver == "auto":
            if backend.atleast_1d(self.alpha).shape[0] == 1:
                self.solver_ = "eigenvalues"
            else:
                self.solver_ = "conjugate_gradient"
        else:
            self.solver_ = self.solver

        # ------------------ call the solver
        extra_params = _default_eigenvalues_solver_params(
            self.kernel, self.solver_, self.solver_params)
        tmp = self._call_solver(K=K, Y=y, alpha=self.alpha,
                                fit_intercept=self.fit_intercept,
                                **extra_params)
        if self.fit_intercept:
            self.dual_coef_, self.intercept_ = tmp
        else:
            self.dual_coef_ = tmp

        # Apply sample weight scaling to dual coefficients (sklearn compatibility)
        if sample_weight is not None:
            # Ensure sw is on the same device as dual_coef_
            if not backend.is_in_gpu(self.dual_coef_):
                sw = backend.to_cpu(sw)
            self.dual_coef_ = self.dual_coef_ * sw

        if ravel:
            self.dual_coef_ = self.dual_coef_[:, 0]
            if self.fit_intercept:
                self.intercept_ = self.intercept_[0]

        return self

    @force_cpu_backend
    def predict(self, X):
        """Predict using the model.

        Parameters
        ----------
        X : array of shape (n_samples_test, n_features)
            Samples. If kernel == "precomputed" this is instead a precomputed
            kernel array of shape (n_samples_test, n_samples_train).

        Returns
        -------
        Y_hat : array of shape (n_samples,) or (n_samples, n_targets)
            Returns predicted values.
        """
        check_is_fitted(self)
        backend = get_backend()
        accept_sparse = False if self.kernel == "precomputed" else ("csr",
                                                                    "csc")
        X = validate_data(self, X, reset=False, dtype=self.dtype_,
                          accept_sparse=accept_sparse, ndim=2)

        K = self._get_kernel(X, self.X_fit_)
        del X

        Y_hat = backend.to_cpu(K) @ backend.to_cpu(self.dual_coef_)
        if self.fit_intercept:
            Y_hat += backend.to_cpu(self.intercept_)
        return Y_hat

    @force_cpu_backend
    def score(self, X, y):
        """Return the coefficient of determination R^2 of the prediction.

        Parameters
        ----------
        X : array of shape (n_samples_test, n_features)
            Samples. If kernel == "precomputed" this is instead a precomputed
            kernel array of shape (n_samples_test, n_samples_train).

        y : array-like of shape (n_samples,) or (n_samples, n_targets)
            True values for X.

        Returns
        -------
        score : array of shape (n_targets, )
            R^2 of self.predict(X) versus y.
        """
        y_pred = self.predict(X)
        y_true = check_array(y, dtype=self.dtype_, ndim=self.dual_coef_.ndim)

        if y_true.ndim == 1:
            return r2_score(y_true[:, None], y_pred[:, None])[0]
        else:
            return r2_score(y_true, y_pred)

    def _get_kernel(self, X, Y=None):
        backend = get_backend()
        kernel_params = self.kernel_params or {}
        if Y is not None and not issparse(X) and not issparse(Y):
            Y = backend.asarray_like(Y, ref=X)
        kernel = pairwise_kernels(X, Y, metric=self.kernel, **kernel_params)
        return backend.asarray(kernel)

    @property
    def _pairwise(self):
        return self.kernel == "precomputed"

    def get_primal_coef(self, X_fit=None):
        """Returns the primal coefficients, assuming the kernel is linear.

        When the kernel is linear, kernel ridge regression is equivalent to
        ridge rergession, and the ridge regression (primal) coefficients can be
        computed from the kernel ridge regression (dual) coefficients, using
        the training features X_fit.

        Parameters
        ----------
        X_fit : array of shape (n_samples_fit, n_features) or None
            Training features. Used only if self.kernel == "precomputed".
            If you used a Kernelizer, you can use the method `get_X_fit`.

        Returns
        -------
        primal_coef : array of shape (n_features, n_targets)
            Coefficient of the equivalent ridge regression. The coefficients
            are computed on CPU memory, since they can be large.
        """
        check_is_fitted(self)
        backend = get_backend()

        if self.kernel == "linear":
            X_fit_T = self.X_fit_.T
        elif self.kernel == "precomputed":
            if X_fit is None:
                raise ValueError(
                    "get_primal_coef requires the training features `X_fit`. "
                    "If you used a Kernelizer, you can use the method "
                    "`get_X_fit`.")
            X_fit_T = X_fit.T
        else:
            raise ValueError("The primal coefficients can only be computed "
                             "when using a linear kernel.")

        X_fit_T = backend.to_cpu(X_fit_T)
        dual_coef = backend.to_cpu(self.dual_coef_)
        return X_fit_T @ dual_coef


class KernelRidgeCV(KernelRidge):
    """Kernel ridge regression with efficient cross-validation over alpha.

    Parameters
    ----------
    alphas : array of shape (n_alphas, )
        List of L2 regularization parameter to try.

    kernel : str or callable, default="linear"
        Kernel mapping. Available kernels are: 'linear',
        'polynomial, 'poly', 'rbf', 'sigmoid', 'cosine', or 'precomputed'.
        Set to 'precomputed' in order to pass a precomputed kernel matrix to
        the estimator methods instead of samples.
        A callable should accept two arguments and the keyword arguments passed
        to this object as kernel_params, and should return a floating point
        number.

    kernel_params : dict or None
        Additional parameters for the kernel function.
        See more details in the docstring of the function:
        ``KernelRidgeCV.ALL_KERNELS[kernel]``

    solver : str in {'eigenvalues', 'svd'}
        Algorithm used during the fit. 'svd' is slower but more stable.

    solver_params : dict or None
        Additional parameters for the solver.
        See more details in the docstring of the function:
        ``KernelRidgeCV.ALL_SOLVERS[solver]``

    fit_intercept : boolean
        Whether to fit an intercept.
        If False, X and Y must be zero-mean over samples.

    cv : int or scikit-learn splitter
        Cross-validation splitter. If an int, KFold is used.

    Y_in_cpu : bool
        If True, keep the target values ``y`` in CPU memory (slower).

    force_cpu : bool
        If True, computations will be performed on CPU, ignoring the
        current backend. If False, use the current backend.

    warn : bool
        If True, warn if the number of samples is larger than the number of
        features, and if the kernel is linear.

    Attributes
    ----------
    dual_coef_ : array of shape (n_samples) or (n_samples, n_targets)
        Representation of weight vectors in kernel space.

    best_alphas_ : array of shape (n_targets, )
        Selected best hyperparameter alphas.

    cv_scores_ : array of shape (n_targets, )
        Cross-validation scores averaged over splits, for the best alpha.
        By default, the scores are computed with l2_neg_loss (in ]-inf, 0]).
        The scoring function can be changed with solver_params["score_func"].

    X_fit_ : array of shape (n_samples, n_features)
        Training data. If kernel == "precomputed" this is None.

    n_features_in_ : int
        Number of features (or number of samples if kernel == "precomputed")
        used during the fit.

    Examples
    --------
    >>> from himalaya.ridge import KernelRidgeCV
    >>> import numpy as np
    >>> n_samples, n_features, n_targets = 10, 5, 3
    >>> X = np.random.randn(n_samples, n_features)
    >>> Y = np.random.randn(n_samples, n_targets)
    >>> clf = KernelRidgeCV()
    >>> clf.fit(X, Y)
    KernelRidgeCV()
    """
    ALL_SOLVERS = KERNEL_RIDGE_CV_SOLVERS

    def __init__(self, alphas=[0.1, 1], kernel="linear", kernel_params=None,
                 solver="eigenvalues", solver_params=None, fit_intercept=False,
                 cv=5, Y_in_cpu=False, force_cpu=False, warn=True):
        self.alphas = alphas
        self.kernel = kernel
        self.kernel_params = kernel_params
        self.solver = solver
        self.solver_params = solver_params
        self.fit_intercept = fit_intercept
        self.cv = cv
        self.Y_in_cpu = Y_in_cpu
        self.force_cpu = force_cpu
        self.warn = warn

    @force_cpu_backend
    def fit(self, X, y=None, sample_weight=None):
        """Fit kernel ridge regression model

        Parameters
        ----------
        X : array of shape (n_samples, n_features).
            Training data. If kernel == "precomputed" this is instead
            a precomputed kernel array of shape (n_samples, n_samples).

        y : array of shape (n_samples,) or (n_samples, n_targets)
            Target values.

        sample_weight : None, or array of shape (n_samples, )
            Individual weights for each sample, ignored if None is passed.

        Returns
        -------
        self : returns an instance of self.
        """
        backend = get_backend()
        X = validate_data(self, X, reset=True, accept_sparse=("csr", "csc"), ndim=2)
        self.dtype_ = _get_string_dtype(X)
        device = "cpu" if self.Y_in_cpu else None
        y = check_array(y, dtype=self.dtype_, ndim=[1, 2], device=device)
        if X.shape[0] != y.shape[0]:
            raise ValueError("Inconsistent number of samples.")

        if sample_weight is not None:
            sample_weight = check_array(sample_weight, dtype=self.dtype_,
                                        ndim=1)
            if sample_weight.shape[0] != y.shape[0]:
                raise ValueError("Inconsistent number of samples.")

        alphas = check_array(self.alphas, dtype=self.dtype_, ndim=1)

        n_samples, n_features = X.shape
        if n_samples > n_features and self.kernel == "linear" and self.warn:
            warnings.warn(
                "Solving linear kernel ridge is slower than solving ridge when"
                f" n_samples > n_features (here {n_samples} > {n_features}). "
                "Using himalaya.ridge.RidgeCV would be faster. "
                "Use warn=False to silence this warning.", UserWarning)

        K = self._get_kernel(X)

        self.X_fit_ = _to_cpu(X) if self.kernel != "precomputed" else None
        del X

        ravel = False
        if y.ndim == 1:
            y = y[:, None]
            ravel = True

        if sample_weight is not None:
            # We need to support sample_weight directly because K might be a
            # pre-computed kernel.
            sample_weight = backend.asarray(sample_weight)
            sw = backend.sqrt(sample_weight)[:, None]
            y = y * backend.to_cpu(sw) if self.Y_in_cpu else y * sw
            K *= sw @ sw.T

        cv = check_cv(self.cv, y)

        # ------------------ call the solver
        tmp = self._call_solver(K=K, Y=y, cv=cv, alphas=alphas,
                                Y_in_cpu=self.Y_in_cpu,
                                fit_intercept=self.fit_intercept)
        if self.fit_intercept:
            self.best_alphas_, self.dual_coef_, self.cv_scores_ = tmp[:3]
            self.intercept_, = tmp[3:]
        else:
            self.best_alphas_, self.dual_coef_, self.cv_scores_ = tmp
        self.cv_scores_ = self.cv_scores_[0]

        if ravel:
            self.dual_coef_ = self.dual_coef_[:, 0]
            if self.fit_intercept:
                self.intercept_ = self.intercept_[0]

        return self

    def _more_tags(self):
        return {
            '_xfail_checks': {
                'check_sample_weights_invariance':
                'zero sample_weight is not equivalent to removing samples, '
                'because of the cross-validation splits.',
            }
        }

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # Note: _xfail_checks is excluded as it's deprecated in sklearn 1.6+
        return tags


###############################################################################
###############################################################################
###############################################################################
###############################################################################


class _BaseWeightedKernelRidge(_BaseKernelRidge):
    """Private class for shared implementations.
    """

    @force_cpu_backend
    def predict(self, X, split=False):
        """Predict using the model.

        Parameters
        ----------
        X : array of shape (n_samples_test, n_features)
            Samples. If kernels == "precomputed" this is instead a precomputed
            kernel array of shape (n_kernels, n_samples_test, n_samples_train).

        split : bool
            If True, the prediction is split on each kernel, and this method
            returns an array with one extra dimension (first dimension).
            The sum over this extra dimension corresponds to split=False.

        Returns
        -------
        Y_hat : array of shape (n_samples,) or (n_samples, n_targets)
            Returns predicted values.
            If parameter split is True, the array is of shape
            (n_kernels, n_samples,) or (n_kernels, n_samples, n_targets).
        """
        check_is_fitted(self)

        ndim = 3 if self.kernels == "precomputed" else 2
        accept_sparse = False if self.kernels == "precomputed" else ("csr",
                                                                     "csc")
        X = validate_data(self, X, reset=False, dtype=self.dtype_, 
                         accept_sparse=accept_sparse, ndim=ndim)

        Ks = self._get_kernels(X, self.X_fit_)
        del X

        if (self.solver_params is not None
                and "n_targets_batch" in self.solver_params):
            n_targets_batch = self.solver_params["n_targets_batch"]
        else:
            n_targets_batch = None

        if getattr(self, "fit_intercept", False):
            intercept = self.intercept_
        else:
            intercept = None
            

        if self.dual_coef_.ndim == 1:
            Y_hat = predict_weighted_kernel_ridge(
                Ks=Ks, dual_weights=self.dual_coef_[:, None],
                deltas=self.deltas_[:, None], split=split,
                n_targets_batch=n_targets_batch, intercept=intercept)[..., 0]
        else:
            Y_hat = predict_weighted_kernel_ridge(
                Ks=Ks, dual_weights=self.dual_coef_, deltas=self.deltas_,
                split=split, n_targets_batch=n_targets_batch,
                intercept=intercept)

        return Y_hat

    @force_cpu_backend
    def score(self, X, y, split=False):
        """Return the coefficient of determination R^2 of the prediction.

        Parameters
        ----------
        X : array of shape (n_samples_test, n_features)
            Samples. If kernels == "precomputed" this is instead a precomputed
            kernel array of shape (n_kernels, n_samples_test, n_samples_train).

        y : array-like of shape (n_samples,) or (n_samples, n_targets)
            True values for X.

        split : bool
            If True, the prediction is split on each kernel, and the R2 score
            is decomposed over sub-predictions, adding an extra dimension
            in the first axis. The sum over this extra dimension corresponds to
            split=False.

        Returns
        -------
        score : array of shape (n_targets, ) or (n_kernels, n_targets)
            R^2 of self.predict(X) versus y.
            If parameter split is True, the array is of shape
            (n_kernels, n_targets).
        """
        check_is_fitted(self)

        ndim = 3 if self.kernels == "precomputed" else 2
        accept_sparse = False if self.kernels == "precomputed" else ("csr",
                                                                     "csc")
        X = validate_data(self, X, reset=False, dtype=self.dtype_, 
                         accept_sparse=accept_sparse, ndim=ndim)
        y = check_array(y, dtype=self.dtype_, ndim=self.dual_coef_.ndim)

        Ks = self._get_kernels(X, self.X_fit_)
        del X

        if (self.solver_params is not None
                and "n_targets_batch" in self.solver_params):
            n_targets_batch = self.solver_params["n_targets_batch"]
        else:
            n_targets_batch = None

        score_func = r2_score_split if split else r2_score
        if getattr(self, "fit_intercept", False):
            intercept = self.intercept_
        else:
            intercept = None

        if self.dual_coef_.ndim == 1:
            score = predict_and_score_weighted_kernel_ridge(
                Ks=Ks, dual_weights=self.dual_coef_[:, None],
                deltas=self.deltas_[:, None], Y=y[:, None], split=split,
                score_func=score_func, intercept=intercept,
                n_targets_batch=n_targets_batch)[..., 0]
        else:
            score = predict_and_score_weighted_kernel_ridge(
                Ks=Ks, dual_weights=self.dual_coef_, deltas=self.deltas_, Y=y,
                split=split, score_func=score_func, intercept=intercept,
                n_targets_batch=n_targets_batch)
        return score

    def _get_kernels(self, X, Y=None):
        backend = get_backend()
        if isinstance(self.kernels, str) and self.kernels == "precomputed":
            kernels = backend.asarray(X)

        elif not isinstance(self.kernels, (list, tuple)):
            raise ValueError("Parameter 'kernels' has to be a list or a tuple "
                             "of kernel parameters. Got %r instead." %
                             (self.kernels, ))
        else:
            n_kernels = len(self.kernels)
            kernels_params = self.kernels_params or [{}] * n_kernels

            if Y is not None and not issparse(X) and not issparse(Y):
                Y = backend.asarray_like(Y, ref=X)

            kernels = []
            for metric, params in zip(self.kernels, kernels_params):
                kernel = pairwise_kernels(X, Y, metric=metric, **params)
                kernels.append(kernel)
            kernels = backend.stack(kernels)

        return kernels

    @force_cpu_backend
    def get_primal_coef(self, Xs_fit):
        """Returns the primal coefficients, assuming all kernels are linear.

        When all kernels are linear, weighted kernel ridge regression is
        equivalent to weighted ridge rergession, and the ridge regression
        (primal) coefficients can be computed from the kernel ridge regression
        (dual) coefficients, using the training features Xs_fit.

        This currently only works when self.kernels == "precomputed".

        Parameters
        ----------
        Xs_fit : list of array of shape (n_samples_fit, n_features)
            Training features. If you used a ColumnKernelizer, you can use the
            method `get_X_fit` to get this list of arrays.

        Returns
        -------
        primal_coef : list of array of shape (n_features, n_targets)
            Coefficient of the equivalent ridge regression. The coefficients
            are computed on CPU memory, since they can be large.
        """
        check_is_fitted(self)

        if self.kernels == "precomputed":
            if Xs_fit is None:
                raise ValueError(
                    "get_primal_coef requires the training features `Xs_fit`. "
                    "If you used a ColumnKernelizer, you can use the method "
                    "`get_X_fit`.")
            primal_coef = primal_weights_weighted_kernel_ridge(
                self.dual_coef_, self.deltas_, Xs_fit)
        else:
            raise ValueError("The primal coefficients can only be computed "
                             "when using precomputed kernels.")

        return primal_coef


class MultipleKernelRidgeCV(_BaseWeightedKernelRidge):
    """Multiple-kernel ridge regression with cross-validation.

    Solve the kernel ridge regression::

        w* = argmin_w ||K @ w - Y||^2 + (w.T @ K @ w)

    where the kernel K is a weighted sum of multiple kernels Ks::

        K = sum_i exp(deltas[i]) Ks[i]

    The solver optimizes the log kernel weight ``deltas`` over
    cross-validation, using random search (``solver="random_search"``), or
    hyperparameter gradient descent (``solver="hyper_gradient"``).

    Parameters
    ----------
    kernels : list of (str or callable), default=["linear", "polynomial"]
        List of kernel mapping. Available kernels are: 'linear',
        'polynomial, 'poly', 'rbf', 'sigmoid', 'cosine'.
        Set to 'precomputed' in order to pass a precomputed kernel matrix to
        the estimator methods instead of samples.
        A callable should accept two arguments and the keyword arguments passed
        to this object as kernel_params, and should return a floating point
        number.

    kernels_params : list of dict, or None
        Additional parameters for the kernel functions.
        See more details in the docstring of the function:
        ``MultipleKernelRidgeCV.ALL_KERNELS[kernel]``

    solver : str
        Algorithm used during the fit, "random_search", or "hyper_gradient".

    solver_params : dict or None
        Additional parameters for the solver.
        See more details in the docstring of the function:
        ``MultipleKernelRidgeCV.ALL_SOLVERS[solver]``

    fit_intercept : boolean
        Whether to fit an intercept.
        If False, X and Y must be zero-mean over samples.

    cv : int or scikit-learn splitter
        Cross-validation splitter. If an int, KFold is used.

    random_state : int, or None
        Random generator seed. Use an int for deterministic search.

    Y_in_cpu : bool
        If True, keep the target values ``y`` in CPU memory (slower).

    force_cpu : bool
        If True, computations will be performed on CPU, ignoring the
        current backend. If False, use the current backend.

    Attributes
    ----------
    dual_coef_ : array of shape (n_samples) or (n_samples, n_targets)
        Representation of weight vectors in kernel space.

    intercept_ : float or array of shape (n_targets, )
        Intercept. Only present if fit_intercept is True.

    deltas_ : array of shape (n_kernels, n_targets)
        Log of kernel weights.

    cv_scores_ : array of shape (n_iter, n_targets)
        Cross-validation scores, averaged over splits.
        By default, the scores are computed with l2_neg_loss (in ]-inf, 0]).
        The scoring function can be changed with solver_params["score_func"].

    X_fit_ : array of shape (n_samples, n_features)
        Training data. If ``kernels == "precomputed"`` this is None.

    n_features_in_ : int
        Number of features (or number of samples if
        ``kernels == "precomputed"``) used during the fit.

    dtype_ : str
        Dtype of input data.

    best_alphas_ : array of shape (n_targets, )
        Equal to ``1. / exp(self.deltas_).sum(0)``. For the "random_search"
        solver, it corresponds to the best hyperparameter alphas, assuming that
        each kernel weight vector sums to one (in particular, it is the case
        when ``solver_params['n_iter']`` is an integer).

    Examples
    --------
    >>> from himalaya.kernel_ridge import MultipleKernelRidgeCV
    >>> from himalaya.kernel_ridge import ColumnKernelizer
    >>> from himalaya.kernel_ridge import Kernelizer
    >>> from sklearn.pipeline import make_pipeline

    >>> # create a dataset
    >>> import numpy as np
    >>> n_samples, n_features, n_targets = 10, 5, 3
    >>> X = np.random.randn(n_samples, n_features)
    >>> Y = np.random.randn(n_samples, n_targets)

    >>> # Kernelize separately the first three columns and the last two
    >>> # columns, creating two kernels of shape (n_samples, n_samples).
    >>> ck = ColumnKernelizer(
    ...     [("kernel_1", Kernelizer(kernel="linear"), [0, 1, 2]),
    ...      ("kernel_2", Kernelizer(kernel="polynomial"), slice(3, 5))])

    >>> # A model with precomputed kernels, as output by ColumnKernelizer
    >>> model = MultipleKernelRidgeCV(kernels="precomputed")
    >>> pipe = make_pipeline(ck, model)
    >>> _ = pipe.fit(X, Y)
    """
    ALL_SOLVERS = MULTIPLE_KERNEL_RIDGE_SOLVERS

    def __init__(self, kernels=["linear", "polynomial"], kernels_params=None,
                 solver="random_search", solver_params=None,
                 fit_intercept=False, cv=5, random_state=None, Y_in_cpu=False,
                 force_cpu=False):
        self.kernels = kernels
        self.kernels_params = kernels_params
        self.solver = solver
        self.solver_params = solver_params
        self.fit_intercept = fit_intercept
        self.cv = cv
        self.random_state = random_state
        self.Y_in_cpu = Y_in_cpu
        self.force_cpu = force_cpu

    @force_cpu_backend
    def fit(self, X, y=None, sample_weight=None):
        """Fit the model.

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data. If kernels == "precomputed" this is instead
            a precomputed kernel array of shape
            (n_kernels, n_samples, n_samples).

        y : array of shape (n_samples,) or (n_samples, n_targets)
            Target values.

        sample_weight : None, or array of shape (n_samples, )
            Individual weights for each sample, ignored if None is passed.

        Returns
        -------
        self : returns an instance of self.
        """
        backend = get_backend()

        ndim = 3 if self.kernels == "precomputed" else 2
        accept_sparse = False if self.kernels == "precomputed" else ("csr",
                                                                     "csc")
        X = validate_data(self, X, reset=True, accept_sparse=accept_sparse, ndim=ndim)
        self.dtype_ = _get_string_dtype(X)
        device = "cpu" if self.Y_in_cpu else None
        y = check_array(y, dtype=self.dtype_, ndim=[1, 2], device=device)

        n_samples = X.shape[1] if self.kernels == "precomputed" else X.shape[0]
        if n_samples != y.shape[0]:
            raise ValueError("Inconsistent number of samples.")

        if sample_weight is not None:
            sample_weight = check_array(sample_weight, dtype=self.dtype_,
                                        ndim=1)
            if sample_weight.shape[0] != y.shape[0]:
                raise ValueError("Inconsistent number of samples.")

        Ks = self._get_kernels(X)

        self.X_fit_ = _to_cpu(X) if self.kernels != "precomputed" else None
        del X

        ravel = False
        if y.ndim == 1:
            y = y[:, None]
            ravel = True

        if sample_weight is not None:
            # We need to support sample_weight directly because K might be a
            # precomputed kernel.
            sample_weight = backend.asarray(sample_weight)
            sw = backend.sqrt(sample_weight)[:, None]
            y = y * backend.to_cpu(sw) if self.Y_in_cpu else y * sw
            Ks *= (sw @ sw.T)[None]

        cv = check_cv(self.cv, y)

        # ------------------ call the solver
        tmp = self._call_solver(Ks=Ks, Y=y, cv=cv, return_weights="dual",
                                Xs=None, random_state=self.random_state,
                                fit_intercept=self.fit_intercept,
                                Y_in_cpu=self.Y_in_cpu)

        # ------------------ store results
        self.deltas_, self.dual_coef_, self.cv_scores_ = tmp[:3]
        tmp = list(tmp[3:])

        if (self.solver_params is not None
                and self.solver_params.get("return_alphas", False)):
            self.best_alphas_ = tmp.pop(0)
        elif self.solver == "random_search":
            self.best_alphas_ = 1. / backend.exp(self.deltas_).sum(0)
        else:
            self.best_alphas_ = None

        if self.fit_intercept:
            self.intercept_ = tmp.pop(0)

        if ravel:
            self.dual_coef_ = self.dual_coef_[:, 0]
            self.deltas_ = self.deltas_[:, 0]

        return self

    def _more_tags(self):
        return {
            '_xfail_checks': {
                'check_sample_weights_invariance':
                'zero sample_weight is not equivalent to removing samples, '
                'because of the cross-validation splits.',
            }
        }

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        # Note: _xfail_checks is excluded as it's deprecated in sklearn 1.6+
        return tags


class WeightedKernelRidge(_BaseWeightedKernelRidge):
    """Weighted kernel ridge regression.

    Solve the kernel ridge regression::

        w* = argmin_w ||K @ w - Y||^2 + alpha (w.T @ K @ w)

    where the kernel K is a weighted sum of multiple kernels::

        K = sum_i exp(deltas[i]) Ks[i]

    Contrarily to ``MultipleKernelRidgeCV``, this model does not optimize the
    log kernel-weights ``deltas``. However, it is not equivalent to
    ``KernelRidge``, since the log kernel-weights ``deltas`` can be different
    for each target, therefore the kernel sum is not precomputed.

    Parameters
    ----------
    alpha : float, or array of shape (n_targets, )
        L2 regularization parameter. This parameter is partly redundant with
        ``deltas``, because the effective kernel weights are::
        ``exp(deltas)/alpha``. If refitting a model with fixed hyperparameters
        learned with MultipleKernelRidgeCV, this parameter must be set to 1,
        and the deltas must be set to MultipleKernelRidgeCV().deltas_.

    deltas : array of shape (n_kernels, ) or (n_kernels, n_targets)
        Log of kernel weights. Default to "zeros", an array of shape
        (n_kernels, ) filled with zeros.

    kernels : list of (str or callable), default=["linear", "polynomial"]
        List of kernel mapping. Available kernels are: 'linear', 'polynomial,
        'poly', 'rbf', 'sigmoid', 'cosine'. Set to 'precomputed' in order to
        pass a precomputed kernel matrix to the estimator methods instead of
        samples. A callable should accept two arguments and the keyword
        arguments passed to this object as kernel_params, and should return a
        floating point number.

    kernels_params : list of dict, or None
        Additional parameters for the kernel functions. See more details in the
        docstring of the function: ``WeightedKernelRidge.ALL_KERNELS[kernel]``

    solver : str
        Algorithm used during the fit, "eigenvalues", "conjugate_gradient",
        or "gradient_descent". The "eigenvalues" solver groups targets with
        proportional kernel weights ``exp(deltas)`` and solves each group
        directly via Cholesky factorization or eigendecomposition, which is
        much faster when many targets share kernel weight ratios (e.g. when
        refitting from ``MultipleKernelRidgeCV(solver="random_search")``).

    solver_params : dict or None
        Additional parameters for the solver. See more details in the docstring
        of the function: ``WeightedKernelRidge.ALL_SOLVERS[solver]``

    random_state : int, or None
        Random generator seed. Use an int for deterministic search.

    force_cpu : bool
        If True, computations will be performed on CPU, ignoring the current
        backend. If False, use the current backend.

    Attributes
    ----------
    dual_coef_ : array of shape (n_samples) or (n_samples, n_targets)
        Representation of weight vectors in kernel space.

    deltas_ : array of shape (n_kernels, n_targets) or (n_kernels, )
        Log of kernel weights.

    X_fit_ : array of shape (n_samples, n_features)
        Training data. If kernels == "precomputed" this is None.

    n_features_in_ : int
        Number of features (or number of samples if kernels == "precomputed")
        used during the fit.

    dtype_ : str
        Dtype of input data.

    Examples
    --------
    >>> from himalaya.kernel_ridge import WeightedKernelRidge
    >>> from himalaya.kernel_ridge import ColumnKernelizer
    >>> from himalaya.kernel_ridge import Kernelizer
    >>> from sklearn.pipeline import make_pipeline

    >>> # create a dataset
    >>> import numpy as np
    >>> n_samples, n_features, n_targets = 10, 5, 3
    >>> X = np.random.randn(n_samples, n_features)
    >>> Y = np.random.randn(n_samples, n_targets)

    >>> # Kernelize separately the first three columns and the last two
    >>> # columns, creating two kernels of shape (n_samples, n_samples).
    >>> ck = ColumnKernelizer(
    ...     [("kernel_1", Kernelizer(kernel="linear"), [0, 1, 2]),
    ...      ("kernel_2", Kernelizer(kernel="polynomial"), slice(3, 5))])

    >>> # A model with precomputed kernels, as output by ColumnKernelizer
    >>> model = WeightedKernelRidge(kernels="precomputed")
    >>> pipe = make_pipeline(ck, model)
    >>> pipe.fit(X, Y)
    """
    ALL_SOLVERS = WEIGHTED_KERNEL_RIDGE_SOLVERS

    def __init__(self, alpha=1., deltas="zeros",
                 kernels=["linear", "polynomial"], kernels_params=None,
                 solver="conjugate_gradient", solver_params=None,
                 random_state=None, force_cpu=False):
        self.alpha = alpha
        self.deltas = deltas
        self.kernels = kernels
        self.kernels_params = kernels_params
        self.solver = solver
        self.solver_params = solver_params
        self.random_state = random_state
        self.force_cpu = force_cpu

    @force_cpu_backend
    def fit(self, X, y=None, sample_weight=None):
        """Fit kernel ridge regression model

        Parameters
        ----------
        X : array of shape (n_samples, n_features)
            Training data. If kernels == "precomputed" this is instead
            a precomputed kernel array of shape
            (n_kernels, n_samples, n_samples).

        y : array of shape (n_samples,) or (n_samples, n_targets)
            Target values.

        sample_weight : None, or array of shape (n_samples, )
            Individual weights for each sample, ignored if None is passed.

        Returns
        -------
        self : returns an instance of self.
        """
        backend = get_backend()

        ndim = 3 if self.kernels == "precomputed" else 2
        accept_sparse = False if self.kernels == "precomputed" else ("csr",
                                                                     "csc")
        X = validate_data(self, X, reset=True, accept_sparse=accept_sparse, ndim=ndim)
        self.dtype_ = _get_string_dtype(X)
        y = check_array(y, dtype=self.dtype_, ndim=[1, 2])

        n_samples = X.shape[1] if self.kernels == "precomputed" else X.shape[0]
        if n_samples != y.shape[0]:
            raise ValueError("Inconsistent number of samples.")

        if sample_weight is not None:
            sample_weight = check_array(sample_weight, dtype=self.dtype_,
                                        ndim=1)
            if sample_weight.shape[0] != y.shape[0]:
                raise ValueError("Inconsistent number of samples.")

        Ks = self._get_kernels(X)

        self.X_fit_ = _to_cpu(X) if self.kernels != "precomputed" else None
        del X

        ravel = False
        if y.ndim == 1:
            y = y[:, None]
            ravel = True

        if sample_weight is not None:
            # We need to support sample_weight directly because K might be a
            # precomputed kernel.
            sample_weight = backend.asarray(sample_weight)
            sw = backend.sqrt(sample_weight)[:, None]
            y = y * sw
            Ks = Ks * (sw @ sw.T)[None]

        n_kernels = Ks.shape[0]
        if isinstance(self.deltas, str) and self.deltas == "zeros":
            self.deltas_ = backend.zeros_like(Ks, shape=(n_kernels, 1))
        else:
            self.deltas_ = check_array(
                self.deltas, ndim=[1, 2], force_all_finite=False)
            if backend.any(
                    backend.isnan(self.deltas_)
                    | ((self.deltas_ > 0) & backend.isinf(self.deltas_))):
                raise ValueError(
                    "Input deltas contains NaN or positive infinity.")
            if self.deltas_.shape[0] != n_kernels:
                raise ValueError("Inconsistent number of kernels.")
            if (self.deltas_.ndim == 2 and y.ndim == 2
                    and self.deltas_.shape[1] != y.shape[1]):
                raise ValueError("Inconsistent number of targets.")
            if self.deltas_.ndim == 1:
                self.deltas_ = self.deltas_[:, None]

        # ------------------ call the solver
        extra_params = _default_eigenvalues_solver_params(
            self.kernels, self.solver, self.solver_params)
        self.dual_coef_ = self._call_solver(Ks=Ks, Y=y, alpha=self.alpha,
                                            deltas=self.deltas_,
                                            random_state=self.random_state,
                                            **extra_params)

        # Apply sample weight scaling to dual coefficients (sklearn compatibility)
        if sample_weight is not None:
            # Ensure sw is on the same device as dual_coef_
            if not backend.is_in_gpu(self.dual_coef_):
                sw = backend.to_cpu(sw)
            self.dual_coef_ = self.dual_coef_ * sw

        if ravel or self.deltas_.shape[1] != self.dual_coef_.shape[1]:
            self.deltas_ = self.deltas_[:, 0]
        if ravel:
            self.dual_coef_ = self.dual_coef_[:, 0]

        return self


class KernelRidgeNestedCV(KernelRidge):
    """Kernel ridge regression with closed-form nested cross-validation.

    Evaluates nested leave-one-fold-out cross-validation over ``alphas`` in
    closed form using symmetric fold-pair sharing [1]_ and the block-Woodbury
    residual identity [2]_, requiring a single kernel decomposition across all
    outer and inner folds instead of ``n_splits * (n_splits - 1)`` inner
    decompositions.

    Parameters
    ----------
    alphas : array of shape (n_alphas, ), default=(0.1, 1.0)
        List of L2 regularization parameters to try.

    kernel : str or callable, default="linear"
        Kernel mapping. Available kernels are: 'linear', 'polynomial', 'poly',
        'rbf', 'sigmoid', 'cosine', or 'precomputed'.

    kernel_params : dict or None, default=None
        Additional parameters for the kernel function.

    solver : str in {'eigenvalues', 'svd'}, default="eigenvalues"
        Algorithm used during the fit. 'svd' is slower but more stable.

    solver_params : dict or None, default=None
        Additional parameters for the solver. See more details in the
        docstring of ``KernelRidgeNestedCV.ALL_SOLVERS[solver]``.

    fit_intercept : bool, default=False
        Whether to fit an intercept on each training split.

    cv : int or scikit-learn splitter, default=5
        Cross-validation splitter defining ``n_splits >= 3`` non-overlapping
        outer folds (also reused as inner leave-one-fold-out folds).

    Y_in_cpu : bool, default=False
        If True, keep the target values ``y`` in CPU memory (slower).

    force_cpu : bool, default=False
        If True, computations will be performed on CPU, ignoring the
        current backend.

    warn : bool, default=True
        If True, warn if ``n_samples > n_features`` with a linear kernel.

    Attributes
    ----------
    best_alphas_ : array of shape (n_splits, n_targets) or (n_splits, )
        Selected regularization parameter ``alpha`` per outer fold.

    test_scores_ : array of shape (n_splits, n_targets) or (n_splits, )
        Outer test scores per outer fold.

    cv_scores_ : array of shape (n_splits, n_targets) or (n_splits, )
        Best inner cross-validation score per outer fold (on CPU memory).

    oof_predictions_ : array of shape (n_samples, n_targets), (n_samples, ), \
            or None
        Out-of-fold outer test predictions across all samples (unless disabled
        via ``solver_params={'return_predictions': False}``).

    dual_coef_ : array of shape (n_splits, n_samples, n_targets) or \
            (n_splits, n_samples)
        Outer-fold dual coefficients on CPU memory. Only present if
        ``solver_params={'return_weights': True}``.

    intercept_ : array of shape (n_splits, n_targets) or (n_splits, )
        Outer-fold intercepts on CPU memory. Only present if
        ``fit_intercept=True``.

    X_fit_ : array of shape (n_samples, n_features) or None
        Training data, or None if ``kernel == "precomputed"``.

    n_features_in_ : int
        Number of features (or samples if ``kernel == "precomputed"``).

    n_splits_ : int
        Number of outer cross-validation splits.

    dtype_ : str
        Dtype of input data.

    References
    ----------
    .. [1] Schuler, A., & Hines, O. J. (2026). Faster nested cross-validation.
       arXiv. https://doi.org/10.48550/arXiv.2612.41602

    .. [2] Cao, S., & Stringer, A. (2026). Fast computation of nested
       cross-validation for penalized regression. arXiv.
       https://doi.org/10.48550/arXiv.2609.04126

    Examples
    --------
    >>> from himalaya.kernel_ridge import KernelRidgeNestedCV
    >>> import numpy as np
    >>> X = np.random.randn(30, 10)
    >>> Y = np.random.randn(30, 3)
    >>> model = KernelRidgeNestedCV(alphas=[0.1, 1.0, 10.0], cv=5)
    >>> model.fit(X, Y)
    KernelRidgeNestedCV(alphas=[0.1, 1.0, 10.0])
    """
    ALL_SOLVERS = KERNEL_RIDGE_NESTED_CV_SOLVERS

    def __init__(self, alphas=(0.1, 1.0), kernel="linear", kernel_params=None,
                 solver="eigenvalues", solver_params=None, fit_intercept=False,
                 cv=5, Y_in_cpu=False, force_cpu=False, warn=True):
        self.alphas = alphas
        self.kernel = kernel
        self.kernel_params = kernel_params
        self.solver = solver
        self.solver_params = solver_params
        self.fit_intercept = fit_intercept
        self.cv = cv
        self.Y_in_cpu = Y_in_cpu
        self.force_cpu = force_cpu
        self.warn = warn

    @force_cpu_backend
    def fit(self, X, y=None, sample_weight=None, groups=None):
        """Fit nested cross-validated kernel ridge regression model.

        Parameters
        ----------
        X : array of shape (n_samples, n_features) or (n_samples, n_samples)
            Input features, or precomputed kernel if ``kernel="precomputed"``.

        y : array of shape (n_samples, ) or (n_samples, n_targets)
            Target values.

        sample_weight : array of shape (n_samples, ) or None, default=None
            Individual weights for each sample. As in ``KernelRidge``,
            ``sample_weight`` scales the kernel and targets before fitting, so
            when ``fit_intercept=True`` the intercept is fitted unweighted on
            the scaled problem (normalize ``sample_weight`` to unit mean if
            weights have non-unit scale).

        groups : array-like of shape (n_samples, ) or None, default=None
            Group/run labels passed to ``cv.split`` when not None.

        Returns
        -------
        self : returns an instance of self.
        """
        backend = get_backend()
        accept_sparse = (
            False if self.kernel == "precomputed" else ("csr", "csc")
        )
        X = validate_data(
            self, X, reset=True, accept_sparse=accept_sparse, ndim=2)
        self.dtype_ = _get_string_dtype(X)
        device = "cpu" if self.Y_in_cpu else None
        y = check_array(y, dtype=self.dtype_, ndim=[1, 2], device=device)
        if X.shape[0] != y.shape[0]:
            raise ValueError("Inconsistent number of samples.")

        if sample_weight is not None:
            sample_weight = check_array(
                sample_weight, dtype=self.dtype_, ndim=1)
            if sample_weight.shape[0] != y.shape[0]:
                raise ValueError("Inconsistent number of samples.")

        alphas = check_array(self.alphas, dtype=self.dtype_, ndim=1)

        n_samples, n_features = X.shape
        if n_samples > n_features and self.kernel == "linear" and self.warn:
            warnings.warn(
                "Solving linear kernel ridge is slower than solving ridge when"
                f" n_samples > n_features (here {n_samples} > {n_features}). "
                "Use warn=False to silence this warning.", UserWarning)

        K = self._get_kernel(X)
        self.X_fit_ = _to_cpu(X) if self.kernel != "precomputed" else None
        del X

        ravel = False
        if y.ndim == 1:
            y = y[:, None]
            ravel = True

        y_raw = y
        sw = None
        has_zero_sw = False
        zero_mask_np = None
        zero_pos_map = None
        K_zero_cpu = None
        if sample_weight is not None:
            sample_weight = backend.asarray(sample_weight)
            has_zero_sw = bool(backend.any(sample_weight == 0))
            if has_zero_sw:
                zero_mask_np = np.asarray(
                    backend.to_numpy(sample_weight == 0), dtype=bool)
                zero_idx_np = np.flatnonzero(zero_mask_np)
                zero_pos_map = np.full(n_samples, -1, dtype=np.int64)
                zero_pos_map[zero_idx_np] = np.arange(len(zero_idx_np))
                zero_idx_dev = backend.to_gpu(
                    zero_idx_np, device=getattr(K, "device", None))
                K_zero_cpu = backend.to_cpu(K[zero_idx_dev])
            sw = backend.sqrt(sample_weight)[:, None]
            y = y * backend.to_cpu(sw) if self.Y_in_cpu else y * sw
            K = K * (sw @ sw.T)

        user_solver_params = dict(self.solver_params or {})
        user_return_predictions = user_solver_params.get(
            "return_predictions", True)
        user_return_weights = bool(
            user_solver_params.get("return_weights", False))
        solver_return_predictions = (
            True if sample_weight is not None else user_return_predictions
        )
        solver_return_weights = user_return_weights or has_zero_sw

        solver_overrides = {}
        if "return_predictions" not in user_solver_params or (
                sample_weight is not None and not user_return_predictions):
            solver_overrides["return_predictions"] = solver_return_predictions
        if has_zero_sw and not user_return_weights:
            solver_overrides["return_weights"] = True

        cv_for_solver = self.cv
        groups_for_solver = groups
        folds = None
        if (sample_weight is not None
                and "cv" not in user_solver_params
                and "groups" not in user_solver_params):
            folds, trains = _check_nested_cv_splits(
                self.cv, y_raw, groups=groups)
            cv_for_solver = list(zip(trains, folds))
            groups_for_solver = None

        out = self._call_solver_with_overrides(
            solver_overrides=solver_overrides,
            K=K, Y=y, cv=cv_for_solver, groups=groups_for_solver,
            alphas=alphas, Y_in_cpu=self.Y_in_cpu,
            fit_intercept=self.fit_intercept)

        idx = 0
        self.best_alphas_ = out[idx]
        idx += 1
        self.test_scores_ = out[idx]
        idx += 1
        self.cv_scores_ = out[idx]
        idx += 1

        preds = None
        if solver_return_predictions:
            preds = out[idx]
            idx += 1

        dual_unscaled = None
        if solver_return_weights:
            dual_w = out[idx]
            idx += 1
            if sw is not None:
                sw_cpu = backend.to_cpu(sw)
                dual_unscaled = dual_w * sw_cpu[None, :, :]
            else:
                dual_unscaled = dual_w

        if user_return_weights:
            self.dual_coef_ = dual_unscaled
        elif hasattr(self, "dual_coef_"):
            delattr(self, "dual_coef_")

        if self.fit_intercept:
            self.intercept_ = out[idx]
        elif hasattr(self, "intercept_"):
            delattr(self, "intercept_")

        if sample_weight is not None:
            preds_on_gpu = backend.is_in_gpu(preds)
            preds_dev = getattr(preds, "device", None)
            sw_p = backend.to_cpu(sw) if not preds_on_gpu else sw
            safe_sw = backend.copy(sw_p)
            safe_sw[safe_sw == 0] = 1
            preds_fixed = backend.copy(preds)
            ts_dev = getattr(self.test_scores_, "device", None)
            ts_on_gpu = backend.is_in_gpu(self.test_scores_)
            outer_score_func = (
                user_solver_params.get("outer_score_func") or r2_score
            )
            for i_f, f_np in enumerate(folds):
                f_idx = (
                    backend.to_gpu(f_np, device=preds_dev)
                    if preds_on_gpu else f_np
                )
                p_i = preds_fixed[f_idx]
                if self.fit_intercept:
                    b0_i = backend.asarray_like(self.intercept_[i_f], p_i)
                    p_i = (p_i - b0_i[None, :]) / safe_sw[f_idx] + b0_i[None, :]
                else:
                    p_i = p_i / safe_sw[f_idx]
                if has_zero_sw:
                    local_z = np.flatnonzero(zero_mask_np[f_np])
                    if len(local_z) > 0:
                        z_rows = zero_pos_map[f_np[local_z]]
                        p_z_cpu = K_zero_cpu[z_rows] @ dual_unscaled[i_f]
                        if self.fit_intercept:
                            p_z_cpu = p_z_cpu + self.intercept_[i_f][None, :]
                        local_z_idx = (
                            backend.to_gpu(local_z, device=preds_dev)
                            if preds_on_gpu else local_z
                        )
                        p_i[local_z_idx] = backend.asarray_like(p_z_cpu, p_i)
                preds_fixed[f_idx] = p_i

                f_y = (
                    f_np if self.Y_in_cpu
                    else backend.to_gpu(f_np, device=ts_dev)
                )
                y_i = backend.to_gpu(y_raw[f_y], device=ts_dev)
                p_i_dev = (
                    backend.to_gpu(p_i, device=ts_dev)
                    if ts_on_gpu else backend.to_cpu(p_i)
                )
                self.test_scores_[i_f] = outer_score_func(y_i, p_i_dev)

            self.oof_predictions_ = (
                preds_fixed if user_return_predictions else None
            )
        else:
            self.oof_predictions_ = preds if user_return_predictions else None

        self.n_splits_ = int(self.best_alphas_.shape[0])
        self._ravel_y_ = ravel

        if ravel:
            self.best_alphas_ = self.best_alphas_[:, 0]
            self.test_scores_ = self.test_scores_[:, 0]
            self.cv_scores_ = self.cv_scores_[:, 0]
            if self.oof_predictions_ is not None:
                self.oof_predictions_ = self.oof_predictions_[:, 0]
            if user_return_weights:
                self.dual_coef_ = self.dual_coef_[:, :, 0]
            if self.fit_intercept:
                self.intercept_ = self.intercept_[:, 0]

        return self

    @force_cpu_backend
    def fit_predict(self, X, y=None, sample_weight=None, groups=None):
        """Fit nested CV model and return out-of-fold predictions."""
        self.fit(X, y=y, sample_weight=sample_weight, groups=groups)
        if self.oof_predictions_ is None:
            raise ValueError(
                "Out-of-fold predictions were disabled via "
                "solver_params={'return_predictions': False}."
            )
        return self.oof_predictions_

    @force_cpu_backend
    def predict(self, X):
        """Predict on new samples using the average of the outer-fold models.

        Requires ``solver_params={'return_weights': True}`` during ``fit``.
        """
        check_is_fitted(self, attributes=["best_alphas_", "test_scores_"])
        if not hasattr(self, "dual_coef_"):
            raise ValueError(
                "Outer-fold dual weights were not stored during fit. "
                "Set solver_params={'return_weights': True} to predict on new "
                "data, or use `fit_predict` / `oof_predictions_` for nested "
                "cross-validation out-of-fold predictions."
            )
        backend = get_backend()
        accept_sparse = (
            False if self.kernel == "precomputed" else ("csr", "csc")
        )
        X = validate_data(
            self, X, reset=False, dtype=self.dtype_,
            accept_sparse=accept_sparse, ndim=2)
        K_te = backend.to_cpu(self._get_kernel(X, self.X_fit_))
        dual_mean = backend.to_cpu(self.dual_coef_).mean(0)
        Y_hat = K_te @ dual_mean
        if self.fit_intercept:
            Y_hat += backend.to_cpu(self.intercept_).mean(0)
        return Y_hat

    @force_cpu_backend
    def score(self, X, y):
        """Score ensemble of outer-fold models on new data ``(X, y)``."""
        y_pred = self.predict(X)
        target_ndim = 1 if self._ravel_y_ else 2
        y_true = check_array(y, dtype=self.dtype_, ndim=target_ndim)
        if self._ravel_y_:
            return r2_score(y_true[:, None], y_pred[:, None])[0]
        return r2_score(y_true, y_pred)

    @force_cpu_backend
    def get_primal_coef(self, X_fit=None):
        """Return per-outer-fold primal coefficients for a linear kernel."""
        check_is_fitted(self, attributes=["best_alphas_", "test_scores_"])
        if not hasattr(self, "dual_coef_"):
            raise ValueError(
                "Outer-fold dual weights were not stored during fit. "
                "Set solver_params={'return_weights': True}."
            )
        backend = get_backend()
        if self.kernel == "linear":
            X_mat = self.X_fit_
        elif self.kernel == "precomputed":
            if X_fit is None:
                raise ValueError(
                    "get_primal_coef requires the training features `X_fit`."
                )
            X_mat = X_fit
        else:
            raise ValueError(
                "The primal coefficients can only be computed when using a "
                "linear kernel."
            )
        dual_cpu = backend.to_cpu(self.dual_coef_)
        stack_cpu = (
            np.stack if backend.name in ("numpy", "cupy") else backend.stack
        )
        if issparse(X_mat):
            dual_np = backend.to_numpy(dual_cpu)
            return stack_cpu([
                backend.asarray(
                    X_mat.T @ dual_np[i], dtype=self.dtype_, device="cpu")
                for i in range(self.n_splits_)
            ])
        X_fit_T = backend.asarray(X_mat, dtype=self.dtype_, device="cpu").T
        return stack_cpu([
            X_fit_T @ dual_cpu[i] for i in range(self.n_splits_)
        ])


class MultipleKernelRidgeNestedCV(_BaseWeightedKernelRidge):
    """Multiple-kernel ridge regression with closed-form nested
    cross-validation.

    Evaluates nested leave-one-fold-out cross-validation in closed form using
    symmetric fold-pair sharing [1]_ and the block-Woodbury / Schur-complement
    residual identity [2]_. Each hyperparameter candidate ``gamma`` requires
    only one kernel decomposition on all samples instead of
    ``n_splits * (n_splits - 1)`` inner-fold decompositions.

    Parameters
    ----------
    kernels : list of (str or callable), or "precomputed", \
            default=("linear", "polynomial")
        List of kernel mappings, or ``"precomputed"`` to pass a 3D kernel array
        of shape ``(n_kernels, n_samples, n_samples)`` (e.g. from
        ``ColumnKernelizer``).

    kernels_params : list of dict, or None, default=None
        Additional parameters for the kernel functions.

    solver : str, default="random_search"
        Algorithm used during the fit, ``"random_search"``.

    solver_params : dict or None, default=None
        Additional parameters for the solver. See more details in the
        docstring of ``MultipleKernelRidgeNestedCV.ALL_SOLVERS[solver]``.

    fit_intercept : bool, default=False
        Whether to fit an intercept on each training split.

    cv : int or scikit-learn splitter, default=5
        Cross-validation splitter defining ``n_splits >= 3`` non-overlapping
        outer folds (also reused as inner leave-one-fold-out folds).

    random_state : int, RandomState, or None, default=None
        Random generator seed. Use an int for deterministic search.

    Y_in_cpu : bool, default=False
        If True, keep the target values ``y`` in CPU memory (slower).

    force_cpu : bool, default=False
        If True, computations will be performed on CPU, ignoring the
        current backend.

    Attributes
    ----------
    deltas_ : array of shape (n_splits, n_kernels, n_targets) or \
            (n_splits, n_kernels)
        Selected log kernel weights ``log(gamma / alpha)`` per outer fold.

    test_scores_ : array of shape (n_splits, n_targets), (n_splits, ), or \
            (n_splits, n_kernels, n_targets)
        Outer test scores per outer fold (split across kernels if
        ``solver_params={'split': True}``).

    cv_scores_ : array of shape (n_splits, n_iter, n_targets) or \
            (n_splits, n_iter)
        Inner cross-validation scores per outer fold and iteration (on CPU).

    best_alphas_ : array of shape (n_splits, n_targets) or (n_splits, )
        Selected regularization parameters per outer fold.

    oof_predictions_ : array of shape (n_samples, n_targets), (n_samples, ), \
            (n_kernels, n_samples, n_targets), or None
        Out-of-fold outer test predictions across all samples (unless disabled
        via ``solver_params={'return_predictions': False}``). When
        ``solver_params={'split': True}`` and ``fit_intercept=True``, the
        unpenalized intercept is omitted from ``oof_predictions_`` so
        predictions decompose across kernels; on each outer test fold ``i``,
        ``oof_predictions_[:, fold_i].sum(0) + intercept_[i]`` gives the joint
        out-of-fold prediction.

    dual_coef_ : array of shape (n_splits, n_samples, n_targets) or \
            (n_splits, n_samples)
        Outer-fold dual coefficients on CPU memory. Only present if
        ``solver_params={'return_weights': 'dual'}``.

    coef_ : array of shape (n_splits, n_features, n_targets) or \
            (n_splits, n_features)
        Outer-fold primal coefficients on CPU memory. Only present if
        ``solver_params={'return_weights': 'primal'}``.

    intercept_ : array of shape (n_splits, n_targets) or (n_splits, )
        Outer-fold intercepts on CPU memory. Only present if
        ``fit_intercept=True``.

    X_fit_ : array of shape (n_samples, n_features) or None
        Training data, or None if ``kernels == "precomputed"``.

    n_features_in_ : int
        Number of features (or samples if ``kernels == "precomputed"``).

    n_splits_ : int
        Number of outer cross-validation splits.

    dtype_ : str
        Dtype of input data.

    References
    ----------
    .. [1] Schuler, A., & Hines, O. J. (2026). Faster nested cross-validation.
       arXiv. https://doi.org/10.48550/arXiv.2612.41602

    .. [2] Cao, S., & Stringer, A. (2026). Fast computation of nested
       cross-validation for penalized regression. arXiv.
       https://doi.org/10.48550/arXiv.2609.04126

    Examples
    --------
    >>> from himalaya.kernel_ridge import MultipleKernelRidgeNestedCV
    >>> from himalaya.kernel_ridge import ColumnKernelizer, Kernelizer
    >>> from sklearn.pipeline import make_pipeline
    >>> import numpy as np
    >>> X = np.random.randn(30, 6)
    >>> Y = np.random.randn(30, 4)
    >>> ck = ColumnKernelizer(
    ...     [("k1", Kernelizer("linear"), slice(0, 3)),
    ...      ("k2", Kernelizer("linear"), slice(3, 6))])
    >>> model = MultipleKernelRidgeNestedCV(
    ...     kernels="precomputed", cv=5,
    ...     solver_params=dict(n_iter=5, progress_bar=False))
    >>> pipe = make_pipeline(ck, model)
    >>> _ = pipe.fit(X, Y)
    """
    ALL_SOLVERS = MULTIPLE_KERNEL_RIDGE_NESTED_CV_SOLVERS

    def __init__(self, kernels=("linear", "polynomial"), kernels_params=None,
                 solver="random_search", solver_params=None,
                 fit_intercept=False, cv=5, random_state=None, Y_in_cpu=False,
                 force_cpu=False):
        self.kernels = kernels
        self.kernels_params = kernels_params
        self.solver = solver
        self.solver_params = solver_params
        self.fit_intercept = fit_intercept
        self.cv = cv
        self.random_state = random_state
        self.Y_in_cpu = Y_in_cpu
        self.force_cpu = force_cpu

    @force_cpu_backend
    def fit(self, X, y=None, sample_weight=None, groups=None):
        """Fit nested cross-validated multiple-kernel ridge model.

        Parameters
        ----------
        X : array of shape (n_samples, n_features) or \
                (n_kernels, n_samples, n_samples)
            Training data, or precomputed kernels if
            ``kernels="precomputed"``.

        y : array of shape (n_samples, ) or (n_samples, n_targets)
            Target values.

        sample_weight : array of shape (n_samples, ) or None, default=None
            Individual weights for each sample. As in ``KernelRidge``,
            ``sample_weight`` scales the kernel and targets before fitting, so
            when ``fit_intercept=True`` the intercept is fitted unweighted on
            the scaled problem (normalize ``sample_weight`` to unit mean if
            weights have non-unit scale).

        groups : array-like of shape (n_samples, ) or None, default=None
            Group/run labels passed to ``cv.split`` when not None.

        Returns
        -------
        self : returns an instance of self.
        """
        backend = get_backend()
        ndim = 3 if self.kernels == "precomputed" else 2
        accept_sparse = (
            False if self.kernels == "precomputed" else ("csr", "csc")
        )
        X = validate_data(
            self, X, reset=True, accept_sparse=accept_sparse, ndim=ndim)
        self.dtype_ = _get_string_dtype(X)
        device = "cpu" if self.Y_in_cpu else None
        y = check_array(y, dtype=self.dtype_, ndim=[1, 2], device=device)

        n_samples = X.shape[1] if self.kernels == "precomputed" else X.shape[0]
        if n_samples != y.shape[0]:
            raise ValueError("Inconsistent number of samples.")

        if sample_weight is not None:
            sample_weight = check_array(
                sample_weight, dtype=self.dtype_, ndim=1)
            if sample_weight.shape[0] != y.shape[0]:
                raise ValueError("Inconsistent number of samples.")

        Ks = self._get_kernels(X)
        self.X_fit_ = _to_cpu(X) if self.kernels != "precomputed" else None
        del X

        ravel = False
        if y.ndim == 1:
            y = y[:, None]
            ravel = True

        user_solver_params = dict(self.solver_params or {})
        user_return_predictions = user_solver_params.get(
            "return_predictions", True)
        user_return_weights = user_solver_params.get("return_weights", None)
        split_flag = bool(user_solver_params.get("split", False))
        Xs_orig = user_solver_params.get("Xs", None)

        y_raw = y
        sw = None
        has_zero_sw = False
        zero_mask_np = None
        zero_pos_map = None
        Ks_zero_cpu = None
        solver_overrides = {"return_alphas": True}
        if sample_weight is not None:
            sample_weight = backend.asarray(sample_weight)
            has_zero_sw = bool(backend.any(sample_weight == 0))
            sw = backend.sqrt(sample_weight)[:, None]
            if Xs_orig is not None:
                scaled_Xs = []
                for X_k in Xs_orig:
                    X_k_arr = backend.asarray(X_k, dtype=self.dtype_)
                    sw_x = (
                        backend.to_cpu(sw)
                        if not backend.is_in_gpu(X_k_arr)
                        else backend.to_gpu(
                            sw, device=getattr(X_k_arr, "device", None))
                    )
                    scaled_Xs.append(X_k_arr * sw_x)
                solver_overrides["Xs"] = scaled_Xs
            if has_zero_sw and user_return_weights != "primal":
                zero_mask_np = np.asarray(
                    backend.to_numpy(sample_weight == 0), dtype=bool)
                zero_idx_np = np.flatnonzero(zero_mask_np)
                zero_pos_map = np.full(n_samples, -1, dtype=np.int64)
                zero_pos_map[zero_idx_np] = np.arange(len(zero_idx_np))
                zero_idx_dev = backend.to_gpu(
                    zero_idx_np, device=getattr(Ks, "device", None))
                Ks_zero_cpu = backend.to_cpu(Ks[:, zero_idx_dev, :])
            elif has_zero_sw:
                zero_mask_np = np.asarray(
                    backend.to_numpy(sample_weight == 0), dtype=bool)
            y = y * backend.to_cpu(sw) if self.Y_in_cpu else y * sw
            Ks = Ks * (sw @ sw.T)[None]

        solver_return_predictions = (
            True if sample_weight is not None else user_return_predictions
        )
        solver_return_weights = (
            "dual"
            if (has_zero_sw and user_return_weights != "primal")
            else user_return_weights
        )
        if "return_predictions" not in user_solver_params or (
                sample_weight is not None and not user_return_predictions):
            solver_overrides["return_predictions"] = solver_return_predictions
        if solver_return_weights != user_return_weights:
            solver_overrides["return_weights"] = solver_return_weights

        cv_for_solver = self.cv
        groups_for_solver = groups
        folds = None
        if (sample_weight is not None
                and "cv" not in user_solver_params
                and "groups" not in user_solver_params):
            folds, trains = _check_nested_cv_splits(
                self.cv, y_raw, groups=groups)
            cv_for_solver = list(zip(trains, folds))
            groups_for_solver = None

        out = self._call_solver_with_overrides(
            solver_overrides=solver_overrides,
            Ks=Ks, Y=y, cv=cv_for_solver, groups=groups_for_solver,
            random_state=self.random_state, fit_intercept=self.fit_intercept,
            Y_in_cpu=self.Y_in_cpu)

        self.deltas_, self.test_scores_, self.cv_scores_ = out[:3]
        rest = list(out[3:])

        preds = rest.pop(0) if solver_return_predictions else None

        dual_unscaled = None
        if solver_return_weights is not None:
            weights = rest.pop(0)
            if solver_return_weights == "dual":
                if sw is not None:
                    sw_cpu = backend.to_cpu(sw)
                    dual_unscaled = weights * sw_cpu[None, :, :]
                else:
                    dual_unscaled = weights
                if user_return_weights == "dual":
                    self.dual_coef_ = dual_unscaled
                    if hasattr(self, "coef_"):
                        delattr(self, "coef_")
                elif hasattr(self, "dual_coef_"):
                    delattr(self, "dual_coef_")
            elif solver_return_weights == "primal":
                self.coef_ = weights
                if hasattr(self, "dual_coef_"):
                    delattr(self, "dual_coef_")
        else:
            if hasattr(self, "dual_coef_"):
                delattr(self, "dual_coef_")
            if hasattr(self, "coef_"):
                delattr(self, "coef_")

        self.best_alphas_ = rest.pop(0)

        if self.fit_intercept:
            self.intercept_ = rest.pop(0)
        elif hasattr(self, "intercept_"):
            delattr(self, "intercept_")

        if sample_weight is not None:
            preds_on_gpu = backend.is_in_gpu(preds)
            preds_dev = getattr(preds, "device", None)
            sw_p = backend.to_cpu(sw) if not preds_on_gpu else sw
            safe_sw = backend.copy(sw_p)
            safe_sw[safe_sw == 0] = 1
            preds_fixed = backend.copy(preds)
            ts_dev = getattr(self.test_scores_, "device", None)
            ts_on_gpu = backend.is_in_gpu(self.test_scores_)
            outer_score_func = (
                user_solver_params.get("outer_score_func")
                or (r2_score_split if split_flag else r2_score)
            )
            if has_zero_sw and user_return_weights == "primal":
                feat_bounds = np.concatenate(
                    [[0], np.cumsum([X_k.shape[1] for X_k in Xs_orig])])
                feat_slices = [
                    slice(int(s), int(e))
                    for s, e in zip(feat_bounds[:-1], feat_bounds[1:])
                ]
            else:
                feat_slices = None

            for i_f, f_np in enumerate(folds):
                f_idx = (
                    backend.to_gpu(f_np, device=preds_dev)
                    if preds_on_gpu else f_np
                )
                if split_flag:
                    p_i = (
                        preds_fixed[:, f_idx, :]
                        / safe_sw[f_idx][None, :, :]
                    )
                else:
                    p_i = preds_fixed[f_idx]
                    if self.fit_intercept:
                        b0_i = backend.asarray_like(self.intercept_[i_f], p_i)
                        p_i = (
                            (p_i - b0_i[None, :]) / safe_sw[f_idx]
                            + b0_i[None, :]
                        )
                    else:
                        p_i = p_i / safe_sw[f_idx]

                if has_zero_sw:
                    local_z = np.flatnonzero(zero_mask_np[f_np])
                    if len(local_z) > 0:
                        local_z_idx = (
                            backend.to_gpu(local_z, device=preds_dev)
                            if preds_on_gpu else local_z
                        )
                        if user_return_weights == "primal":
                            z_global = f_np[local_z]
                            p_z_list = []
                            for X_k, sl_k in zip(Xs_orig, feat_slices):
                                X_k_cpu = backend.to_cpu(
                                    backend.asarray(X_k, dtype=self.dtype_))
                                p_z_list.append(
                                    backend.to_numpy(
                                        X_k_cpu[z_global]
                                        @ self.coef_[i_f, sl_k]
                                    )
                                )
                            p_z_cpu = (
                                np.stack(p_z_list, axis=0)
                                if split_flag else sum(p_z_list)
                            )
                        else:
                            z_rows = zero_pos_map[f_np[local_z]]
                            b0_arg = (
                                self.intercept_[i_f]
                                if (self.fit_intercept and not split_flag)
                                else None
                            )
                            p_z_cpu = backend.to_cpu(
                                predict_weighted_kernel_ridge(
                                    Ks=Ks_zero_cpu[:, z_rows, :],
                                    dual_weights=dual_unscaled[i_f],
                                    deltas=backend.to_cpu(self.deltas_[i_f]),
                                    split=split_flag,
                                    intercept=b0_arg,
                                )
                            )
                        if split_flag:
                            p_i[:, local_z_idx, :] = backend.asarray_like(
                                p_z_cpu, p_i)
                        else:
                            p_i[local_z_idx] = backend.asarray_like(
                                p_z_cpu, p_i)

                if split_flag:
                    preds_fixed[:, f_idx, :] = p_i
                else:
                    preds_fixed[f_idx] = p_i

                f_y = (
                    f_np if self.Y_in_cpu
                    else backend.to_gpu(f_np, device=ts_dev)
                )
                y_i = backend.to_gpu(y_raw[f_y], device=ts_dev)
                p_i_dev = (
                    backend.to_gpu(p_i, device=ts_dev)
                    if ts_on_gpu else backend.to_cpu(p_i)
                )
                if self.fit_intercept and split_flag:
                    b0_dev = backend.to_gpu(
                        self.intercept_[i_f], device=ts_dev)
                    self.test_scores_[i_f] = outer_score_func(
                        y_i - b0_dev[None, :], p_i_dev)
                else:
                    self.test_scores_[i_f] = outer_score_func(y_i, p_i_dev)

            self.oof_predictions_ = (
                preds_fixed if user_return_predictions else None
            )
        else:
            self.oof_predictions_ = preds if user_return_predictions else None

        self.n_splits_ = int(self.deltas_.shape[0])
        self._ravel_y_ = ravel

        if ravel:
            self.deltas_ = self.deltas_[:, :, 0]
            self.test_scores_ = self.test_scores_[..., 0]
            self.cv_scores_ = self.cv_scores_[:, :, 0]
            if self.best_alphas_ is not None:
                self.best_alphas_ = self.best_alphas_[:, 0]
            if self.oof_predictions_ is not None:
                self.oof_predictions_ = self.oof_predictions_[..., 0]
            if hasattr(self, "dual_coef_"):
                self.dual_coef_ = self.dual_coef_[:, :, 0]
            if hasattr(self, "coef_"):
                self.coef_ = self.coef_[:, :, 0]
            if self.fit_intercept:
                self.intercept_ = self.intercept_[:, 0]

        return self

    @force_cpu_backend
    def fit_predict(self, X, y=None, sample_weight=None, groups=None):
        """Fit nested CV model and return out-of-fold predictions.

        When ``solver_params={'split': True}`` and ``fit_intercept=True``, the
        unpenalized intercept is omitted from the returned predictions; add
        ``intercept_[i]`` to the sum over kernels on each outer test fold ``i``
        to recover the joint out-of-fold prediction.
        """
        self.fit(X, y=y, sample_weight=sample_weight, groups=groups)
        if self.oof_predictions_ is None:
            raise ValueError(
                "Out-of-fold predictions were disabled via "
                "solver_params={'return_predictions': False}."
            )
        return self.oof_predictions_

    def _predict_ensemble(self, X, split=False, include_intercept=True):
        check_is_fitted(self, attributes=["deltas_", "test_scores_"])
        if not hasattr(self, "dual_coef_"):
            raise ValueError(
                "Outer-fold dual weights were not stored during fit. "
                "Set solver_params={'return_weights': 'dual'} to predict on "
                "new data, or use `fit_predict` / `oof_predictions_` for "
                "nested cross-validation out-of-fold predictions."
            )

        ndim = 3 if self.kernels == "precomputed" else 2
        accept_sparse = (
            False if self.kernels == "precomputed" else ("csr", "csc")
        )
        X = validate_data(
            self, X, reset=False, dtype=self.dtype_,
            accept_sparse=accept_sparse, ndim=ndim)
        Ks = self._get_kernels(X, self.X_fit_)
        del X

        n_targets_batch = (
            self.solver_params.get("n_targets_batch")
            if self.solver_params is not None else None
        )

        Y_hat_sum = None
        use_intercept = self.fit_intercept and include_intercept
        for i_f in range(self.n_splits_):
            intercept_i = self.intercept_[i_f] if use_intercept else None
            if self._ravel_y_:
                if use_intercept:
                    intercept_i = intercept_i[None]
                pred_i = predict_weighted_kernel_ridge(
                    Ks=Ks, dual_weights=self.dual_coef_[i_f][:, None],
                    deltas=self.deltas_[i_f][:, None], split=split,
                    n_targets_batch=n_targets_batch,
                    intercept=intercept_i)[..., 0]
            else:
                pred_i = predict_weighted_kernel_ridge(
                    Ks=Ks, dual_weights=self.dual_coef_[i_f],
                    deltas=self.deltas_[i_f], split=split,
                    n_targets_batch=n_targets_batch, intercept=intercept_i)
            Y_hat_sum = pred_i if Y_hat_sum is None else (Y_hat_sum + pred_i)

        return Y_hat_sum / float(self.n_splits_)

    @force_cpu_backend
    def predict(self, X, split=False):
        """Predict on new samples by averaging the ``n_splits_`` outer models.

        Requires ``solver_params={'return_weights': 'dual'}`` during ``fit``.
        """
        return self._predict_ensemble(X, split=split, include_intercept=True)

    @force_cpu_backend
    def score(self, X, y, split=False):
        """Score ensemble of outer-fold models on new data ``(X, y)``."""
        y_pred = self._predict_ensemble(
            X, split=split, include_intercept=not split)
        target_ndim = 1 if self._ravel_y_ else 2
        y_true = check_array(y, dtype=self.dtype_, ndim=target_ndim)
        score_func = r2_score_split if split else r2_score
        if self.fit_intercept and split:
            b0_mean = get_backend().to_gpu(
                self.intercept_, device=getattr(y_true, "device", None)
            ).mean(0)
            y_true = y_true - b0_mean
        if self._ravel_y_:
            return score_func(y_true[:, None], y_pred[..., None])[..., 0]
        return score_func(y_true, y_pred)

    @force_cpu_backend
    def get_primal_coef(self, Xs_fit):
        """Return per-outer-fold primal coefficients for linear kernels."""
        check_is_fitted(self, attributes=["deltas_", "test_scores_"])
        if not hasattr(self, "dual_coef_"):
            raise ValueError(
                "Outer-fold dual weights were not stored during fit. "
                "Set solver_params={'return_weights': 'dual'}."
            )
        if self.kernels != "precomputed" or Xs_fit is None:
            raise ValueError(
                "get_primal_coef requires precomputed kernels and `Xs_fit`."
            )
        backend = get_backend()
        stack_cpu = (
            np.stack if backend.name in ("numpy", "cupy") else backend.stack
        )
        primal_per_kernel = []
        for k_b, X_fit in enumerate(Xs_fit):
            is_sp = issparse(X_fit)
            X_fit_cpu = (
                X_fit if is_sp
                else backend.asarray(X_fit, dtype=self.dtype_, device="cpu")
            )
            per_fold = []
            for i_f in range(self.n_splits_):
                dw = (
                    self.dual_coef_[i_f][:, None]
                    if self._ravel_y_ else self.dual_coef_[i_f]
                )
                d_k = (
                    self.deltas_[i_f, k_b][None]
                    if self._ravel_y_ else self.deltas_[i_f, k_b]
                )
                if is_sp:
                    dw_np = backend.to_numpy(dw)
                    exp_d_np = backend.to_numpy(backend.exp(d_k))
                    w_p = backend.asarray(
                        (X_fit_cpu.T @ dw_np) * exp_d_np[None, :],
                        dtype=self.dtype_, device="cpu",
                    )
                else:
                    exp_d = backend.to_cpu(backend.exp(d_k))
                    w_p = (X_fit_cpu.T @ backend.to_cpu(dw)) * exp_d[None, :]
                if self._ravel_y_:
                    w_p = w_p[:, 0]
                per_fold.append(w_p)
            primal_per_kernel.append(stack_cpu(per_fold))
        return primal_per_kernel


def _to_cpu(X):
    backend = get_backend()
    if issparse(X):
        return X
    else:
        return backend.to_cpu(X)
