from abc import ABC, abstractmethod
import warnings

from sklearn.base import BaseEstimator, RegressorMixin, MultiOutputMixin
from sklearn.utils.validation import check_is_fitted

from ._solvers import KERNEL_RIDGE_SOLVERS
from ._solvers import WEIGHTED_KERNEL_RIDGE_SOLVERS
from ._hyper_gradient import MULTIPLE_KERNEL_RIDGE_SOLVERS
from ._nested_cv import KERNEL_RIDGE_NESTED_CV_SOLVERS
from ._nested_cv import MULTIPLE_KERNEL_RIDGE_NESTED_CV_SOLVERS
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
    closed form, using a single kernel decomposition across all outer and inner
    folds instead of ``n_splits * (n_splits - 1)`` inner decompositions.

    Parameters
    ----------
    alphas : array of shape (n_alphas, ), default=[0.1, 1]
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
    def fit(self, X, y=None, groups=None, sample_weight=None):
        """Fit nested cross-validated kernel ridge regression model.

        Parameters
        ----------
        X : array of shape (n_samples, n_features) or (n_samples, n_samples)
            Input features, or precomputed kernel if ``kernel="precomputed"``.

        y : array of shape (n_samples, ) or (n_samples, n_targets)
            Target values.

        groups : array-like of shape (n_samples, ) or None, default=None
            Group/run labels passed to ``cv.split`` when not None.

        sample_weight : array of shape (n_samples, ) or None, default=None
            Individual weights for each sample.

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

        sw = None
        if sample_weight is not None:
            sample_weight = backend.asarray(sample_weight)
            sw = backend.sqrt(sample_weight)[:, None]
            y = y * backend.to_cpu(sw) if self.Y_in_cpu else y * sw
            K = K * (sw @ sw.T)

        solver_params = dict(self.solver_params or {})
        return_predictions = solver_params.get("return_predictions", True)
        return_weights = bool(solver_params.get("return_weights", False))
        extra_defaults = {}
        if "return_predictions" not in solver_params:
            extra_defaults["return_predictions"] = True

        out = self._call_solver(
            K=K, Y=y, cv=self.cv, groups=groups, alphas=alphas,
            Y_in_cpu=self.Y_in_cpu, fit_intercept=self.fit_intercept,
            **extra_defaults)

        idx = 0
        self.best_alphas_ = out[idx]
        idx += 1
        self.test_scores_ = out[idx]
        idx += 1
        self.cv_scores_ = out[idx]
        idx += 1

        if return_predictions:
            preds = out[idx]
            idx += 1
            if sw is not None:
                sw_p = (
                    backend.to_cpu(sw)
                    if not backend.is_in_gpu(preds) else sw
                )
                safe_sw = backend.copy(sw_p)
                safe_sw[safe_sw == 0] = 1
                preds = preds / safe_sw
            self.oof_predictions_ = preds
        else:
            self.oof_predictions_ = None

        if return_weights:
            dual_w = out[idx]
            idx += 1
            if sw is not None:
                sw_cpu = backend.to_cpu(sw)
                dual_w = dual_w * sw_cpu[None, :, :]
            self.dual_coef_ = dual_w
        elif hasattr(self, "dual_coef_"):
            delattr(self, "dual_coef_")

        if self.fit_intercept:
            self.intercept_ = out[idx]
        elif hasattr(self, "intercept_"):
            delattr(self, "intercept_")

        self.n_splits_ = int(self.best_alphas_.shape[0])
        self._ravel_y_ = ravel

        if ravel:
            self.best_alphas_ = self.best_alphas_[:, 0]
            self.test_scores_ = self.test_scores_[:, 0]
            self.cv_scores_ = self.cv_scores_[:, 0]
            if self.oof_predictions_ is not None:
                self.oof_predictions_ = self.oof_predictions_[:, 0]
            if return_weights:
                self.dual_coef_ = self.dual_coef_[:, :, 0]
            if self.fit_intercept:
                self.intercept_ = self.intercept_[:, 0]

        return self

    @force_cpu_backend
    def fit_predict(self, X, y=None, groups=None, sample_weight=None):
        """Fit nested CV model and return out-of-fold predictions."""
        self.fit(X, y=y, groups=groups, sample_weight=sample_weight)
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
            X_fit_T = backend.to_cpu(self.X_fit_.T)
        elif self.kernel == "precomputed":
            if X_fit is None:
                raise ValueError(
                    "get_primal_coef requires the training features `X_fit`."
                )
            X_fit_T = backend.to_cpu(X_fit.T)
        else:
            raise ValueError(
                "The primal coefficients can only be computed when using a "
                "linear kernel."
            )
        dual_cpu = backend.to_cpu(self.dual_coef_)
        return backend.stack([X_fit_T @ dual_cpu[i]
                              for i in range(self.n_splits_)])


class MultipleKernelRidgeNestedCV(_BaseWeightedKernelRidge):
    """Multiple-kernel ridge regression with closed-form nested
    cross-validation.

    Evaluates nested leave-one-fold-out cross-validation in closed form using
    the block-Woodbury / Schur-complement identity of Cao & Stringer (2026)
    and symmetric pair sharing of Schuler & Hines (2026). Each hyperparameter
    candidate ``gamma`` requires only one kernel decomposition on all samples
    instead of ``n_splits * (n_splits - 1)`` inner-fold decompositions.

    Parameters
    ----------
    kernels : list of (str or callable), or "precomputed", \
            default=["linear", "polynomial"]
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
        via ``solver_params={'return_predictions': False}``).

    dual_coef_ : array of shape (n_splits, n_samples, n_targets) or \
            (n_splits, n_samples)
        Outer-fold dual coefficients on CPU memory. Only present if
        ``solver_params={'return_weights': 'dual'}``.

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
    def fit(self, X, y=None, groups=None, sample_weight=None):
        """Fit nested cross-validated multiple-kernel ridge model.

        Parameters
        ----------
        X : array of shape (n_samples, n_features) or \
                (n_kernels, n_samples, n_samples)
            Training data, or precomputed kernels if
            ``kernels="precomputed"``.

        y : array of shape (n_samples, ) or (n_samples, n_targets)
            Target values.

        groups : array-like of shape (n_samples, ) or None, default=None
            Group/run labels passed to ``cv.split`` when not None.

        sample_weight : array of shape (n_samples, ) or None, default=None
            Individual weights for each sample.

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

        sw = None
        if sample_weight is not None:
            sample_weight = backend.asarray(sample_weight)
            sw = backend.sqrt(sample_weight)[:, None]
            y = y * backend.to_cpu(sw) if self.Y_in_cpu else y * sw
            Ks = Ks * (sw @ sw.T)[None]

        solver_params = dict(self.solver_params or {})
        return_predictions = solver_params.get("return_predictions", True)
        return_weights = solver_params.get("return_weights", None)
        return_alphas = solver_params.get("return_alphas", False)
        extra_defaults = {}
        if "return_predictions" not in solver_params:
            extra_defaults["return_predictions"] = True

        out = self._call_solver(
            Ks=Ks, Y=y, cv=self.cv, groups=groups,
            random_state=self.random_state, fit_intercept=self.fit_intercept,
            Y_in_cpu=self.Y_in_cpu, **extra_defaults)

        self.deltas_, self.test_scores_, self.cv_scores_ = out[:3]
        rest = list(out[3:])

        if return_predictions:
            preds = rest.pop(0)
            if sw is not None:
                sw_p = (
                    backend.to_cpu(sw)
                    if not backend.is_in_gpu(preds) else sw
                )
                safe_sw = backend.copy(sw_p)
                safe_sw[safe_sw == 0] = 1
                if preds.ndim == 3:
                    preds = preds / safe_sw[None, :, :]
                else:
                    preds = preds / safe_sw
            self.oof_predictions_ = preds
        else:
            self.oof_predictions_ = None

        if return_weights is not None:
            weights = rest.pop(0)
            if return_weights == "dual":
                if sw is not None:
                    sw_cpu = backend.to_cpu(sw)
                    weights = weights * sw_cpu[None, :, :]
                self.dual_coef_ = weights
                if hasattr(self, "coef_"):
                    delattr(self, "coef_")
            elif return_weights == "primal":
                self.coef_ = weights
                if hasattr(self, "dual_coef_"):
                    delattr(self, "dual_coef_")
        else:
            if hasattr(self, "dual_coef_"):
                delattr(self, "dual_coef_")
            if hasattr(self, "coef_"):
                delattr(self, "coef_")

        if return_alphas:
            self.best_alphas_ = rest.pop(0)
        elif self.solver == "random_search":
            self.best_alphas_ = 1.0 / backend.exp(self.deltas_).sum(1)
        else:
            self.best_alphas_ = None

        if self.fit_intercept:
            self.intercept_ = rest.pop(0)
        elif hasattr(self, "intercept_"):
            delattr(self, "intercept_")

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
    def fit_predict(self, X, y=None, groups=None, sample_weight=None):
        """Fit nested CV model and return out-of-fold predictions."""
        self.fit(X, y=y, groups=groups, sample_weight=sample_weight)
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
        primal_per_kernel = []
        for k_b, X_fit in enumerate(Xs_fit):
            X_fit_cpu = backend.to_cpu(X_fit)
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
                exp_d = backend.to_cpu(backend.exp(d_k))
                w_p = (X_fit_cpu.T @ backend.to_cpu(dw)) * exp_d[None, :]
                if self._ravel_y_:
                    w_p = w_p[:, 0]
                per_fold.append(w_p)
            primal_per_kernel.append(backend.stack(per_fold))
        return primal_per_kernel


def _to_cpu(X):
    backend = get_backend()
    if issparse(X):
        return X
    else:
        return backend.to_cpu(X)
