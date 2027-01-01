Changelog
=========

Development Version
-------------------

- ENH add closed-form nested leave-one-fold-out cross-validation solvers
  :func:`~himalaya.kernel_ridge.solve_multiple_kernel_ridge_nested_cv` and
  :func:`~himalaya.kernel_ridge.solve_kernel_ridge_nested_cv`, and
  scikit-learn compatible estimators
  :class:`~himalaya.kernel_ridge.MultipleKernelRidgeNestedCV` and
  :class:`~himalaya.kernel_ridge.KernelRidgeNestedCV`.
- ENH add :func:`~himalaya.kernel_ridge.solve_weighted_kernel_ridge_eigenvalues`
  solver (``solver="eigenvalues"`` in
  :class:`~himalaya.kernel_ridge.WeightedKernelRidge`), grouping targets with
  proportional kernel weights ``exp(deltas)`` and solving each group directly
  via Cholesky factorization or eigendecomposition.
- FIX avoid mutating caller-owned precomputed kernels in-place when
  ``sample_weight`` is passed to
  :class:`~himalaya.kernel_ridge.WeightedKernelRidge`, and validate ``deltas``
  against ``NaN`` and ``+inf`` values.
- ENH speed up and reduce memory usage of random search and cross-validation
  solvers in :class:`~himalaya.kernel_ridge.MultipleKernelRidgeCV`,
  :class:`~himalaya.kernel_ridge.KernelRidgeCV`,
  :class:`~himalaya.ridge.GroupRidgeCV`, :class:`~himalaya.ridge.RidgeCV`,
  :class:`~himalaya.kernel_ridge.KernelRidge`, and
  :class:`~himalaya.ridge.Ridge`, including deferred post-loop refitting,
  auto-tiled cross-validation scoring, and single-threadpool ``numpy`` linear
  algebra.
- ENH add ``diagonalize_method="cholesky"`` and default to
  ``diagonalize_method="auto"`` in
  :func:`~himalaya.kernel_ridge.solve_multiple_kernel_ridge_random_search` and
  :func:`~himalaya.kernel_ridge.solve_kernel_ridge_cv_eigenvalues`, using
  Cholesky factorization and truncated Neumann expansions when faster and
  numerically equivalent to eigendecomposition.
- FIX apply ``negative_eigenvalues`` handling before inverting eigenvalues in
  :func:`~himalaya.kernel_ridge.solve_kernel_ridge_eigenvalues` and
  :func:`~himalaya.ridge.solve_ridge_svd`, add ``negative_eigenvalues="ignore"``,
  and default to it for :class:`~himalaya.kernel_ridge.KernelRidge` with
  ``kernel="sigmoid"`` and ``solver="eigenvalues"``.

Version 0.4.13
--------------
(*December 2026*)

- DOC switch ``README.rst`` to ``README.md`` for PyPI formatting.

Version 0.4.12
--------------
(*December 2026*)

- FIX handle post-cast dtype, large alpha delta underflow, and kernel ridge
  parity.
- FIX underflow of small feature-space weights in
  :class:`~himalaya.ridge.GroupRidgeCV`.
- FIX :func:`~himalaya.scoring.r2_score_split_svd` for cancelling predictions.
- FIX ``cupy.is_in_gpu`` for newer NumPy versions and scikit-learn
  ``sample_weight`` checks for ``cupy``.
- MNT migrate packaging to ``pyproject.toml`` with ``setuptools-scm``
  versioning, drop support for Python < 3.10, and add Python 3.13 and 3.14
  support.
- MNT update CI workflows and PyPI trusted publishing release process, and
  trigger documentation deployment on tag pushes.

Version 0.4.11
--------------
(*March 2026*)

- ENH add ``torch_mps`` backend for Apple Silicon GPU acceleration via Metal
  Performance Shaders. Uses float32 precision; set ``n_targets_batch`` in
  ``solver_params`` to manage memory pressure on MPS devices.
- FIX device mismatch when ``sample_weight`` is passed as a numpy array to
  kernel ridge estimators with a GPU/MPS backend.
- MNT install CPU-only PyTorch in CI to avoid unnecessary CUDA downloads.

Version 0.4.10
--------------
(*February 2026*)

- FIX device mismatch when ``Y_in_cpu=True`` with GPU backend in ``RidgeCV`` random search.
- ENH add iteration rate and estimated time to completion to progress bar.
- ENH change ETA format to hh:mm:ss for better readability.

Version 0.4.9
-------------
(*January 2026*)

- FIX out-of-bounds error when convergence occurs at last iteration.

Version 0.4.8
-------------
(*August 2025*)

- MNT maintenance release.

Version 0.4.7
-------------
(*August 2025*)

- FIX estimators to pass scikit-learn checks with scikit-learn >= 1.6.
- MNT run tests on macOS.

Version 0.4.6
-------------
(*June 2024*)

- FIX ``ComplexWarning`` for numpy >= 1.26.
- MNT use codecov token.

Version 0.4.5
-------------
(*June 2024*)

- FIX update `~himalaya.kernel_ridge.ColumnKernelizer` for scikit-learn versions >= 1.5

Version 0.4.4
-------------
(*March 2024*)

- FIX cupy boolean dtype

Version 0.4.3
-------------
(*March 2024*)

- FIX update `~himalaya.kernel_ridge.ColumnKernelizer` for scikit-learn versions > 1.4

Version 0.4.2
-------------
(*February 2023*)

- ENH add better error message when ``torch.linalg.eigh`` fails.
- ENH add :func:`~himalaya.kernel_ridge.solve_kernel_ridge_cv_svd` solver. It
  can be used with:class:`~himalaya.kernel_ridge.KernelRidgeCV`
  ``(solver="svd")``.

Version 0.4.1
-------------
(*February 2023*)

- FIX avoid error in :class:`~himalaya.kernel_ridge.MultipleKernelRidgeCV`
  with ``solver_params(return_alphas=True)``.
- ENH add ``fit_intercept`` in
  :class:`~himalaya.kernel_ridge.MultipleKernelRidgeCV`.
- FIX torch 1.13.1 requires tensor masks to be on the same device as tensors.

Version 0.4.0
-------------
(*June 2022*)

- DOC explain how to implement a winner-take-all model.
- FIX comply with most recent scikit-learn's check_estimator.
- FIX avoid an indexing error in the hypergradient solver, when early stopping
  after different numbers of iterations for different batches.

Version 0.3.6
-------------
(*April 2022*)

- DOC improve documentation website, add estimator flowchart.
- TST improve test robustness.
- ENH add batching over targets in
  :func:`~himalaya.kernel_ridge.predict_weighted_kernel_ridge`.
- ENH add ``solver="auto"`` in :class:`~himalaya.kernel_ridge.KernelRidge`,
  which switches solver based on the presence of a separate alpha per target.

Version 0.3.5
-------------
(*February 2022*)

- MNT speed up examples on CPU, to build the doc faster on github actions.
- ENH add batching over targets in :class:`~himalaya.ridge.Ridge`,
  :class:`~himalaya.kernel_ridge.KernelRidge`, and
  :class:`~himalaya.kernel_ridge.WeightedKernelRidge`.
- ENH add warnings to guide the user between using
  :class:`~himalaya.ridge.Ridge` or
  :class:`~himalaya.kernel_ridge.KernelRidge`.
- ENH add user-friendly errors when the number of samples is inconsistent.
- ENH raise ValueError if the indices in cross-validation exceed number of
  samples.

Version 0.3.4
-------------
(*November 2021*)

- FIX :class:`~himalaya.ridge.Ridge` with ``n_samples < n_targets``.
- FIX update of alphas when ``local_alpha=False`` in
  :class:`~himalaya.kernel_ridge.MultipleKernelRidgeCV`.
- EXA refactor examples with new
  :func:`~himalaya.utils.generate_multikernel_dataset` function.
- MNT add github actions for running tests, building and publishing the doc,
  and publishing to PyPI.

Version 0.3.3
-------------
(*November 2021*)

- FIX :class:`~himalaya.kernel_ridge.KernelRidge` with
  ``n_samples < n_targets``.
- FIX random search with single alpha in
  :class:`~himalaya.kernel_ridge.MultipleKernelRidgeCV`.

Version 0.3.2
-------------
(*November 2021*)

- ENH add :func:`~himalaya.scoring.r2_score_split_svd` scoring function.
- ENH add :func:`~himalaya.scoring.correlation_score_split` scoring function.
- ENH add ``split`` parameter to the ``score`` method in
  :class:`~himalaya.kernel_ridge.WeightedKernelRidge`,
  :class:`~himalaya.kernel_ridge.MultipleKernelRidgeCV`, and
  :class:`~himalaya.ridge.GroupRidgeCV`.
- ENH add ``force_cpu`` parameter in all estimators.
- FIX remove deprecation warnings for cupy v9.
- DOC mention that pytorch 1.9+ is preferred.

Version 0.3.1
-------------
(*September 2021*)

- MNT Rename :class:`~himalaya.ridge.BandedRidgeCV` into
  :class:`~himalaya.ridge.GroupRidgeCV` (both names are available).
- ENH improve robustness to noise in the cross-validation scores.
- ENH start the random search with equal weights in
  :class:`~himalaya.kernel_ridge.MultipleKernelRidgeCV`
  and :class:`~himalaya.ridge.GroupRidgeCV`.
- FIX remove deprecation warnings with pytorch 1.8.
- TST improve test coverage.

Version 0.3.0
-------------
(*April 2021*)

- ENH add ``fit_intercept`` parameter in :class:`~himalaya.ridge.Ridge`,
  :class:`~himalaya.ridge.RidgeCV`, and :class:`~himalaya.ridge.BandedRidgeCV`.
- ENH add ``fit_intercept`` parameter in
  :class:`~himalaya.kernel_ridge.KernelRidge`,
  :class:`~himalaya.kernel_ridge.KernelRidgeCV`,
  :func:`~himalaya.kernel_ridge.solve_multiple_kernel_ridge_gradient_descent`,
  and :func:`~himalaya.kernel_ridge.solve_multiple_kernel_ridge_random_search`.
- ENH add :class:`~himalaya.kernel_ridge.KernelCenterer`.
- ENH allow change of backend midscript.
- ENH Add option to return selected alpha values in
  :func:`~himalaya.kernel_ridge.solve_multiple_kernel_ridge_random_search`.

Version 0.2.0
-------------
(*December 2020*)

Version 0.1.0
-------------
(*March 2020*)
