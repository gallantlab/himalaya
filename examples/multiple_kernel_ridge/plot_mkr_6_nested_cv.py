"""
Fast nested cross-validation for multiple-kernel ridge
======================================================

In multi-run experiments (such as functional MRI encoding models [4]_),
generalization is often evaluated across all :math:`V` experimental runs via
nested leave-one-run-out cross-validation: each outer run :math:`i` is held out
in turn for evaluation while hyperparameters are selected by inner
leave-one-run-out cross-validation on the remaining :math:`V - 1` runs.

A naive nested loop over :math:`V` outer runs fits :math:`V(V - 1)` inner
models per kernel-weight candidate :math:`\\gamma`. Two recent papers show how
to obtain the exact same result without redundant decompositions:

- **Shared fold pairs** (Schuler & Hines, 2026 [1]_): holding out runs
  :math:`i` and :math:`j` yields the exact same ridge fit whether :math:`i` is
  the outer test run and :math:`j` is the inner validation run or the reverse,
  halving the inner fits to :math:`V(V - 1)/2` unordered pairs.
- **Closed-form held-out residuals** (Cao & Stringer, 2026 [2]_): from a single
  decomposition of the full kernel :math:`K = \\sum_b \\gamma_b K_b` across all
  runs, the residual smoother :math:`M = \\alpha(K + \\alpha I)^{-1}` gives the
  exact held-out residuals on any held-out sample set :math:`S` via
  :math:`R_S = M_{SS}^{-1}(M Y)_S`. Each candidate :math:`\\gamma` therefore
  requires only **one** kernel decomposition regardless of :math:`V`, with zero
  leakage from the held-out runs.

This example demonstrates how to run closed-form nested leave-one-run-out
cross-validation with :class:`~himalaya.kernel_ridge.MultipleKernelRidgeNestedCV`,
decompose out-of-fold :math:`R^2` scores across feature spaces [3]_, and verify
that it matches an explicit outer loop of
:class:`~himalaya.kernel_ridge.MultipleKernelRidgeCV` up to floating-point
precision while running faster.
"""

import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn import set_config
from sklearn.model_selection import PredefinedSplit
from sklearn.pipeline import make_pipeline

from himalaya.backend import set_backend
from himalaya.kernel_ridge import ColumnKernelizer
from himalaya.kernel_ridge import Kernelizer
from himalaya.kernel_ridge import MultipleKernelRidgeCV
from himalaya.kernel_ridge import MultipleKernelRidgeNestedCV
from himalaya.kernel_ridge import generate_dirichlet_samples
from himalaya.scoring import r2_score_split
from himalaya.utils import generate_multikernel_dataset

set_config(display="diagram")

# sphinx_gallery_thumbnail_number = 2
###############################################################################
# In this example, we use the ``torch`` backend (pass ``"torch_cuda"`` or
# ``"cupy"`` to run on an NVIDIA GPU, or ``"torch_mps"`` on Apple Silicon).

backend = set_backend("torch", on_error="warn")

###############################################################################
# Simulate a multi-run multi-band dataset and preprocess within each run
# ----------------------------------------------------------------------
# Suppose an experiment comprises :math:`V = 8` runs of 45 samples (TRs) each
# (:math:`n = 360` samples in total), three feature spaces (bands), and 80
# targets (voxels).

n_runs = 8
n_samples_per_run = 45
n_samples = n_runs * n_samples_per_run
n_kernels = 3
n_targets = 80

true_weights = np.tile(np.array([[0.6, 0.3, 0.1]]), (n_targets, 1))
(X, _, Y, _, true_weights, n_features_list) = generate_multikernel_dataset(
    n_kernels=n_kernels,
    n_targets=n_targets,
    n_samples_train=n_samples,
    n_samples_test=10,
    kernel_weights=true_weights,
    random_state=42,
)

runs = np.repeat(np.arange(n_runs), n_samples_per_run)

###############################################################################
# **Run-wise preprocessing for exact nested equivalence.** Because
# :class:`~himalaya.kernel_ridge.MultipleKernelRidgeNestedCV` forms one kernel
# per feature space across all runs, each sample's features must not depend on
# which run is held out:
#
# - Apply temporal delays (such as FIR delays) *within each run* before
#   concatenating runs, so samples at the start of a run never pull values from
#   an adjacent held-out run.
# - Demean features and z-score responses *within each run* (with
#   ``fit_intercept=False``), matching standard voxelwise encoding model
#   practice [4]_.

X_np = backend.to_numpy(X).astype(np.float64)
Y_np = backend.to_numpy(Y).astype(np.float64)
for run_id in range(n_runs):
    mask = runs == run_id
    X_np[mask] -= X_np[mask].mean(axis=0, keepdims=True)
    Y_np[mask] -= Y_np[mask].mean(axis=0, keepdims=True)
    Y_np[mask] /= Y_np[mask].std(axis=0, keepdims=True)
X = backend.asarray(X_np, dtype=backend.float64)
Y = backend.asarray(Y_np, dtype=backend.float64)

###############################################################################
# Build a ``ColumnKernelizer`` and run-level cross-validation splitter
# --------------------------------------------------------------------
# We assign each feature space to its own linear ``Kernelizer`` inside a
# :class:`~himalaya.kernel_ridge.ColumnKernelizer`, and define the outer/inner
# leave-one-run-out folds with ``PredefinedSplit(runs)``.

feature_names = [f"Band {ii}" for ii in range(n_kernels)]
bounds = np.concatenate([[0], np.cumsum(n_features_list)])
slices = [slice(int(s), int(e)) for s, e in zip(bounds[:-1], bounds[1:])]

column_kernelizer = ColumnKernelizer(
    [(name, Kernelizer(kernel="linear"), sl)
     for name, sl in zip(feature_names, slices)]
)
cv = PredefinedSplit(runs)

###############################################################################
# Fit closed-form nested CV across all runs in a single call
# ----------------------------------------------------------
# We pre-draw 20 Dirichlet kernel-weight candidates in ``float64`` so we can
# pass the exact same candidate grid to both closed-form nested CV and the
# explicit outer-loop baseline below (on GPU, ``float32`` can be used for
# throughput). Setting ``split=True`` decomposes the outer test predictions and
# outer test :math:`R^2` scores across the three feature spaces [3]_.

gammas = backend.asarray(
    generate_dirichlet_samples(
        n_samples=20,
        n_kernels=n_kernels,
        concentration=[0.3, 1.0],
        random_state=0,
    ),
    dtype=backend.float64,
)
alphas = np.logspace(-3, 5, 17)

nested_model = MultipleKernelRidgeNestedCV(
    kernels="precomputed",
    cv=cv,
    solver_params=dict(
        n_iter=gammas,
        alphas=alphas,
        split=True,
        progress_bar=False,
    ),
)
nested_pipe = make_pipeline(column_kernelizer, nested_model)

t0 = time.perf_counter()
nested_pipe.fit(X, Y)
nested_time = time.perf_counter() - t0

# test_scores_ has shape (n_runs, n_kernels, n_targets) when split=True
nested_split_r2 = backend.to_numpy(nested_model.test_scores_)
nested_total_r2 = nested_split_r2.sum(axis=1)  # (n_runs, n_targets)
print(f"Closed-form nested CV time: {nested_time:.2f} s")
print(f"Mean out-of-fold test R^2:  {nested_total_r2.mean():.4f}")

###############################################################################
# Compare against an explicit outer loop of ``MultipleKernelRidgeCV``
# -------------------------------------------------------------------
# In a standard nested loop, each outer run :math:`i` fits a separate
# :class:`~himalaya.kernel_ridge.MultipleKernelRidgeCV` over the remaining
# :math:`V - 1 = 7` training runs (:math:`8 \times 7 = 56` inner kernel
# decompositions per candidate :math:`\gamma`, versus 1 in closed form).

t0 = time.perf_counter()
Ks_all = column_kernelizer.fit_transform(X)
loop_split_r2 = np.zeros((n_runs, n_kernels, n_targets))

for outer_run, (train_idx, test_idx) in enumerate(cv.split(X_np)):
    inner_cv = PredefinedSplit(runs[train_idx])
    inner_model = MultipleKernelRidgeCV(
        kernels="precomputed",
        cv=inner_cv,
        solver_params=dict(
            n_iter=gammas,
            alphas=alphas,
            progress_bar=False,
        ),
    )
    Ks_train = Ks_all[:, train_idx][:, :, train_idx]
    Ks_test = Ks_all[:, test_idx][:, :, train_idx]
    inner_model.fit(Ks_train, Y[train_idx])
    Y_pred_split = inner_model.predict(Ks_test, split=True)
    score_run = r2_score_split(Y[test_idx], Y_pred_split)
    loop_split_r2[outer_run] = backend.to_numpy(score_run)

loop_time = time.perf_counter() - t0
loop_total_r2 = loop_split_r2.sum(axis=1)

max_diff = np.max(np.abs(nested_split_r2 - loop_split_r2))
print(f"Standard outer-loop time:   {loop_time:.2f} s")
print(f"Speedup:                    {loop_time / nested_time:.1f}x")
print(f"Max |R^2 difference|:       {max_diff:.2e}")

###############################################################################
# Plot parity and runtime comparison
# ----------------------------------
# Closed-form nested CV produces out-of-fold :math:`R^2` scores identical to
# the explicit outer loop on every run and target while avoiding the 56 inner
# decompositions per candidate.

fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.6))

ax = axs[0]
mean_loop = loop_total_r2.mean(axis=0)
mean_nested = nested_total_r2.mean(axis=0)
ax.scatter(mean_loop, mean_nested, alpha=0.75, edgecolors="none")
lims = [
    min(mean_loop.min(), mean_nested.min()) - 0.02,
    max(mean_loop.max(), mean_nested.max()) + 0.02,
]
ax.plot(lims, lims, "k--", lw=1)
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel(r"Explicit outer loop mean test $R^2$")
ax.set_ylabel(r"Closed-form nested CV mean test $R^2$")
ax.set_title(f"Exact score parity (max diff = {max_diff:.1e})")
ax.grid(True, alpha=0.3)

ax = axs[1]
n_inner_decomps = n_runs * (n_runs - 1)
bars = ax.bar(
    [f"Explicit outer loop\n({n_inner_decomps} decompositions / iter)",
     "Closed-form nested CV\n(1 decomposition / iter)"],
    [loop_time, nested_time],
    color=["C0", "C2"],
    width=0.55,
)
ax.bar_label(bars, fmt="%.2f s", padding=3)
ax.set_ylabel("Wall-clock time (s)")
ax.set_ylim(0, max(loop_time, nested_time) * 1.22)
ax.set_title(f"Nested CV runtime ({loop_time / nested_time:.1f}x speedup)")
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

###############################################################################
# Inspect out-of-fold split :math:`R^2` across feature spaces
# -----------------------------------------------------------
# Averaging ``nested_model.test_scores_`` over the :math:`V = 8` outer runs
# gives the cross-validated split :math:`R^2` contribution of each feature
# space for every target, recovering the simulated 60% / 30% / 10% band weights.

mean_band_r2 = nested_split_r2.mean(axis=0)  # (n_kernels, n_targets)

fig, ax = plt.subplots(figsize=(6.2, 3.6))
bins = np.linspace(0, max(0.05, mean_band_r2.max()) * 1.05, 25)
for kk, name in enumerate(feature_names):
    ax.hist(
        mean_band_r2[kk],
        bins=bins,
        alpha=0.7,
        label=f"{name} (mean = {mean_band_r2[kk].mean():.2f})",
    )
ax.set_xlabel(f"Mean out-of-fold split $R^2$ across {n_runs} runs")
ax.set_ylabel("Number of targets")
ax.set_title(r"Nested CV out-of-fold $R^2$ decomposed across feature spaces")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

###############################################################################
# Inspect inner cross-validation convergence per outer fold
# ---------------------------------------------------------
# ``nested_model.cv_scores_`` stores the inner validation curves of shape
# ``(n_splits, n_iter, n_targets)``, allowing inspection of random-search
# convergence across all outer training splits.

cv_scores = backend.to_numpy(nested_model.cv_scores_)
cum_best_per_fold = np.maximum.accumulate(cv_scores, axis=1).mean(axis=2)
iters = np.arange(1, cv_scores.shape[1] + 1)

fig, ax = plt.subplots(figsize=(6.2, 3.6))
for run_id in range(n_runs):
    ax.plot(iters, cum_best_per_fold[run_id], color="C0", alpha=0.3, lw=1)
ax.plot(
    iters,
    cum_best_per_fold.mean(axis=0),
    "-o",
    color="C0",
    markersize=4,
    label="Mean across outer folds",
)
ax.set_xlabel("Number of kernel-weight candidates sampled")
ax.set_ylabel("Inner CV negative L2 loss (higher is better)")
ax.set_title("Random-search convergence across outer folds")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

###############################################################################
# References
# ----------
# .. [1] Schuler, A., & Hines, O. J. (2026). Faster nested cross-validation.
#    *arXiv*. https://doi.org/10.48550/arXiv.2612.41602
#
# .. [2] Cao, S., & Stringer, A. (2026). Fast computation of nested
#    cross-validation for penalized regression. *arXiv*.
#    https://doi.org/10.48550/arXiv.2609.04126
#
# .. [3] Dupré la Tour, T., Eickenberg, M., Nunez-Elizalde, A. O., & Gallant,
#    J. L. (2022). Feature-space selection with banded ridge regression.
#    *NeuroImage*, 264, 119728.
#    https://doi.org/10.1016/j.neuroimage.2022.119728
#
# .. [4] Visconti di Oleggio Castello, M., Deniz, F., Dupré la Tour, T., &
#    Gallant, J. L. (2026). Encoding models in functional magnetic resonance
#    imaging: the Voxelwise Encoding Model framework. *eLife*.
#    https://doi.org/10.7554/eLife.112570
