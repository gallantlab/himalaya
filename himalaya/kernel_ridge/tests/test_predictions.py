import pytest

from himalaya.backend import set_backend
from himalaya.backend import ALL_BACKENDS
from himalaya.utils import assert_array_almost_equal

from himalaya.kernel_ridge import primal_weights_weighted_kernel_ridge
from himalaya.kernel_ridge import predict_weighted_kernel_ridge


def _create_dataset(backend):
    n_samples, n_targets = 30, 3

    Xs = [
        backend.asarray(backend.randn(n_samples, n_features), backend.float64)
        for n_features in [100, 200]
    ]
    Ks = backend.stack([backend.matmul(X, X.T) for X in Xs])
    Y = backend.asarray(backend.randn(n_samples, n_targets), backend.float64)
    dual_weights = backend.asarray(backend.randn(n_samples, n_targets),
                                   backend.float64)
    exp_deltas = backend.asarray(backend.rand(Ks.shape[0], n_targets),
                                 backend.float64)
    deltas = backend.log(exp_deltas)

    return Xs, Ks, Y, deltas, dual_weights


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_predict_weighted_kernel_ridge(backend):
    backend = set_backend(backend)
    Xs, Ks, _, deltas, dual_weights = _create_dataset(backend)

    primal_weights = primal_weights_weighted_kernel_ridge(
        dual_weights, deltas, Xs)
    predictions_primal = backend.stack(
        [X @ backend.asarray(w) for X, w in zip(Xs, primal_weights)]).sum(0)

    predictions_dual = predict_weighted_kernel_ridge(Ks, dual_weights, deltas)

    assert_array_almost_equal(predictions_primal, predictions_dual)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_predict_weighted_kernel_ridge_n_targets_batch(backend):
    backend = set_backend(backend)
    Xs, Ks, _, deltas, dual_weights = _create_dataset(backend)

    predictions_dual = predict_weighted_kernel_ridge(Ks, dual_weights, deltas)

    predictions_dual_n_targets_batch = predict_weighted_kernel_ridge(
            Ks, dual_weights, deltas, n_targets_batch=10)

    assert_array_almost_equal(predictions_dual, predictions_dual_n_targets_batch)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_predict_weighted_kernel_ridge_1d_deltas_and_split(backend):
    backend = set_backend(backend)
    _, Ks, _, deltas, dual_weights = _create_dataset(backend)
    n_targets = dual_weights.shape[1]
    deltas_1d = deltas[:, 0]
    deltas_tiled = backend.stack([deltas_1d] * n_targets, 1)
    intercept = backend.asarray(backend.randn(n_targets), backend.float64)

    pred_1d = predict_weighted_kernel_ridge(
        Ks, dual_weights, deltas_1d, n_targets_batch=2)
    pred_2d = predict_weighted_kernel_ridge(
        Ks, dual_weights, deltas_tiled, n_targets_batch=2)
    assert_array_almost_equal(pred_1d, pred_2d)

    pred_1d_i = predict_weighted_kernel_ridge(
        Ks, dual_weights, deltas_1d, intercept=intercept, n_targets_batch=2)
    pred_2d_i = predict_weighted_kernel_ridge(
        Ks, dual_weights, deltas_tiled, intercept=intercept, n_targets_batch=2)
    assert_array_almost_equal(pred_1d_i, pred_2d_i)

    pred_split = predict_weighted_kernel_ridge(
        Ks, dual_weights, deltas, split=True, n_targets_batch=2)
    pred_sum = predict_weighted_kernel_ridge(
        Ks, dual_weights, deltas, split=False, n_targets_batch=2)
    assert_array_almost_equal(pred_split.sum(0), pred_sum)

    with pytest.raises(ValueError, match="Cannot split"):
        predict_weighted_kernel_ridge(
            Ks, dual_weights, deltas, split=True, intercept=intercept)
