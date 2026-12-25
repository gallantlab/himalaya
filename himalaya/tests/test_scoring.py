import pytest
import sklearn.metrics

from himalaya.backend import set_backend
from himalaya.backend import ALL_BACKENDS
from himalaya.utils import assert_array_almost_equal

from himalaya.scoring import r2_score
from himalaya.scoring import l2_neg_loss
from himalaya.scoring import correlation_score
from himalaya.scoring import r2_score_split
from himalaya.scoring import r2_score_split_svd
from himalaya.scoring import correlation_score_split


def _create_data(backend, dtype_str):
    n_alphas, n_samples, n_targets = 10, 20, 30
    y_pred = backend.asarray(backend.randn(n_alphas, n_samples, n_targets),
                             dtype=getattr(backend, dtype_str))
    y_true = backend.asarray(backend.randn(n_samples, n_targets),
                             dtype=getattr(backend, dtype_str))
    y_true -= y_true.mean(0)
    return y_pred, y_true


@pytest.mark.parametrize('dtype_str', ["float32", "float64"])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_r2_score(backend, dtype_str):
    backend = set_backend(backend)
    y_pred, y_true = _create_data(backend, dtype_str)

    # multi predictions
    s_1 = backend.stack([
        backend.asarray(
            sklearn.metrics.r2_score(backend.to_numpy(y_true),
                                     backend.to_numpy(pp),
                                     multioutput='raw_values'),
            dtype=dtype_str) for pp in y_pred
    ])
    s_2 = r2_score(y_true, y_pred)
    assert_array_almost_equal(s_1, s_2, decimal=5)

    # single prediction
    s_1 = backend.asarray(
        sklearn.metrics.r2_score(backend.to_numpy(y_true),
                                 backend.to_numpy(y_pred[0]),
                                 multioutput='raw_values'), dtype=dtype_str)
    s_2 = r2_score(y_true, y_pred[0])
    assert_array_almost_equal(s_1, s_2, decimal=5)


@pytest.mark.parametrize('dtype_str', ["float32", "float64"])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_r2_score_split(backend, dtype_str):
    # r2_score_split(include_correlation=False) is equivalent to r2_score
    backend = set_backend(backend)
    y_pred, y_true = _create_data(backend, dtype_str)

    # multi predictions
    s_1 = backend.stack([
        backend.asarray(
            sklearn.metrics.r2_score(backend.to_numpy(y_true),
                                     backend.to_numpy(pp),
                                     multioutput='raw_values'),
            dtype=dtype_str) for pp in y_pred
    ])
    s_2 = r2_score_split(y_true, y_pred, False)
    assert_array_almost_equal(s_1, s_2, decimal=5)

    # single prediction
    s_1 = backend.asarray(
        sklearn.metrics.r2_score(backend.to_numpy(y_true),
                                 backend.to_numpy(y_pred[0]),
                                 multioutput='raw_values'), dtype=dtype_str)
    s_2 = r2_score_split(y_true, y_pred[0], False)
    assert_array_almost_equal(s_1, s_2, decimal=5)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
@pytest.mark.parametrize('scoring', [r2_score_split, r2_score_split_svd])
def test_r2_score_split_warn_non_zero_mean(backend, scoring):
    # r2_score_split requires y_true to be zero mean
    backend = set_backend(backend)
    y_pred, y_true = _create_data(backend, "float32")

    with pytest.warns(UserWarning):
        _ = scoring(y_true + 1, y_pred)
    with pytest.warns(UserWarning):
        _ = scoring(y_true + 1, y_pred[0])


@pytest.mark.parametrize('dtype_str', ["float32", "float64"])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
@pytest.mark.parametrize('scoring', [r2_score_split, r2_score_split_svd])
def test_r2_score_split_include_correlation(backend, dtype_str, scoring):
    # r2_score_split(include_correlation=True) gives results that sum to the
    # r2 score of the sum.
    backend = set_backend(backend)
    y_pred, y_true = _create_data(backend, dtype_str)

    s_1 = scoring(y_true, y_pred.sum(0))
    s_2 = scoring(y_true, y_pred)
    assert_array_almost_equal(s_1, s_2.sum(0), decimal=5)


@pytest.mark.parametrize("split", [False, True])
def test_r2_score_split_svd_zero_joint_prediction(split):
    backend = set_backend("numpy")
    y_true = backend.asarray([[-1., -1.], [1., 1.]])
    y_pred = backend.asarray([[[-1., -1.], [1., 1.]],
                              [[1., 0.], [-1., 0.]]])

    # The first target's predictions cancel. The second is predicted exactly
    # by the first component.
    if split:
        expected = backend.asarray([[0., 1.], [0., 0.]])
    else:
        y_pred = y_pred.sum(0)
        expected = backend.asarray([0., 1.])

    assert_array_almost_equal(r2_score_split_svd(y_true, y_pred), expected)


@pytest.mark.parametrize("include_correlation", [True, False])
@pytest.mark.parametrize("split", [False, True])
def test_r2_score_split_constant_target(split, include_correlation):
    backend = set_backend("numpy")
    y_true = backend.asarray([[0., -1.], [0., 1.]])
    y_pred = backend.asarray([[[0.5, -1.], [-0.5, 1.]],
                              [[0., 0.], [0., 0.]]])

    # The first target is constant, so its score is 0 as in r2_score. The
    # second is predicted exactly by the first component.
    if split:
        expected = backend.asarray([[0., 1.], [0., 0.]])
    else:
        y_pred = y_pred.sum(0)
        expected = backend.asarray([0., 1.])

    scores = r2_score_split(y_true, y_pred,
                            include_correlation=include_correlation)
    assert_array_almost_equal(scores, expected)


@pytest.mark.parametrize('dtype_str', ["float32", "float64"])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_l2_neg_loss(backend, dtype_str):
    backend = set_backend(backend)
    y_pred, y_true = _create_data(backend, dtype_str)

    # multi predictions
    s_1 = -backend.stack([
        backend.asarray(
            sklearn.metrics.mean_squared_error(
                backend.to_numpy(y_true), backend.to_numpy(pp),
                multioutput='raw_values'), dtype=dtype_str) for pp in y_pred
    ])
    s_2 = l2_neg_loss(y_true, y_pred)
    assert_array_almost_equal(s_1, s_2, decimal=5)

    # single prediction
    s_1 = -backend.asarray(
        sklearn.metrics.mean_squared_error(
            backend.to_numpy(y_true), backend.to_numpy(
                y_pred[0]), multioutput='raw_values'), dtype=dtype_str)
    s_2 = l2_neg_loss(y_true, y_pred[0])
    assert_array_almost_equal(s_1, s_2, decimal=5)


def _correlation(backend, y_true, y_pred, dtype):
    y_true = backend.asarray(y_true, dtype="float64")
    y_pred = backend.asarray(y_pred, dtype="float64")

    y_pred -= y_pred.mean(0)
    y_pred -= y_pred.mean(0)

    y_true /= backend.std_float64(y_true, 0)
    y_pred /= backend.std_float64(y_pred, 0)

    return backend.asarray((y_true * y_pred).mean(0), dtype=dtype)


@pytest.mark.parametrize('dtype_str', ["float32", "float64"])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_correlation_score(backend, dtype_str):
    backend = set_backend(backend)
    y_pred, y_true = _create_data(backend, dtype_str)

    # multi predictions
    s_1 = backend.stack(
        [_correlation(backend, y_true, pp, dtype=dtype_str) for pp in y_pred])
    s_2 = correlation_score(y_true, y_pred)
    assert_array_almost_equal(s_1, s_2, decimal=5)

    # single prediction
    s_1 = _correlation(backend, y_true, y_pred[0], dtype=dtype_str)
    s_2 = correlation_score(y_true, y_pred[0])
    assert_array_almost_equal(s_1, s_2, decimal=5)


@pytest.mark.parametrize('dtype_str', ["float32", "float64"])
@pytest.mark.parametrize('scoring', [
    r2_score,
    l2_neg_loss,
    correlation_score,
    r2_score_split,
    r2_score_split_svd,
    correlation_score_split,
])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_infinite_and_nans(backend, dtype_str, scoring):
    backend = set_backend(backend)
    y_pred, y_true = _create_data(backend, dtype_str)

    # nan as zero
    y_pred[0][10, 10] = backend.nan
    with pytest.warns(UserWarning) as record:
        s_2 = scoring(y_true, y_pred[0])
    assert not backend.any(backend.isnan(s_2))
    assert len(record) == 1
    assert record[0].message.args[0] == "nan in y_pred."

    # inf as zero
    y_pred[0][10, 10] = backend.inf
    with pytest.warns(UserWarning) as record:
        s_2 = scoring(y_true, y_pred[0])
    assert not backend.any(backend.isnan(s_2))
    assert len(record) == 1
    assert record[0].message.args[0] == "inf in y_pred."


@pytest.mark.parametrize('dtype_str', ["float32", "float64"])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_correlation_score_split(backend, dtype_str):
    backend = set_backend(backend)
    y_pred, y_true = _create_data(backend, dtype_str)

    # multi predictions
    s_1 = correlation_score_split(y_true, y_pred)
    s_2 = _correlation(backend, y_true, y_pred.sum(0), dtype_str)
    assert_array_almost_equal(s_1.sum(0), s_2, decimal=5)

    # single prediction
    s_1 = correlation_score_split(y_true, y_pred[0])
    s_2 = _correlation(backend, y_true, y_pred[0], dtype_str)
    assert_array_almost_equal(s_1, s_2, decimal=5)

    # test nothing blows up if we have std of 0
    y_true[:, 0] = 0
    y_pred[0, :, 1] = 0
    s_1 = correlation_score_split(y_true, y_pred)
    s_2 = correlation_score(y_true, y_pred.sum(0))
    assert_array_almost_equal(s_1.sum(0), s_2, decimal=5)


@pytest.mark.parametrize('dtype_str', ["float32", "float64"])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_large_3d_squared_error_sum(backend, dtype_str):
    if backend == "torch_mps" and dtype_str == "float64":
        pytest.skip("torch_mps does not support float64")
    backend = set_backend(backend)
    dtype = getattr(backend, dtype_str)
    # 64 * 1024 = 65536 >= 65536 triggers 2D slice buffer loop on CPU
    y_pred = backend.asarray(backend.randn(3, 64, 1024), dtype=dtype)
    y_true = backend.asarray(backend.randn(64, 1024), dtype=dtype)
    y_true[:, 0] = 5.0  # constant target exercises var == 0 handling

    l2_large = l2_neg_loss(y_true, y_pred)
    l2_ref = backend.concatenate([
        l2_neg_loss(y_true[:, :512], y_pred[:, :, :512]),
        l2_neg_loss(y_true[:, 512:], y_pred[:, :, 512:]),
    ], 1)
    assert_array_almost_equal(l2_large, l2_ref, decimal=5)

    r2_large = r2_score(y_true, y_pred)
    r2_ref = backend.concatenate([
        r2_score(y_true[:, :512], y_pred[:, :, :512]),
        r2_score(y_true[:, 512:], y_pred[:, :, 512:]),
    ], 1)
    assert_array_almost_equal(r2_large, r2_ref, decimal=5)
    assert_array_almost_equal(r2_large[:, 0],
                              backend.zeros_like(r2_large[:, 0]))


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_large_3d_squared_error_sum_dtype_and_broadcast(backend):
    # The buffered path of _squared_error_sum (CPU, 3D y_pred,
    # n_samples * n_targets >= 65536) builds its buffer from y_true's dtype.
    # check_arrays casts y_pred to y_true's dtype first, so the buffer always
    # matches y_pred. A broadcastable y_true of shape (n_samples, 1) must give
    # the same result as the plain formula.
    import numpy as np
    backend = set_backend(backend)
    rng = np.random.RandomState(0)
    n_samples, n_targets = 64, 1024
    y_pred_np = rng.randn(3, n_samples, n_targets)

    # mixed precision: y_true float32, y_pred float64
    y_true_np = rng.randn(n_samples, n_targets).astype(np.float32)
    y_pred_cast = y_pred_np.astype(np.float32).astype(np.float64)
    ref = -((y_true_np - y_pred_cast) ** 2).sum(1) / n_samples
    l2 = l2_neg_loss(backend.asarray(y_true_np),
                     backend.asarray(y_pred_np, dtype=backend.float64))
    assert_array_almost_equal(l2, ref, decimal=3)

    # broadcastable y_true of shape (n_samples, 1)
    y_true_col = rng.randn(n_samples, 1)
    ref = -((y_true_col - y_pred_np) ** 2).sum(1) / n_samples
    l2 = l2_neg_loss(backend.asarray(y_true_col, dtype=backend.float64),
                     backend.asarray(y_pred_np, dtype=backend.float64))
    assert_array_almost_equal(l2, ref, decimal=8)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_squared_error_sum_byte_threshold(backend, monkeypatch):
    import numpy as np
    backend = set_backend(backend)
    rng = np.random.RandomState(1)
    # 32 * 1024 = 32768 elements: 256 KiB in float64 (buffered on CPU) vs
    # 128 KiB in float32 (below _CPU_3D_SLICE_BUFFER_MIN_BYTES).
    y_pred_32 = backend.asarray(
        rng.randn(3, 32, 1024), dtype=backend.float32)
    y_true_32 = backend.asarray(rng.randn(32, 1024), dtype=backend.float32)

    orig_zeros_like = backend.zeros_like
    alloc_shapes = []

    def _recording_zeros_like(*args, **kwargs):
        alloc_shapes.append(kwargs.get("shape"))
        return orig_zeros_like(*args, **kwargs)

    monkeypatch.setattr(backend, "zeros_like", _recording_zeros_like)

    l2_32 = l2_neg_loss(y_true_32, y_pred_32)
    assert len(alloc_shapes) == 0
    l2_32_ref = backend.concatenate([
        l2_neg_loss(y_true_32[:, :512], y_pred_32[:, :, :512]),
        l2_neg_loss(y_true_32[:, 512:], y_pred_32[:, :, 512:]),
    ], 1)
    assert_array_almost_equal(l2_32, l2_32_ref, decimal=5)

    if backend.name != "torch_mps":
        alloc_shapes.clear()
        y_pred_64 = backend.asarray(
            rng.randn(3, 32, 1024), dtype=backend.float64)
        y_true_64 = backend.asarray(rng.randn(32, 1024), dtype=backend.float64)
        l2_64 = l2_neg_loss(y_true_64, y_pred_64)
        if not backend.is_in_gpu(y_pred_64):
            assert alloc_shapes == [(3, 1024), (32, 1024)]
        l2_64_ref = backend.concatenate([
            l2_neg_loss(y_true_64[:, :512], y_pred_64[:, :, :512]),
            l2_neg_loss(y_true_64[:, 512:], y_pred_64[:, :, 512:]),
        ], 1)
        assert_array_almost_equal(l2_64, l2_64_ref, decimal=10)
