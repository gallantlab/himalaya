import pytest

from himalaya.backend import ALL_BACKENDS, set_backend
from himalaya.backend._utils import _dtype_to_str
from himalaya.utils import assert_array_almost_equal


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_apply_argmax(backend):
    backend = set_backend(backend)
    for array in [
            backend.randn(1),
            backend.randn(10),
            backend.randn(10, 1),
            backend.randn(10, 4),
            backend.randn(10, 1, 8),
            backend.randn(10, 4, 8),
    ]:
        for axis in range(array.ndim):
            argmax = backend.argmax(array, axis=axis)
            assert_array_almost_equal(
                backend.max(array, axis=axis),
                backend.apply_argmax(array, argmax, axis=axis),
            )


@pytest.mark.parametrize('dtype_str', ["float32", "float64"])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_mean_float64(backend, dtype_str):
    backend = set_backend(backend)
    for array in [
        backend.randn(1),
        backend.randn(10),
        backend.randn(10, 1),
        backend.randn(10, 4),
        backend.randn(10, 1, 8),
        backend.randn(10, 4, 8),
    ]:
        array = backend.asarray(array, dtype=dtype_str)
        array_64 = backend.asarray(array, dtype="float64")
        for axis in range(array.ndim):
            result = backend.mean_float64(array, axis=axis)
            reference = backend.to_numpy(array_64).mean(
                axis=axis, dtype="float64"
            )
            reference = backend.asarray(reference, dtype=dtype_str)
            assert_array_almost_equal(result, reference)


@pytest.mark.parametrize('dtype_str', ["float32", "float64"])
@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_std_float64(backend, dtype_str):
    backend = set_backend(backend)
    for array in [
            backend.randn(1),
            backend.randn(10),
            backend.randn(10, 1),
            backend.randn(10, 4),
            backend.randn(10, 1, 8),
            backend.randn(10, 4, 8),
    ]:
        array = backend.asarray(array, dtype=dtype_str)
        array_64 = backend.asarray(array, dtype="float64")
        for axis in range(array.ndim):
            result = backend.std_float64(array, axis=axis)
            reference = backend.to_numpy(array_64).std(axis=axis,
                                                       dtype="float64")
            reference = backend.asarray(reference, dtype=dtype_str)
            assert_array_almost_equal(result, reference)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_diagonal_view(backend):
    backend = set_backend(backend)
    try:
        import torch
    except ImportError as error:
        pytest.skip("PyTorch not installed.")
        raise ImportError("PyTorch not installed.") from error
    import numpy as np

    for array in [
            backend.randn(10, 4),
            backend.randn(10, 4).T,
            backend.randn(10, 4, 8),
            backend.randn(10, 4, 8).T,
            backend.randn(3, 4, 8, 5),
    ]:
        for axis1 in range(array.ndim):
            for axis2 in range(array.ndim):
                if axis1 != axis2:
                    result = backend.diagonal_view(array, axis1=axis1,
                                                   axis2=axis2)
                    # compare with torch diagonal
                    reference = torch.diagonal(
                        torch.from_numpy(backend.to_numpy(array)), dim1=axis1,
                        dim2=axis2)
                    assert_array_almost_equal(result, reference)
                    # compare with numpy diagonal
                    reference = np.diagonal(backend.to_numpy(array),
                                            axis1=axis1, axis2=axis2)
                    assert_array_almost_equal(result, reference)
                    # test that this is a modifiable view
                    result += 1
                    reference = np.diagonal(backend.to_numpy(array),
                                            axis1=axis1, axis2=axis2)
                    assert_array_almost_equal(result, reference)


@pytest.mark.parametrize('backend', ALL_BACKENDS)
def test_eigh(backend):
    import scipy.linalg
    backend = set_backend(backend)

    array = backend.randn(10, 20)
    array = backend.asarray(array, dtype='float64')
    kernel = array @ array.T

    values, vectors = backend.eigh(kernel)
    values_ref, vectors_ref = scipy.linalg.eigh(backend.to_numpy(kernel))

    decimal = 4 if backend.name == "torch_mps" else 6
    assert_array_almost_equal(values, values_ref, decimal=decimal)

    # vectors can be flipped in sign
    assert vectors.shape == vectors_ref.shape
    for ii in range(vectors.shape[1]):
        try:
            assert_array_almost_equal(
                vectors[:, ii], vectors_ref[:, ii], decimal=decimal
            )
        except AssertionError:
            assert_array_almost_equal(
                vectors[:, ii], -vectors_ref[:, ii], decimal=decimal
            )


@pytest.mark.parametrize('backend', ALL_BACKENDS)
@pytest.mark.parametrize('full_matrices', [True, False])
@pytest.mark.parametrize('three_dim', [True, False])
def test_svd(backend, full_matrices, three_dim):
    import numpy.linalg
    backend = set_backend(backend)

    if three_dim:
        array = backend.randn(3, 5, 7)
    else:
        array = backend.randn(5, 7)

    array = backend.asarray(array, dtype='float64')

    U, s, V = backend.svd(array, full_matrices=full_matrices)
    U_ref, s_ref, V_ref = numpy.linalg.svd(backend.to_numpy(array),
                                           full_matrices=full_matrices)

    decimal = 4 if backend.name == "torch_mps" else 6
    assert_array_almost_equal(s, s_ref, decimal=decimal)

    if not three_dim:
        U_ref = U_ref[None]
        U = U[None]
        V_ref = V_ref[None]
        V = V[None]

    # vectors can be flipped in sign
    assert U.shape == U_ref.shape
    assert V.shape == V_ref.shape
    for kk in range(U.shape[0]):
        for ii in range(U.shape[2]):
            try:
                assert_array_almost_equal(
                    U[kk, :, ii], U_ref[kk, :, ii], decimal=decimal
                )
                assert_array_almost_equal(
                    V[kk, ii, :], V_ref[kk, ii, :], decimal=decimal
                )
            except AssertionError:
                assert_array_almost_equal(
                    U[kk, :, ii], -U_ref[kk, :, ii], decimal=decimal
                )
                assert_array_almost_equal(
                    V[kk, ii, :], -V_ref[kk, ii, :], decimal=decimal
                )


@pytest.mark.parametrize('backend_out', ALL_BACKENDS)
@pytest.mark.parametrize('backend_in', ALL_BACKENDS)
def test_changed_backend_asarray(backend_in, backend_out):
    backend = set_backend(backend_in)
    array_in = backend.asarray([1.2, 2.4, 4.8], dtype="float32")
    assert array_in is not None

    # change the backend, and cast to the correct class
    backend = set_backend(backend_out)
    array_out = backend.asarray(array_in)
    assert array_out is not None

    if backend_in == backend_out or backend_in[:5] == backend_out[:5]:
        # assert the class did not change
        assert array_in.__class__ == array_out.__class__
    else:
        # assert the class did change
        assert array_in.__class__ != array_out.__class__

    # assert the new class is correct
    array_out2 = backend.randn(3)
    assert array_out.__class__ == array_out2.__class__

    # test check_arrays
    array_out3, array_out4, array_out5 = backend.check_arrays(
        array_in, array_in, [array_in])
    assert array_out.__class__ == array_out3.__class__
    assert array_out.__class__ == array_out4.__class__
    assert array_out.__class__ == array_out5[0].__class__


@pytest.mark.parametrize('dtype_out', ["float32", "float64"])
@pytest.mark.parametrize('dtype_in', ["float32", "float64"])
@pytest.mark.parametrize('backend_out', ALL_BACKENDS)
@pytest.mark.parametrize('backend_in', ALL_BACKENDS)
def test_asarray_dtype(backend_in, backend_out, dtype_in, dtype_out):
    if (backend_in == "torch_mps" and dtype_in == "float64") or \
            (backend_out == "torch_mps" and dtype_out == "float64"):
        pytest.skip("torch_mps does not support float64 dtype")
    backend = set_backend(backend_in)
    array_in = backend.asarray([1.2, 2.4, 4.8], dtype=dtype_in)
    assert _dtype_to_str(array_in.dtype) == dtype_in

    backend = set_backend(backend_out)
    array_out = backend.asarray(array_in, dtype=dtype_out)
    assert _dtype_to_str(array_out.dtype) == dtype_out


def test_dtype_to_str_wrong_input():
    assert _dtype_to_str(None) is None

    with pytest.raises(NotImplementedError):
        _dtype_to_str(42)


def test_numpy_eigh_and_svd_fallbacks(monkeypatch):
    import numpy as np
    import scipy.linalg

    backend = set_backend("numpy")
    rng = np.random.RandomState(0)
    X = rng.randn(6, 8)
    K = X @ X.T

    # eigh with kwargs forwards to scipy.linalg.eigh
    vals_sub, vecs_sub = backend.eigh(K, subset_by_index=[0, 2])
    vals_ref, _ = scipy.linalg.eigh(K)
    assert vals_sub.shape == (3, )
    assert vecs_sub.shape == (6, 3)
    assert_array_almost_equal(vals_sub, vals_ref[:3])

    # svd rejects 1D input
    with pytest.raises(NotImplementedError):
        backend.svd(np.ones(4))

    # eigh LinAlgError fallback to scipy.linalg.eigh(driver="evr")
    def _raise_eigh(*args, **kwargs):
        raise np.linalg.LinAlgError("forced eigh failure")

    monkeypatch.setattr(np.linalg, "eigh", _raise_eigh)
    vals_fb, vecs_fb = backend.eigh(K)
    assert_array_almost_equal(vals_fb, vals_ref)
    assert_array_almost_equal((vecs_fb * vals_fb) @ vecs_fb.T, K)

    # svd LinAlgError fallback to scipy.linalg.svd(lapack_driver="gesvd")
    def _raise_svd(*args, **kwargs):
        raise np.linalg.LinAlgError("forced svd failure")

    monkeypatch.setattr(np.linalg, "svd", _raise_svd)
    U, s, Vt = backend.svd(X, full_matrices=False)
    assert_array_almost_equal((U * s) @ Vt, X)

    X3 = np.stack([X, X * 2.0])
    U3, s3, Vt3 = backend.svd(X3, full_matrices=False)
    assert U3.shape == (2, 6, 6)
    assert s3.shape == (2, 6)
    assert Vt3.shape == (2, 6, 8)
    assert_array_almost_equal((U3[1] * s3[1]) @ Vt3[1], X3[1])
