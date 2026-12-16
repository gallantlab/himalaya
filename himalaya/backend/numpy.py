"""The "numpy" CPU backend, based on NumPy.

To use this backend, call ``himalaya.backend.set_backend("numpy")``.
"""
import numpy as np


def eigh(X, **kwargs):
    if kwargs:
        import scipy.linalg
        return scipy.linalg.eigh(X, **kwargs)
    try:
        return np.linalg.eigh(X)
    except np.linalg.LinAlgError:
        import scipy.linalg
        return scipy.linalg.eigh(X, driver="evr")

###############################################################################


def apply_argmax(array, argmax, axis):
    """Apply precomputed argmax indices in multi dimension arrays

    array[np.argmax(array)] works fine in dimension 1, but not in higher ones.
    This function extends it to higher dimensions.

    Examples
    --------
    >>> import numpy as np
    >>> array = np.random.randn(10, 4, 8)
    >>> argmax = np.argmax(array, axis=1)
    >>> max_ = apply_argmax(array, argmax, axis=1)
    >>> assert np.all(max_ == np.max(array, axis=1))
    """
    argmax = np.expand_dims(argmax, axis=axis)
    max_ = np.take_along_axis(array, argmax, axis=axis)
    return np.take(max_, 0, axis=axis)


def std_float64(array, axis=None, demean=True, keepdims=False):
    """Compute the standard deviation of X with double precision,
    and cast back the result to original dtype.
    """
    return array.std(axis, dtype=np.float64,
                     keepdims=keepdims).astype(array.dtype, copy=False)


def mean_float64(array, axis=None, keepdims=False):
    """Compute the mean of X with double precision,
    and cast back the result to original dtype.
    """
    return array.mean(axis, dtype=np.float64,
                      keepdims=keepdims).astype(array.dtype, copy=False)


###############################################################################

name = "numpy"
argmax = np.argmax
max = np.max
min = np.min
abs = np.abs
randn = np.random.randn
rand = np.random.rand
matmul = np.matmul
transpose = np.transpose
stack = np.stack
concatenate = np.concatenate
sum = np.sum
sqrt = np.sqrt
any = np.any
all = np.all
nan = np.nan
inf = np.inf
isnan = np.isnan
isinf = np.isinf
logspace = np.logspace
copy = np.copy
bool = np.bool_
float32 = np.float32
float64 = np.float64
int32 = np.int32
norm = np.linalg.norm
log = np.log
exp = np.exp
arange = np.arange
flatnonzero = np.flatnonzero
isin = np.isin
searchsorted = np.searchsorted
unique = np.unique
einsum = np.einsum
tanh = np.tanh
power = np.power
prod = np.prod
zeros = np.zeros
clip = np.clip
sign = np.sign
sort = np.sort
flip = np.flip
atleast_1d = np.atleast_1d
finfo = np.finfo
eye = np.eye


def diagonal_view(array, axis1=0, axis2=1):
    """Return a view of the array diagonal"""
    assert array.ndim >= 2
    axis1, axis2 = min([axis1, axis2]), max([axis1, axis2])
    shape = list(array.shape)
    new = min([shape[axis1], shape[axis2]])
    shape.pop(axis1)
    shape.pop(axis2 - 1)
    shape.append(new)
    strides = list(array.strides)
    new = strides[axis1] + strides[axis2]
    strides.pop(axis1)
    strides.pop(axis2 - 1)
    strides.append(new)
    diag = np.lib.stride_tricks.as_strided(array, shape=shape, strides=strides)
    return diag


def to_numpy(array):
    return array


def zeros_like(array, shape=None, dtype=None, device=None):
    """Add a shape parameter in zeros_like."""
    if shape is None:
        shape = array.shape
    if dtype is None:
        dtype = array.dtype
    return np.zeros(shape, dtype=dtype)


def ones_like(array, shape=None, dtype=None, device=None):
    """Add a shape parameter in ones_like."""
    if shape is None:
        shape = array.shape
    if dtype is None:
        dtype = array.dtype
    return np.ones(shape, dtype=dtype)


def full_like(array, fill_value, shape=None, dtype=None, device=None):
    """Add a shape parameter in full_like."""
    if shape is None:
        shape = array.shape
    if dtype is None:
        dtype = array.dtype
    return np.full(shape, fill_value, dtype=dtype)


def to_cpu(array):
    return array


def to_gpu(array, device=None):
    return array


def is_in_gpu(array):
    return False


def asarray_like(x, ref):
    return np.asarray(x, dtype=ref.dtype)


def check_arrays(*all_inputs):
    """Change all inputs into arrays (or list of arrays) using the same
    precision as the first one. Some arrays can be None.
    """
    all_arrays = []
    all_arrays.append(asarray(all_inputs[0]))
    dtype = all_arrays[0].dtype
    for tensor in all_inputs[1:]:
        if tensor is None:
            pass
        elif isinstance(tensor, list):
            tensor = [asarray(tt, dtype=dtype) for tt in tensor]
        else:
            tensor = asarray(tensor, dtype=dtype)
        all_arrays.append(tensor)
    return all_arrays


def asarray(a, dtype=None, order=None, device=None):
    # works from numpy, lists, torch, and others
    try:
        return np.asarray(a, dtype=dtype, order=order)
    except Exception:
        pass
    # works from cupy
    try:
        import cupy
        return np.asarray(cupy.asnumpy(a), dtype=dtype, order=order)
    except Exception:
        pass
    # works from torch_cuda
    try:
        return np.asarray(a.cpu(), dtype=dtype, order=order)
    except Exception:
        pass

    return np.asarray(a, dtype=dtype, order=order)


def svd(X, full_matrices=True):
    if X.ndim not in (2, 3):
        raise NotImplementedError()
    try:
        return np.linalg.svd(X, full_matrices=full_matrices)
    except np.linalg.LinAlgError:
        import scipy.linalg
        if X.ndim == 2:
            return scipy.linalg.svd(X, full_matrices=full_matrices,
                                    lapack_driver="gesvd")
        UsV_list = [
            scipy.linalg.svd(Xi, full_matrices=full_matrices,
                             lapack_driver="gesvd")
            for Xi in X
        ]
        return tuple(map(np.stack, zip(*UsV_list)))
