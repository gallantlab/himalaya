from ._solvers import solve_weighted_kernel_ridge_gradient_descent
from ._solvers import solve_weighted_kernel_ridge_conjugate_gradient
from ._solvers import solve_weighted_kernel_ridge_neumann_series
from ._solvers import solve_weighted_kernel_ridge_eigenvalues
from ._solvers import solve_kernel_ridge_eigenvalues
from ._solvers import solve_kernel_ridge_gradient_descent
from ._solvers import solve_kernel_ridge_conjugate_gradient
from ._solvers import KERNEL_RIDGE_SOLVERS
from ._solvers import WEIGHTED_KERNEL_RIDGE_SOLVERS
from ._hyper_gradient import solve_multiple_kernel_ridge_hyper_gradient
from ._hyper_gradient import MULTIPLE_KERNEL_RIDGE_SOLVERS
from ._nested_cv import solve_multiple_kernel_ridge_nested_cv
from ._nested_cv import solve_kernel_ridge_nested_cv
from ._nested_cv import solve_kernel_ridge_nested_cv_svd
from ._nested_cv import MULTIPLE_KERNEL_RIDGE_NESTED_CV_SOLVERS
from ._nested_cv import KERNEL_RIDGE_NESTED_CV_SOLVERS
from ._random_search import solve_multiple_kernel_ridge_random_search
from ._random_search import generate_dirichlet_samples
from ._random_search import solve_kernel_ridge_cv_eigenvalues
from ._random_search import solve_kernel_ridge_cv_svd
from ._random_search import KERNEL_RIDGE_CV_SOLVERS
from ._predictions import predict_weighted_kernel_ridge
from ._predictions import predict_and_score_weighted_kernel_ridge
from ._predictions import primal_weights_kernel_ridge
from ._predictions import primal_weights_weighted_kernel_ridge
from ._sklearn_api import KernelRidge
from ._sklearn_api import KernelRidgeCV
from ._sklearn_api import KernelRidgeNestedCV
from ._sklearn_api import MultipleKernelRidgeCV
from ._sklearn_api import MultipleKernelRidgeNestedCV
from ._sklearn_api import WeightedKernelRidge
from ._kernels import PAIRWISE_KERNEL_FUNCTIONS
from ._kernels import linear_kernel
from ._kernels import polynomial_kernel
from ._kernels import rbf_kernel
from ._kernels import sigmoid_kernel
from ._kernels import cosine_similarity_kernel
from ._kernels import KernelCenterer
from ._kernelizer import Kernelizer
from ._kernelizer import ColumnKernelizer
from ._kernelizer import make_column_kernelizer

__all__ = [
    # kernel ridge solvers
    "solve_weighted_kernel_ridge_gradient_descent",
    "solve_weighted_kernel_ridge_conjugate_gradient",
    "solve_weighted_kernel_ridge_neumann_series",
    "solve_weighted_kernel_ridge_eigenvalues",
    "solve_kernel_ridge_cv_eigenvalues",
    "solve_kernel_ridge_cv_svd",
    "solve_kernel_ridge_nested_cv",
    "solve_kernel_ridge_nested_cv_svd",
    "solve_kernel_ridge_eigenvalues",
    "solve_kernel_ridge_gradient_descent",
    "solve_kernel_ridge_conjugate_gradient",
    "KERNEL_RIDGE_SOLVERS",
    "KERNEL_RIDGE_CV_SOLVERS",
    "KERNEL_RIDGE_NESTED_CV_SOLVERS",
    "WEIGHTED_KERNEL_RIDGE_SOLVERS",
    # multiple kernel ridge solvers
    "MULTIPLE_KERNEL_RIDGE_SOLVERS",
    "MULTIPLE_KERNEL_RIDGE_NESTED_CV_SOLVERS",
    "solve_multiple_kernel_ridge_hyper_gradient",
    "solve_multiple_kernel_ridge_random_search",
    "solve_multiple_kernel_ridge_nested_cv",
    # helpers
    "generate_dirichlet_samples",
    "predict_weighted_kernel_ridge",
    "predict_and_score_weighted_kernel_ridge",
    "primal_weights_kernel_ridge",
    "primal_weights_weighted_kernel_ridge",
    # scikit-learn API
    "KernelRidge",
    "KernelRidgeCV",
    "KernelRidgeNestedCV",
    "MultipleKernelRidgeCV",
    "MultipleKernelRidgeNestedCV",
    "WeightedKernelRidge",
    # kernels
    "PAIRWISE_KERNEL_FUNCTIONS",
    "linear_kernel",
    "polynomial_kernel",
    "rbf_kernel",
    "sigmoid_kernel",
    "cosine_similarity_kernel",
    "KernelCenterer",
    # kernelizers
    "Kernelizer",
    "ColumnKernelizer",
    "make_column_kernelizer",
]
