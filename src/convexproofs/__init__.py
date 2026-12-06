"""Gradient descent and accelerated gradient, with machine-checkable proof steps."""
from .problems import Problem, make_quadratic, make_logistic
from .algorithms import gradient_descent, gradient_descent_backtracking, accelerated_gradient

__all__ = [
    "Problem", "make_quadratic", "make_logistic",
    "gradient_descent", "gradient_descent_backtracking", "accelerated_gradient",
]
