from scipy.optimize import newton
import numpy as np
# Derivative of the inequality function with respect to p
def inequality_derivative(p, d):
    if p <= 0 or p >= 1:
        return np.inf
    term1 = np.log((d**2 - 1) * ((1 - p)/p))
    term2 = p * ((-1/(1 - p)) - 1/p)
    return term1 + term2 - (1/(1 - p))

def inequality_function(p, d):
    if p <= 0 or p >= 1:
        return np.inf
    lhs = p * np.log((d**2 - 1) * ((1 - p)/p))
    rhs = np.log((1 - p) * d)
    return lhs - rhs

# Newton-Raphson method to solve for p
def compute_upper_bound_newton(d, p0=0.1):
    try:
        root = newton(func=inequality_function, fprime=inequality_derivative, x0=p0, args=(d,), tol=1e-8, maxiter=100)
        if 0 < root < 1:
            return root
        else:
            return None
    except (RuntimeError, OverflowError):
        return None

d_vals = np.array([2, 3, 5, 7, 11, 13, 99, 997])
# Compute upper bounds using Newton-Raphson
p_bounds_newton = [compute_upper_bound_newton(d, p0=0.18) for d in d_vals]

