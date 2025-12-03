# Re-import necessary libraries after code execution state reset
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# Define the inequality function
def inequality_function(p, d):
    if p <= 0 or p >= 1:
        return np.inf
    lhs = p * np.log((d**2 - 1) * ((1 - p)/p))
    rhs = np.log((1 - p) * d)
    return lhs - rhs

# Function to compute upper bound for a given d
def compute_upper_bound(d):
    try:
        p_root = brentq(inequality_function, 1e-6, 1 - 1e-6, args=(d,))
        return p_root
    except ValueError:
        return None

# Generate values for d
d_vals = np.array([2, 3, 5, 7, 11, 13, 99, 997])
p_bounds = [compute_upper_bound(d) for d in d_vals]