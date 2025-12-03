import numpy as np
from scipy.optimize import bisect
import matplotlib.pyplot as plt


from scipy.optimize import curve_fit
from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)
from matplotlib.legend_handler import HandlerLine2D


# for optimizing nu
from scipy.interpolate import interp1d
from scipy.optimize import minimize, Bounds


# Define the inequality function:
# f(p) = LHS - RHS <= 0
def inequality_function(p, d):
    if p <= 0 or p >= 1:
        return np.inf  # log(0) or division by 0 is invalid
    lhs = p * np.log(d**2 - 1) + (p - 1) * np.log(1 - p) - p * np.log(p)
    rhs = np.log(d)
    return lhs - rhs

# Choose a value of d
d_vals = np.array([2, 3, 5, 7, 11, 13])  # You can change this to any value > 1

# Find the value of p in (0, 1) that satisfies the inequality
# That is, find root of f(p) = 0 and solution is p such that f(p) <= 0


def find_root(d_val):# Plot the function to identify the root range
    p_vals = np.linspace(0.01, 0.99, 500)
    f_vals = [inequality_function(p, d_val) for p in p_vals]

    # Now find the root where inequality_function(p) = 0
    # We need to find an interval where the function changes sign
    p_lower, p_upper = 0.01, 0.99
    root = bisect(inequality_function, p_lower, p_upper, args=(d_val,), xtol=1e-8)
    return root

roots = np.array([find_root(d_val) for d_val in d_vals])


def final_Pc():
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 25
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    slopes = np.array([1.25, 0.93, 0.73, 0.79, 0.8, 0.8])
    intercept = np.array([0.5,0.5,0.5,0.4,0.4,0.4])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 6

    fig, ax = plt.subplots(1, 1, figsize = (8, 6), constrained_layout = True)
    ax.scatter(qdims, Pcs, s = scatter_s, color = "k")
    ax.plot(qdims, Pcs, color = "k", label = "Cliff RQC")
    ax.scatter(d_vals, roots, s = scatter_s, color = "r")
    ax.plot(d_vals, roots, color = "r", label = "QEC bound")
    ax.set_ylim(0,0.8)

    [x.set_linewidth(linewidth) for x in ax.spines.values()]

    ax.grid(which='major', color='black', linestyle=':', alpha = 0.2)  # Major grid
    ax.grid(which='minor', color='gray', linestyle=':', alpha = 0.2)  # Minor grid

    ax.tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
    ax.tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
    ax.tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
    ax.tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

    ax.xaxis.set_minor_locator(AutoMinorLocator(10))
    ax.yaxis.set_minor_locator(AutoMinorLocator(10))
    ax.set_ylabel(f"$p_c$\n", fontsize = headsize, labelpad = 5)
    ax.set_xlabel("\nq", fontsize = headsize, labelpad = 5)
    ax.set_xticks(qdims, qdims)
    ax.legend(fontsize = fontsize)
    ax.axhline(0.5, linestyle=':', linewidth=linewidth, color = "black")
    fig.savefig("PPT_LCFD_PcQ.png")
    plt.show()


final_Pc()