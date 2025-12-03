"""
script to generate anticommutation preserving maps 
corresponding to cliff(d, 2)
"""

from multiprocessing import Pool
import itertools as it
from functools import partial
import sys
import pickle
import lzma
import numpy as np


def cliff_order(d:int, N:int, sign = 1, sym = 1):
    """
    Return the order of the Clifford group Cl(d,N)

    Parameters:
        d : (int) single particle Hilbert space dimension
        N : (int) length of the Pauli string
        sign : (boolean) 0 : Remove signs on Pauli strings
                         1 : Include signs on Pauli strings
        sym  : (boolean) 0 : Compute using field arithmatic
                         1 : Compute using symplectic order
    """
    # just a sanity check function
    
    if not sym:
        nx = 3*(d-1) + 1
        nz = nx - 1 - (d-1)
        if N == 1:
            if sign:
                
                return (d ** 2) * (nx - 1) * (nz)

            else:
                return (nx - 1) * (nz)

        if sign:
            return d * ((nx ** N) - 1) * d * (nz) * (nx ** (N - 1)) * cliff_order(d, N-1, 1, 0)
            
            # return (2 * ((4**N)-1) * 2 * ((4**(N-1)) * 2)) * cliff_order(N-1,1)    
        
        else:
            return ((nx ** N) - 1) * (nz) * (nx ** (N - 1)) * cliff_order(d, N-1, 1, 0)
            
    elif sym:
        # TODO: Insert reference - that one which mentions the recursive formula
        return d**(N**2)* np.prod([d**(2*j) - 1 for j in range(1, N+1)])

def generate_anticomm_set(qdim):
    Nq_Cliff = 2                                                                        # Num. Qudits for Cliff action
    print(qdim, datatype)
    partial_pred8 = partial(predicate8, q = qdim)
    xzmaps = it.filterfalse(partial_pred8, (list(prod) for prod in it.product(range(qdim), repeat = 8)))
    # acomm = lambda x: comm_check(x[0], x[1], qdim) == (-1%qdim)               # filtering function !lambda function possibly slow
    # xzcombs = np.array(list(it.product(list(it.product(list(range(qdim)), repeat = 2*Nq_Cliff))[1:], repeat = 2)), dtype = datatype)     # generates all combintations
    # xzmaps = np.array(list(filter(acomm, xzcombs)))
    print(f"Anti-Comm Generated Cl(d = {qdim}, n = 2)\n")
    return xzmaps

def comm_check(ps1, ps2, qdim = 2):
    """
    Symplectic product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"
    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]-ps1[:N]@ps2[N:2*N])%qdim

def prime_list(n):
    out = list()
    sieve = [True] * (n+1)
    for p in range(2, n+1):
        if (sieve[p]):
            out.append(p)
            for i in range(p, n+1, p):
                sieve[i] = False
    return out

def predicate8(x, q):
    return not ((x[2]*x[4] + x[3]*x[5])-(x[0]*x[6] + x[1]*x[7]))%q == -1%q

def predicate4(x, q):
    return not (x[1]*x[2] - x[0]*x[3])%q == -1%q

# TASK: Rewrite script using iterators - DONE
# TASK: Consider importing as iterators too


# >>> cliff_order(2,1)
# 6
# >>> cliff_order(13,1)
# 2184
# >>> cliff_order(11,1)
# 1320
# >>> cliff_order(17,1)
# 4896
# >>> cliff_order(19,1)
# 6840
# >>> cliff_order(23,1)
# 12144

if __name__ == "__main__":
    # primes = np.array(prime_list(20))
    prime = int(sys.argv[1])    
    primes = np.array([prime])
    xzmap_dir = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/XZ_maps/"
    for p in primes:
        datatype = np.int16 if p > 7 else np.int8
        count = cliff_order(p,2)//cliff_order(p,1)
        xzmap_file = f"xzmaps_d{p}_n2.xz"
        xzp_iter = generate_anticomm_set(p)
        xzp = np.fromiter(xzp_iter, dtype = np.dtype((datatype, 8)), count = count).reshape(count, 2, 4)
        with lzma.open(xzmap_dir + xzmap_file, "wb") as f:
            pickle.dump(xzp, f)
    # prime = 2
    # partial_pred4 = partial(predicate4, q = prime)
    # partial_pred8 = partial(predicate8, q = prime)
    # f = it.product(range(2), repeat = 4)
    # g = it.filterfalse(partial_pred4, f)

    # now save it properly
