from functools import partial
import numpy as np
import itertools as it
from time import time

def predicate8(x, q):
    return not ((x[2]*x[4] + x[3]*x[5])-(x[0]*x[6] + x[1]*x[7]))%q == -1%q

def predicate4(x, q):
    return not (x[1]*x[2] - x[0]*x[3])%q == -1%q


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


qdim = 17
partial_pred4 = partial(predicate4, q = qdim)
partial_pred8 = partial(predicate8, q = qdim)

T = 2000
Nq = 512
func = partial_pred8
dims = 8 if func == partial_pred8 else 4
reps = T * Nq
random_range = cliff_order(qdim, 2)// cliff_order(qdim, 1)
typeb = it.filterfalse(func, it.product(range(qdim), repeat = dims))      # iterator
sample_b = np.zeros((reps, dims), dtype = np.int16)                               # 
a = time()
typebtee = it.tee(typeb,reps)
for nxb, _ in enumerate(range(reps)):
    f = np.random.choice(random_range)
    k = (next(typebtee[nxb]) for _ in range(f))
    k = np.array(list(k))
    sample_b[nxb] = next(typebtee[nxb])
b = time()
print(b-a)
print(sample_b.shape)
print(sample_b[sample_b.shape[0]//2])