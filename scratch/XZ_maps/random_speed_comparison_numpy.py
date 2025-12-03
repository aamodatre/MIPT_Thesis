from time import time
from functools import partial
import numpy as np
import itertools as it

def predicate8(x, q):
    return not ((x[2]*x[4] + x[3]*x[5])-(x[0]*x[6] + x[1]*x[7]))%q == -1%q

def predicate4(x, q):
    return not (x[1]*x[2] - x[0]*x[3])%q == -1%q

qdim = 17
partial_pred4 = partial(predicate4, q = qdim)
partial_pred8 = partial(predicate8, q = qdim)

T = 2000
Nq = 512
func = partial_pred8
dims = 8 if func == partial_pred8 else 4
reps = T * Nq
typea = it.filterfalse(func, it.product(range(qdim), repeat = dims))      # iterator
sample_a = np.zeros((reps, dims), dtype = np.int16)                               # 
a = time()
xa    = np.fromiter(typea, dtype = np.dtype((np.int16, dims)))                        # np array
for nxa, _ in enumerate(range(reps)):
    sample_a[nxa] = xa[np.random.choice(xa.shape[0])]
b = time()
print(b-a)
print(sample_a.shape)
print(sample_a[sample_a.shape[0]//2])
