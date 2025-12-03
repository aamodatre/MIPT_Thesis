"""
(Adopted) Script to generate 

"""

# python imports
import itertools as it
import os
import sys
import lzma
import pickle

# library imports
import numpy as np
from tqdm import tqdm

def extendToUnitary(Xn, Zn, qdim):
    n = int(len(Xn)/2)                  # numQudits

    for i in range(n):
        # Identify first anticommuting qudit - without preserving oommutation relations
        if not comm_check(np.array([Xn[i],Xn[i+n]]),np.array([Zn[i],Zn[i+n]]), qdim) == 0:
            first = i
            break

    Xtrans = np.zeros((n, 2*n), dtype = np.int8)
    Xtrans[:, :n] = np.identity(n, dtype = np.int8)
    Xtrans[first] = Xn
    Xtrans[[0, first]] = Xtrans[[first, 0]] # the first row is the initial, fixed  stabilizer

    Ztrans = np.zeros((n, 2*n), dtype = np.int8)
    Ztrans[:, n:] = np.identity(n, dtype = np.int8)
    Ztrans[first] = Zn
    Ztrans[[0, first]] = Ztrans[[first, 0]] # the first row is the initial, fixed  stabilizer

    for i in range(1, n): 

        # make sure that Zi commutes with all Xj and Zj with j<i
        for j in range(i):
            if comm_check(Ztrans[i], Xtrans[j], qdim) != 0:
                for _ in range(qdim - comm_check(Ztrans[i], Xtrans[j], qdim)):
                    Ztrans[i] +=  Ztrans[j] 
                Ztrans[i] %=  qdim

            if comm_check(Ztrans[i], Ztrans[j], qdim) != 0:
                for _ in range(comm_check(Ztrans[i], Ztrans[j], qdim)):
                    Ztrans[i] +=  Xtrans[j] 
                Ztrans[i] %=  qdim
    
            if not comm_check(Ztrans[i], Ztrans[j], qdim) == 0 or not comm_check(Ztrans[i], Xtrans[j], qdim) == 0:
                assert 0, "Zi commutation check failure"

        # find a row that does not commute with Zi, and call it Xi
        foundPair = False
        numRemaining = (n-1)-i

        if numRemaining:
            assert qdim == 2, "Alg not calibrated for generating Clifford gates Cl (d>2 AND nq >=3)"

            # check among the remaining Xs
            for j in range(i, n):
                if comm_check(Xtrans[j], Ztrans[i], qdim) == -1%qdim:
                    Xtrans[[i, j]] = Xtrans[[j, i]]
                    foundPair = True
                    break

                    # if not found, check among remaining Zs
            if not foundPair:
                for j in range(i+1, n):
                    if comm_check(Ztrans[i], Ztrans[j], qdim) == -1%qdim:
                        Ztrans[j] = (Ztrans[j] + Xtrans[i]) % 2
                        Xtrans[i] = (Ztrans[j] + Xtrans[i]) % 2
                        Ztrans[j] = (Ztrans[j] + Xtrans[i]) % 2 # to exchange rows
                        foundPair = True
                        break
    
            if not foundPair:
                raise ValueError("Error in the construction of the unitary")

        else:
            while comm_check(Xtrans[i], Ztrans[i], qdim) != -1%qdim:
                Xtrans[i] += Xtrans[i]
                Xtrans[i] %= qdim

            # make sure that Xi commutes with all Xj and Zj with j<i
            for j in range(i):
                if comm_check(Xtrans[i], Xtrans[j], qdim) != 0:
                    for _ in range(qdim - comm_check(Xtrans[i], Xtrans[j], qdim)):
                        Xtrans[i] +=  Ztrans[j] 
                    Xtrans[i] %=  qdim

                if comm_check(Xtrans[i], Ztrans[j], qdim) != 0:
                    for _ in range(comm_check(Xtrans[i], Ztrans[j], qdim)):
                        Xtrans[i] +=  Xtrans[j] 
                    Xtrans[i] %=  qdim

    Xtrans[[0,n-1]] = Xtrans[[n-1, 0]]          # arrange according to basis
    Ztrans[[0,n-1]] = Ztrans[[n-1, 0]]
    
    return np.concatenate((Xtrans, Ztrans))

def comm_check(ps1, ps2, qdim = 2):
    """
    Symplectic product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"
    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]-ps1[:N]@ps2[N:2*N])%qdim

def generate_group(qdim:int, N:int):
    """
    Generate the list of all Clifford unitaries in C(d = qdim, N)
    
    Parameters
        qdim : hilbert space dimension
        N : number of qubits

    Return
        an array of (2*N, 2*N) unitaries in binary representation
    """
    print(f"Generating Cl({qdim}, {N})")
    acomm = lambda x: comm_check(x[0], x[1], qdim) == (-1%qdim)            # filtering function !lambda function possibly slow

    k = 1                           # counter
    xzcombs = np.array(list(it.product(list(it.product(list(range(qdim)), repeat = 2*k))[1:], repeat = 2)), dtype = np.int8)     # generates all combintations
    xzmaps = np.array(list(filter(acomm, xzcombs)))                                                             # retain anti. combinations

    if k == N:
        return xzmaps       # 1-qubit unitaries
    
    else:                   # recursive loop for more qubits
        V = xzmaps
        while k != N:
            # basis extension
            V = np.insert(V, (k,2*k), 0, axis = 1)
            V = np.insert(V, (k,2*k), 0, axis = 2)
            V[:,k,k] = 1
            V[:,2*k+1,2*k+1] = 1
            
            # increment
            k += 1
        
            # images for new qubit
            xzcombs = np.array(list(it.product(list(it.product(list(range(qdim)), repeat = 2*k))[1:], repeat = 2)))
            xzmaps = np.array(list(filter(acomm, xzcombs)))

            Vnew = []
            Umaps = np.empty(shape = (xzmaps.shape[0], 2*k, 2*k), dtype = np.int8)

            for nxzm, xzm in enumerate(xzmaps):
                if nxzm%500000 == 0:
                    print(f"{nxzm = }")
                Umaps[nxzm] = extendToUnitary(*xzmaps[nxzm], qdim)
            V = np.einsum('ijk, pkl -> ipjl', V, Umaps).reshape(Umaps.shape[0]*V.shape[0], 2*k, 2*k)%qdim           # TODO
            assert unique_unitaries(V, qdim, N), "All Clifford Cl(d,N) maps must be unique"
        return V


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


def unique_unitaries(Umaps:np.ndarray, qdim:int, N:int):
    """
    Checks whether all the Clifford unitaries maps in an array are unique.
    
    Return
        1 if True
    """
    counts = np.unique(Umaps, axis = 0, return_counts=True)[1]
    assert counts.shape[0] == cliff_order(qdim, N)
    return 1 in set(counts) and len(set(counts))

if __name__ == "__main__":

    cliffdir = "/home/t30/all/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/cliff_Alg_Ali/"
    qdim = int(sys.argv[1])
    nq = int(sys.argv[2])
    cliff_dn = generate_group(qdim, nq)
    # np.save(cliffdir + f"cliff_d{qdim}_n{nq}_Alg_Ali", cliff_dn)
    # np.savez_compressed(cliffdir + f"cliff_d{qdim}_n{nq}_Alg_Ali", cliff=cliff_dn)
    with lzma.open(cliffdir + f"cliff_d{qdim}_n{nq}_Alg_Ali.xz", "wb") as f:
        pickle.dump(cliff_dn, f)
    print(f"generated cliffs {qdim} {nq}")