"""
Script to generate all the elements 
of the N-partite Clifford group C(N)
"""

# python imports
import os
import itertools as it

# python library imports
from tqdm import tqdm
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
    
def return_Unitary(op_pair:np.ndarray, qdim:int, xstagger:int = 0, zstagger:int = 0):
    """
    description

    Return
        an array of (2*N, 2*N) unitaries in binary representation

    """
    assert comm_check(op_pair[0], op_pair[1], qdim) == (-1%qdim), "Input Pauli strings must anticommute"
    
    N = op_pair.shape[-1]//2                # k+1 qubits
    preq = N-1                              # searching k pairs

    for xN in range(1,qdim**(2*N)):         # iterate over all strings \ {I}
        bin_xN = np.array([*i2b(xN, qdim).zfill(2*N)], dtype = np.int8)                         # create binary array
            
        if np.abs([comm_check(bin_xN, op_pair[i,:], qdim) for i in range(op_pair.shape[0])]).sum():         # eliminate anti. ops.
            continue
        
        if xstagger:
            xstagger -= 1
            continue

        for zN in range(1,qdim**(2*N)):     # finding zk-op.
            bin_zN = np.array([*i2b(zN, qdim).zfill(2*N)], dtype = np.int8)                     # create binary array
            if comm_check(bin_xN, bin_zN, qdim) == (-1%qdim) and not np.abs([comm_check(bin_zN, op_pair[i,:], qdim) for i in range(op_pair.shape[0])]).sum():
                # IF : zk commutes with all existing U' strings
                # IF : zk anti. with the selected xk 

                if zstagger:
                    zstagger -= 1
                    continue
                
                preq -= 1
                op_pair = np.insert(op_pair, 0, bin_xN, axis = 0)        # sort & append new ops.
                op_pair = np.insert(op_pair, N-preq, bin_zN, axis = 0)
                break

            if np.all(bin_zN == (qdim-1) * np.ones(2*N)):
                return "x", 0

        if preq == 0:
            return "z", op_pair      # NOTE: Transposition required before action on Stabilizer

        assert np.any(bin_xN != (qdim - 1) * np.ones(2*N, dtype = np.int8)), "End of x-bin. Unitary search failed."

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
    xzcombs = np.array(list(it.product(list(it.product(list(range(qdim)), repeat = 2*k))[1:], repeat = 2)))     # generates all combintations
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
            for nxzm, xzm in tqdm(enumerate(xzmaps)):
                test_map = Uprime(*xzmaps[nxzm].copy(), qdim)
                for v in V:
                    Vnew.append((v@test_map)%qdim)

            V = np.array(Vnew, dtype = np.int8)
            assert unique_unitaries(V, qdim, N), "All Clifford Cl(d,N) maps must be unique"
        return V
    
def unique_unitaries(Umaps:np.ndarray, qdim:int, N:int):
    """
    Checks whether all the Clifford unitaries maps in an array are unique.
    
    Return
        1 if True
    """

    counts = np.unique(Umaps, axis = 0, return_counts=True)[1]
    assert counts.shape[0] == cliff_order(qdim, N)
    return 1 in set(counts) and len(set(counts))

def i2b(n, b):
    """
    integer to base-b converter
    """
    bi = ''
    while n:
            bi+=str(n%b)
            n//=b
    return bi[::-1]


def Uprime(xnu:np.ndarray, znu:np.ndarray, qdim:int):
    """
    Unitary map satisfying Eq. A9-A12 in arXiv:1901.08092v2

    Parameters:
        xnu, znu : Pauli string operators @site(n = k+1) transformed by
                   the random unitary U, in C(k+1).

    Returns:
        ops_set : Unitary map, sorted as [X1, X2, ... X(k+1), Z1, Z2, ... Z(k+1)]
    """
    # TODO: (possibly) include two incremental staggers to each for-loop,
    #        since the first search need not be succesful

    assert comm_check(xnu, znu, qdim) == (-1%qdim), "Input Pauli strings must anticommute"

    N = xnu.shape[0]//2                 # n = k+1 qubits
    preq = N-1                          # k pairs are required.

    ops_set = np.vstack((xnu, znu))                     # Unitary U'
    for nN in range(1,qdim**(2*N)):                        # iterate over all strings \ {I}

        if preq == 0:
            # ops_set = np.insert(ops_set, 2*N, np.zeros(2*N +1), axis = 0)   # append a row of null phases
            # NOTE: Transposition required before action on Stabilizer
            return ops_set

        bin_nN = np.array([*i2b(nN, qdim).zfill(2*N)], dtype = np.int8)                      # create binary array
        if np.abs([comm_check(bin_nN, ops_set[i,:], qdim) for i in range(ops_set.shape[0])]).sum():         # eliminate anti. ops.
            continue

        # only xk-op., which commutes with (xnu, znu), remain 

        for zN in range(nN+1,qdim**(2*N)):     # finding zk-op.

            # if not np.abs([comm_check(bin_zN, ops_set[i,:], qdim) for i in range(ops_set.shape[0])]).sum() and comm_check(bin_nN, bin_zN, qdim) == (-1%qdim):
            
            bin_zN = np.array([*i2b(zN, qdim).zfill(2*N)], dtype = np.int8)
            if comm_check(bin_nN, bin_zN, qdim) == (-1%qdim) and not np.abs([comm_check(bin_zN, ops_set[i,:], qdim) for i in range(ops_set.shape[0])]).sum():
                # IF : zk commutes with all existing U' strings
                # IF : zk anti. with the selected xk 

                preq -= 1
                ops_set = np.insert(ops_set, 0, bin_nN, axis = 0)        # sort & append new ops.
                ops_set = np.insert(ops_set, N-preq, bin_zN, axis = 0)
                break


    # incase of a failed search, return 0
    assert 0, "Search for U' failed\n"

def validate_unitary(U:np.ndarray, qdim: int):
    """
    Check (anti-) commutation relations between all generator images in a single Clifford unitary

    Parameters
        U : (Clifford) Unitary represented by its action on Pauli generators

    Return
        boolean : 0 if unitary test fails, 1 upon success
    """

    N = U.shape[0]//2
    anti = 0
    comm = 0
    for j in range(N):
        anti += comm_check(U[j,:], U[N+j,:], qdim)          # TODO: consider making this an += abs() function 
    
    for i in range(N):
        for j in range(i+1,2*N):
            if j == i+N:
                continue
            comm += comm_check(U[i,:], U[j,:], qdim)
    
    if anti == (-1%qdim)*N and comm == 0:
        return 1
    else:
        return 0
    
def comm_check(ps1, ps2, qdim = 2):
    """
    Symplectic product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"
    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]-ps1[:N]@ps2[N:2*N])%qdim


if __name__ == "__main__":
    pass
    # cliff_d3_n2 = generate_group(3,2)
    # np.save("cliff_d3_n2_test1", cliff_d3_n2)

    # if not "cliff_d2_n2.npy" in os.listdir():
    #     cliff_d2_n2 = generate_group(2,2)
    #     np.save("cliff_d2_n2", cliff_d2_n2)
    
    # else:
    #     cliff_d2_n2 = np.load("../scratch/cliff_d2_n2.npy")

    # if not "cliff_d3_n2.npy" in os.listdir():
    #     cliff_d3_n2 = generate_group(3,2)
    #     np.save("cliff_d3_n2", cliff_d3_n2)

    # else:
    #     cliff_d3_n2 = np.load("../scratch/cliff_d3_n2.npy") 

    # if not "cliff_d5_n2.npy" in os.listdir():
    #     cliff_d5_n2 = generate_group(5,2)
    #     np.save("cliff_d5_n2", cliff_d5_n2)

    # else:
    #     cliff_d5_n2 = np.load("../scratch/cliff_d5_n2.npy") 


    # if not "cliff_d7_n2.npy" in os.listdir():
    #     cliff_d7_n2 = generate_group(7,2)
    #     np.save("cliff_d7_n2", cliff_d7_n2)

    # else:
    #     cliff_d7_n2 = np.load("../scratch/cliff_d7_n2.npy") 

    # val22 = np.sum([validate_unitary(cliff_d2_n2[u], 2) for u in range(cliff_d2_n2.shape[0])])
    # val32 = np.sum([validate_unitary(cliff_d3_n2[u], 3) for u in range(cliff_d3_n2.shape[0])])

    # cliff_d2_n2 = generate_group(2,2)

    # c2 = np.load("cliff_d2_n2.npy")