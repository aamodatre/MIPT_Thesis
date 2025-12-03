"""
Script to generate all the elements 
of the N-partite Clifford group C(N)
"""

# python imports
import os
import itertools as it

# python library imports
import numpy as np

def cliff_order(d, N, sym = 1, sign = 1):
    """
    Return the order of the Clifford group C(N)

    Parameters:
        N : (int) length of the Pauli string
        sign : (boolean) 0 : Remove signs on Pauli strings
                         1 : Include signs on Pauli strings
    """
    # just a sanity check function
    if not sym:
            
        if N == 1:
            if sign:
                return 2 * ((4**N)-1) * 2 * ((4**(N-1)) * 2)    
        
            else:
                return (4**N-1) * (4**(N-1) * 2)

        if sign:
            return (2 * ((4**N)-1) * 2 * ((4**(N-1)) * 2)) * cliff_order(N-1,1)    
        
        else:
            return ((4**N-1) * (4**(N-1) * 2)) * cliff_order(N-1,0)
    
    elif sym:
        # print(f"{d},{N}")
        # TODO: Insert reference - that one which mentions the recursive formula
        return d**(N**2  + 2*N)* np.prod([d**(2*j) - 1 for j in range(1, N+1)])

def return_Unitary(op_pair:np.ndarray, xstagger:int = 0, zstagger:int = 0):
    """
    Returns a systematically constructed unitary matrix, in the basis of the generators of the Pauli group

    Parameters
        op_pair : pair of anti-commuting Pauli strings
        xstagger : 
        zstagger : 
    Return
        an array of (2*N, 2*N) unitaries in binary representation

    """

    assert comm_check(op_pair[0], op_pair[1], qdim) == (-1%2), "Input Pauli strings must anticommute"

    N = op_pair.shape[-1]//2                # k+1 qubits
    preq = N-1                              # searching k pairs

    for xN in range(1,2**(2*N)):                                                # iterate over all binary strings \ {I}
        bin_xN = np.array([*bin(xN)[2:].zfill(2*N)], dtype = np.int8)           # binary array
     
        if np.sum([comm_check(bin_xN, op_pair[i,:]) for i in range(op_pair.shape[0])]):         # eliminate anti. ops.
            # only xk-op., which commutes with (xnu, znu), remain
            continue
        
        if xstagger:
            xstagger -= 1
            continue

        for zN in range(1,2**(2*N)):                                            # finding zk-op.
            bin_zN = np.array([*bin(zN)[2:].zfill(2*N)], dtype = np.int8)

            if not np.sum([comm_check(bin_zN, op_pair[i,:]) for i in range(op_pair.shape[0])]) and comm_check(bin_xN, bin_zN):
                # IF : zk commutes with all existing U' strings
                # IF : zk anti. with the selected xk

                if zstagger:
                    zstagger -= 1
                    continue

                preq -= 1
                op_pair = np.insert(op_pair, 0, bin_xN, axis = 0)        # sort & append new ops.
                op_pair = np.insert(op_pair, N-preq, bin_zN, axis = 0)
                break

            if np.all(bin_zN == np.ones(2*N)):
                return 0

        if preq == 0:
            return op_pair          # NOTE: Transposition required before action on Stabilizer

        assert np.any(bin_xN != np.ones(2*N, dtype = np.int8)), "End of x-bin. Unitary search failed."

def generate_group(N:int):
    """
    Generate the list of all Clifford unitaries in C(N)
    
    Parameters
        N : number of qubits

    Return
        an array of (2*N, 2*N) unitaries in binary representation
    """

    acomm = lambda x: comm_check(x[0], x[1])            # filtering function !lambda function possibly slow

    k = 1       # counter
    xzcombs = np.array(list(it.product(list(it.product([0,1], repeat = 2*k))[1:], repeat = 2)))     # generates all combintations
    xzmaps = np.array(list(filter(acomm, xzcombs)))                                                 # retain anti. combinations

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
            xzcombs = np.array(list(it.product(list(it.product([0,1], repeat = 2*k))[1:], repeat = 2)))
            xzmaps = np.array(list(filter(acomm, xzcombs)))

            Vnew = []
            for nxzm, xzm in enumerate(xzmaps):

                construct_unitary = True
                xstagger = 0
                zstagger = 0

                while construct_unitary:
                    test_map = return_Unitary(xzmaps[nxzm].copy(), xstagger, zstagger)

                    if np.all(test_map == 0):
                        xstagger += 1
                        zstagger = 0
                        continue

                    elif not np.sum([np.all((test_map@v)%2 == vnew) for v in V for vnew in Vnew]):
                        construct_unitary = False
                    
                    else:
                        zstagger += 1 
                
                for v in V:
                    Vnew.append((test_map@v)%2)

            V =  np.array(Vnew, dtype = np.int8)
            assert unique_unitaries(V), "All Clifford Cl(N) maps must be unique"            
        return V

def unique_unitaries(Umaps:np.ndarray):
    """
    Checks whether all the unitaries in an array are unique.
    
    Return
        1 if True
    """
    num_equal = 0
    for i in range(Umaps.shape[0]):
        for j in range(i+1, Umaps.shape[0]):
                num_equal += np.sum(np.all(Umaps[i] == Umaps[j]))
    return not num_equal

def validate_unitary(U:np.ndarray):
    """
    Check (anti-) commutation relations between all generator images in a unitary

    Parameters
        U : (Clifford) Unitary represented by its action on Pauli generators

    Return
        boolean : 0 if unitary test fails, 1 upon success
    """

    N = U.shape[0]//2
    anti = 0
    comm = 0
    for j in range(N):
        anti += comm_check(U[j,:], U[N+j,:])
    
    for i in range(N):
        for j in range(i+1,2*N):
            if j == i+N:
                continue
            comm += comm_check(U[i,:], U[j,:])
    
    if anti == N and comm == 0:
        return 1
    else:
        return 0


def comm_check(ps1, ps2):
    """
    Symplectic inner product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"

    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]+ ps1[:N]@ps2[N:2*N])%2

if __name__ == "__main__":

    if not "cliff2.npy" in os.listdir():
        p2 = generate_group(2)
        np.save("cliff2", p2)

    # if not "cliff3.npy" in os.listdir():
    #     p3 = generate_group(3)
    #     np.save("cliff3", p3)

    cliff2 = np.load("../scratch/cliff2.npy")

    # cliff2T = np.array([j.T for j in cliff2])
    # count = 0
    # for k in cliff2T:
    #     if k in cliff2:
    #         count += 1

    # count = 0
    # for ni, i in enumerate(p2):
    #     for nj, j in enumerate(p2):
    #         if np.all(j == i):
    #             print(count, ni, nj)
    #             count += 1