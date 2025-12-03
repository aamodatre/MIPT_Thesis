"""
Basic Qudit Formalism

References:
1. Sarkar 2024 : arXiv:2302.07966v2

2. Hostens 2005: arXiv:quant-ph/0408190v2
"""

# to do
# 1. DONE - Initialize qudit array
# 1. Separate function - initiate qudit array with phase - named tuple possible
# 2. DONE* - Test qudit multiplication
# 3. take a clifford example d = 2. Test multiplication and phase preservation
# 4. perform sampling of 2-qudit cliffords
# 5. perform measurements, appropriately.

#   New Tasks
# - Random sampling of clifford circuits = find maps for all generators
# - Map X1 and Z1, preserving anti-comm
# 

# Built-in python imports
import os
import itertools as it

# python library imports
import numpy as np

def prime_prop_check(d):
    x, z, w = qudit_ops(d)
    A = x
    # M = x@x@z@z@z@z
    M = x@z
    assert np.allclose(np.linalg.matrix_power(A, d), np.identity(d))
    assert np.allclose(np.linalg.matrix_power(M, d), np.identity(d))
    for i in range(d):
        L = np.linalg.matrix_power(M, i)
        print(np.allclose(L@A,w*A@L))

def qudit_ops(d):
    # set qudit dimension
    qdim = d

    # primitive root
    w = np.exp(2*np.pi*1j/qdim)

    # pauli operators
    X = np.diag(np.ones(qdim-1, dtype = np.complex128), -1)
    X[0,-1] = 1
    Z = np.diag([w**j for j in range(qdim)])

    assert np.allclose(X@Z, w**-1*Z@X)
    return X, Z, w

def pauli_rand(N:int, qdim:int = 2):
    """ 
    Generates a qudit pauli string 
    
    qdim : single qubit hilbert space dimension
    nq   : number of qubits
    """
    assert qdim < np.iinfo(np.int8).max, "\nInteger datatype insufficient\n"

    x = np.random.choice(qdim, 2*N).astype(np.int8)     
    
    while np.all(x == np.zeros(2*N, dtype = np.int8)):      # identity trivially commutes with all elements
        x = np.random.choice(qdim, 2*N)
    return x

def generate_group(qdim:int, N:int):
    """
    Generate the list of all Clifford unitaries in C(d = qdim, N)
    
    Parameters
        qdim : hilbert space dimension
        N : number of qubits

    Return
        an array of (2*N, 2*N) unitaries in binary representation
    """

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

            # defining unitaries by a complete set of images
            Umaps = np.empty(shape = (xzmaps.shape[0], 2*k, 2*k), dtype = np.int8)
            for i in range(xzmaps.shape[0]):
                Umaps[i] = Uprime(xzmaps[i,0], xzmaps[i,1], qdim)

            assert unique_unitaries(Umaps), "All U' maps must be unique" # Check performed for N = 2/3

            # determine random unitaries by multiplication
            V = np.einsum('ijk, pkl -> ipjl', Umaps ,V).reshape(Umaps.shape[0]*V.shape[0], 2*k, 2*k)%qdim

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

        # bin_nN = np.array([*bin(nN)[2:].zfill(2*N)], dtype = np.int8)                      # create binary array
        bin_nN = np.array([*i2b(nN, qdim).zfill(2*N)], dtype = np.int8)                      # create binary array
        if np.abs([comm_check(bin_nN, ops_set[i,:], qdim) for i in range(ops_set.shape[0])]).sum():         # eliminate anti. ops.
            continue

        # only xk-op., which commutes with (xnu, znu), remain 

        for zN in range(nN+1,qdim**(2*N)):     # finding zk-op.

            # bin_zN = np.array([*bin(zN)[2:].zfill(2*N)], dtype = np.int8)
            bin_zN = np.array([*i2b(zN, qdim).zfill(2*N)], dtype = np.int8)
            if not np.abs([comm_check(bin_zN, ops_set[i,:], qdim) for i in range(ops_set.shape[0])]).sum() and comm_check(bin_nN, bin_zN, qdim) == (-1%qdim):
                # IF : zk commutes with all existing U' strings
                # IF : zk anti. with the selected xk 

                preq -= 1
                ops_set = np.insert(ops_set, 0, bin_nN, axis = 0)        # sort & append new ops.
                ops_set = np.insert(ops_set, N-preq, bin_zN, axis = 0)
                break
         
        if preq == 0:
            # ops_set = np.insert(ops_set, 2*N, np.zeros(2*N +1), axis = 0)   # append a row of null phases
            # NOTE: Transposition required before action on Stabilizer
            return ops_set

    # incase of a failed search, return 0
    assert 0, "Search for U' failed\n"


def comm_check(ps1, ps2, qdim = 2):
    """
    Symplectic product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"
    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]-ps1[:N]@ps2[N:2*N])%qdim

def comm_lists(qdim:int = 2):
    """
    Return dicts of commuting and anti-commuting operators
    for a given hilbert space dimension.

    To be used in conjunction with pauli_anti()

    NOTE : disregards preserving anti-comm relations
    """

    lqs = np.array(list(it.product(range(qdim), repeat = 2)))

    comm_dict = {}
    acomm_dict = {}

    for lq in lqs:
        comm_dict[str(lq[0]) + str(lq[1])] = [] 
        acomm_dict[str(lq[0]) + str(lq[1])] = [] 
        for testq in lqs:
            
            if not comm_check(lq, testq, qdim):
                comm_dict[str(lq[0]) + str(lq[1])] += [str(testq[0]) + str(testq[1])]
            else:
                acomm_dict[str(lq[0]) + str(lq[1])] += [str(testq[0]) + str(testq[1])]
    return comm_dict, acomm_dict

def pauli_anti(ps:np.ndarray, qdim = 2):
    """
    Returns a uniformly sampled anti-commuting string
    """

    N = ps.shape[0]//2
    rds = np.hstack((ps[:N-1], ps[N:2*N-1]))                # reduced string of N-1 operators
    lop = f'{ps[N-1]}{ps[2*N-1]}'                           # last operator in the string
    if N == 1:
        a,b = np.array([*np.random.choice(acomm_dict[lop])], dtype = np.int8)   
        return np.array([a, b])
    
    else:    
        rns = pauli_rand(N-1)                               # random string of N-1 operators
        acomm = comm_check(rds, rns, qdim)                        # anticommutation flag
        while not (acomm + int(lop)):                       # acomm = 0 & lop = 00 not allowed
            rns = pauli_rand(N-1)                           # generate new rns
            acomm = comm_check(rds, rns, qdim)                    # update flag

        if not acomm:                                       # commuting => add anti.
            a,b = np.array([*np.random.choice(acomm_dict[lop])], dtype = np.int8)

        else:                                               # anti. => add comm. 
            a,b = np.array([*np.random.choice(comm_dict[lop])], dtype = np.int8)

        return np.insert(rns.reshape(2,N-1), N-1, [a,b], axis = 1).flatten()

def clipping(ps1:np.ndarray):
    """
    converts a stabilizer generating set into the Clipped Gauge.
    """
    # convert the stabilizer into clipped gauge

    N = ps1.shape[0]//2                 # num qudits

    ps1_copy = ps1.copy()
    qdim = 2

    X_half = np.arange(N)
    Z_half = np.arange(N, 2*N)
    interleaved_cols = np.empty(2*N, dtype=int)
    interleaved_cols[0::2] = X_half
    interleaved_cols[1::2] = Z_half
    psc = ps1_copy[:, interleaved_cols]

    rows_with_info = [support_info(row) for row in psc]
    sorted_rows = sorted(rows_with_info, key=lambda x: (x[0], x[1]))
    psc = np.array([row for _, _, row in sorted_rows])
    
    r, c = 0, 0  # Initialize row and column iterators
    while c < 2*N and r < 2*N:

        # Select rows with index >= r that have a nonzero in column c
        non_zero_c = np.where(psc[r:, c] != 0)[0]
        selected_rows = psc[r + non_zero_c]

        # Perform column elimination on selected rows
        if selected_rows.shape[0]:
            modified_rows = column_elimination(selected_rows,c, qdim)
            psc[r + non_zero_c] = modified_rows

        # sort by first non-zero index, then width
        rows_with_info = [support_info(row) for row in psc]
        sorted_rows = sorted(rows_with_info, key=lambda x: (x[0], x[1]))
        psc = np.array([row for _, _, row in sorted_rows])

        # Move to the next column and row
        c += 1
        r += 1
    
    r, c = 2*N - 1, 2*N - 1
    while r >= 0 and c >= 0:
        # Select rows with index <= r that have a nonzero in column c
        non_zero_c = np.where(psc[:r+1, c] != 0)[0]
        selected_rows = psc[non_zero_c]

        # If there are selected rows, apply reverse column elimination
        if selected_rows.shape[0]:
            modified_rows = reverse_column_elimination(selected_rows, c, qdim)
            psc[non_zero_c] = modified_rows
        
        # Move to the next column and row
        r -= 1
        c -= 1

    # Undoing the interleaving
    X_half_reconstructed = psc[:, 0::2]  # Columns at even indices
    Z_half_reconstructed = psc[:, 1::2]  # Columns at odd indices

    # Reconstructing the original matrix or use X_half and Z_half separately
    reconstructed_ps1_copy = np.hstack((X_half_reconstructed, Z_half_reconstructed))
    return reconstructed_ps1_copy

def support_info(row):
    nonzeros = np.nonzero(row)[0]
    if len(nonzeros) == 0:
        return (np.inf, np.inf, row)  # Treat all-zero rows as lowest priority
    first, last = nonzeros[0], nonzeros[-1]
    width = last - first + 1
    return (first, width, row)

def column_elimination(selected_rows, elim_col, qdim):
    """
    Performs pre-gaugeing column elimination over a finite field Z_qdim.
    
    Args:
        selected_rows (np.ndarray): A 2D numpy array of selected rows.
        qdim (int): Modulo value (finite field size).
    
    Returns:
        np.ndarray: The transformed selected rows after elimination.
    """
    selected_rows = selected_rows.copy()
    
    # Step 1: Label the first column and first row
    valsx = selected_rows[:, elim_col]
    firstgen = selected_rows[0].copy()
    
    # Step 2: Construct addsx using modular inverse
    addsx = ((qdim - valsx) * pow(int(valsx[0]), -1, int(qdim))) % qdim

    # Step 3: Apply the transformation
    selected_rows += np.tensordot(addsx, firstgen, axes=0)
    selected_rows %= qdim
    selected_rows[0] = firstgen

    return selected_rows

def reverse_column_elimination(selected_rows, elim_col, qdim=2):
    """
    Performs gaugeing reverse column elimination over a finite field Z_qdim.
    
    Args:
        selected_rows (np.ndarray): A 2D numpy array of selected rows.
        qdim (int): Modulo value (finite field size).
    
    Returns:
        np.ndarray: The transformed selected rows after elimination.
    """

    selected_rows = selected_rows.copy()
    
    # Step 1: Label the first column and first row
    valsx = selected_rows[:, elim_col]
    lastgen = selected_rows[-1].copy()
    
    # Step 2: Construct addsx using modular inverse
    addsx = ((qdim - valsx) * pow(int(valsx[0]), -1, int(qdim))) % qdim
    
    # Step 3: Apply the transformation
    selected_rows += np.tensordot(addsx, lastgen, axes=0)
    selected_rows %= qdim
    selected_rows[-1] = lastgen
    return selected_rows


if __name__ == "__main__":
    a = np.array([
        [0, 1, 1, 0],
        [1, 1, 1, 0],
        [0, 1, 1, 1],
        [0, 0, 1, 1]
    ])
   
    # np.random.seed(4)
    # qdim = 3
    # nq = 3

    # f = pauli_rand(nq, qdim)
    # g = pauli_rand(nq, qdim)
    # cc = comm_check(f,g, qdim)

    # # commutation relations check - qubits

    # YYY = np.array([*'111111'], dtype = np.int8)
    # XXY = np.array([*'111001'], dtype = np.int8)
    # XXZ = np.array([*'110001'], dtype = np.int8)
    # XZX = np.array([*'101010'], dtype = np.int8)
    # XYZ = np.array([*'110011'], dtype = np.int8)
    # ZXY = np.array([*'011101'], dtype = np.int8)

    # print('3-qubit-operator chains')
    # print(comm_check(YYY, YYY)) # c
    # print(comm_check(YYY, XXY)) # c 
    # print(comm_check(XXY, XXZ)) # a
    # print(comm_check(XXZ, XZX)) # c
    # print(comm_check(XZX, XYZ)) # c
    # print(comm_check(XYZ, ZXY)) # a

    # YYYY = np.array([*'111111110'], dtype = np.int8)
    # XXXY = np.array([*'111100010'], dtype = np.int8)
    # XXYY = np.array([*'111100110'], dtype = np.int8)
    # XXYZ = np.array([*'111000110'], dtype = np.int8)
    # XZXY = np.array([*'101101010'], dtype = np.int8)
    # XZYY = np.array([*'101101110'], dtype = np.int8)
    # ZYXZ = np.array([*'011011010'], dtype = np.int8)

    # print('4-qubit-operator chains')
    # print(comm_check(YYYY, YYYY)) # c
    # print(comm_check(YYYY, XXXY)) # a
    # print(comm_check(XXXY, XXYY)) # a
    # print(comm_check(XXYY, XXYZ)) # a
    # print(comm_check(XXYZ, XZXY)) # a
    # print(comm_check(XZXY, XZYY)) # a
    # print(comm_check(XZYY, ZYXZ)) # c

    # comm_dict, acomm_dict = comm_lists(qdim)

    # print(f'Test anticommuting strings : d = {qdim}')
    # a1a = pauli_rand(1, qdim)
    # a1b = pauli_rand(1, qdim)
    # a1c = pauli_rand(1, qdim)
    # a1d = pauli_rand(1, qdim)
    # a2a = pauli_rand(2, qdim)
    # a2b = pauli_rand(2, qdim)
    # a2c = pauli_rand(2, qdim)
    # a2d = pauli_rand(2, qdim)
    # a3a = pauli_rand(3, qdim)
    # a3b = pauli_rand(3, qdim)
    # a3c = pauli_rand(3, qdim)
    # a3d = pauli_rand(3, qdim)
    # a4a = pauli_rand(4, qdim)
    # a4b = pauli_rand(4, qdim)
    # a4c = pauli_rand(4, qdim)
    # a4d = pauli_rand(4, qdim)
    # a5a = pauli_rand(5, qdim)
    # a5b = pauli_rand(5, qdim)
    # a5c = pauli_rand(5, qdim)
    # a5d = pauli_rand(5, qdim)

    # b1a = pauli_anti(a1a, qdim)
    # b1b = pauli_anti(a1b, qdim)
    # b1c = pauli_anti(a1c, qdim)
    # b1d = pauli_anti(a1d, qdim)
    # b2a = pauli_anti(a2a, qdim)
    # b2b = pauli_anti(a2b, qdim)
    # b2c = pauli_anti(a2c, qdim)
    # b2d = pauli_anti(a2d, qdim)
    # b3a = pauli_anti(a3a, qdim)
    # b3b = pauli_anti(a3b, qdim)
    # b3c = pauli_anti(a3c, qdim)
    # b3d = pauli_anti(a3d, qdim)
    # b4a = pauli_anti(a4a, qdim)
    # b4b = pauli_anti(a4b, qdim)
    # b4c = pauli_anti(a4c, qdim)
    # b4d = pauli_anti(a4d, qdim)
    # b5a = pauli_anti(a5a, qdim)
    # b5b = pauli_anti(a5b, qdim)
    # b5c = pauli_anti(a5c, qdim)
    # b5d = pauli_anti(a5d, qdim)

    # print('Anticommutation output != 0')
    # print(comm_check(a1a, b1a, qdim))
    # print(comm_check(a1b, b1b, qdim))
    # print(comm_check(a1c, b1c, qdim))
    # print(comm_check(a1d, b1d, qdim))
    # print(comm_check(a2a, b2a, qdim))
    # print(comm_check(a2b, b2b, qdim))
    # print(comm_check(a2c, b2c, qdim))
    # print(comm_check(a2d, b2d, qdim))
    # print(comm_check(a3a, b3a, qdim))
    # print(comm_check(a3b, b3b, qdim))
    # print(comm_check(a3c, b3c, qdim))
    # print(comm_check(a3d, b3d, qdim))
    # print(comm_check(a4a, b4a, qdim))
    # print(comm_check(a4b, b4b, qdim))
    # print(comm_check(a4c, b4c, qdim))
    # print(comm_check(a4d, b4d, qdim))

    clipping(a)