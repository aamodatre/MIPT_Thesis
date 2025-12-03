# Built-in python imports
import itertools

# python library imports
import numpy as np
import matplotlib.pyplot as plt

# Questions:
# 1. Identity in pauli_rand()

def pauli_rand(N:int):
    """
    Returns a uniformly sampled random N-partite Pauli operator
    """
    x = np.random.choice([0,1], 2*N) 

    while np.all(x == np.zeros(2*N, dtype = np.int8)):
        x = np.random.choice([0,1], 2*N).astype(np.int8)
    return x

def pauli_anti(ps:np.ndarray):
    """
    Returns an anticommuting pauli string
    """
    comm_dict  = { '00': ['00', '01', '10', '11'], '01': ['00', '01'], '10': ['00', '10'], '11': ['00', '11']}
    acomm_dict = { '01': ['11', '10'], '10': ['11', '01'], '11': ['01', '10']}
    
    N = ps.shape[0]//2
    rds = np.hstack((ps[:N-1], ps[N:2*N-1]))        # reduced string of N-1 operators
    lop = f'{ps[N-1]}{ps[2*N-1]}'                           # last operator in the string
    
    if N == 1:
        a,b = np.array([*np.random.choice(acomm_dict[lop])], dtype = np.int8)   
        return np.array([a, b])
    
    else:    
        rns = pauli_rand(N-1)                               # random string of N-1 operators
        acomm = comm_check(rds, rns)                        # anticommutation flag

        while not (acomm + int(lop)):                       # acomm = 0 & lop = 00 not allowed
            rns = pauli_rand(N-1)                           # generate new rns
            acomm = comm_check(rds, rns)                    # update flag


        if not acomm:                                       # commuting => add anti.
            a,b = np.array([*np.random.choice(acomm_dict[lop])], dtype = np.int8)
            
        else:                                               # anti. => add comm. 
            a,b = np.array([*np.random.choice(comm_dict[lop])], dtype = np.int8)

        return np.insert(rns.reshape(2,N-1), N-1, [a,b], axis = 1).flatten()

def comm_check(ps1, ps2):
    """
    Symplectic inner product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"

    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]+ ps1[:N]@ps2[N:2*N])%2

def Uprime(xnu:np.ndarray, znu:np.ndarray):
    """
    Unitary map satisfying Eq. A9-A12 in arXiv:1901.08092v2
    
    Parameters:
        xnu, znu : Pauli string operators @site(n = k+1) transformed by
                   the random unitary U, in C(k+1).

    Returns:
        ops_set : Unitary map sorted as [X1, X2, ... X(k+1), Z1, Z2, ... Z(k+1)]
    """
    # TODO: (possibly) include two incremental staggers to each for-loop,
    #        since the first search need not be succesful

    assert comm_check(xnu, znu), "Input Pauli strings must anticommute"

    N = xnu.shape[0]//2                 # n = k+1 qubits
    preq = N-1                          # k pairs are required.

    ops_set = np.vstack((xnu, znu))                     # Unitary U'
    for nN in range(1,2**(2*N)):                        # iterate over all binary strings \ {I}

        bin_nN = np.array([*bin(nN)[2:].zfill(2*N)], dtype = np.int8)                      # create binary array
        if np.sum([comm_check(bin_nN, ops_set[i,:]) for i in range(ops_set.shape[0])]):         # eliminate anti. ops.
            continue

        # only xk-op., which commutes with (xnu, znu), remain 

        for zN in range(nN+1,2**(2*N)):     # finding zk-op.

            bin_zN = np.array([*bin(zN)[2:].zfill(2*N)], dtype = np.int8)
            if not np.sum([comm_check(bin_zN, ops_set[i,:]) for i in range(ops_set.shape[0])]) and comm_check(bin_nN, bin_zN):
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

def cliff_rand(N:int):
    """
    Iterative sampling of a random Clifford unitary in C(k)
    Ref. https://arxiv.org/abs/1901.08092 Appendix A.c
    
    Parameters
        N : number of qubits upon which the unitary acts

    Returns
        UCliff : random Clifford Unitary
    """
    # np.random.seed(0)       # for testing

    # TODO: How can S be distinguished from identity in this notation?
    # NOTE: Transposition of the returned unitary is required before acting on stabilzers

    
    V = pauli_rand(1)                                                           # Initiate by sampling a C(1) element
    V = np.vstack((V, pauli_anti(V)))

    for j in range(1, N):
        V = np.insert(V, (j,2*j), 0, axis = 0)      # Extend the basis to include unchanged images of the next qubit 
        V = np.insert(V, (j,2*j), 0, axis = 1)
        V[j,j] = 1
        V[2*j+1,2*j+1] = 1

        xj = pauli_rand(j+1)        # random images for the next 
        zj = pauli_anti(xj)         # set of Pauli generators
        Up = Uprime(xj, zj)         # Unitary constructed to satisfy these mappings

        V = (Up@V)%2
    return V

if __name__ == "__main__":
    # np.random.seed(0)
    # commutation relations check

    YYY = np.array([*'111111'], dtype = np.int8)
    XXY = np.array([*'111001'], dtype = np.int8)
    XXZ = np.array([*'110001'], dtype = np.int8)
    XZX = np.array([*'101010'], dtype = np.int8)
    XYZ = np.array([*'110011'], dtype = np.int8)
    ZXY = np.array([*'011101'], dtype = np.int8)

    print('3-operator chains')
    print(comm_check(YYY, YYY)) # c
    print(comm_check(YYY, XXY)) # c 
    print(comm_check(XXY, XXZ)) # a
    print(comm_check(XXZ, XZX)) # c
    print(comm_check(XZX, XYZ)) # c
    print(comm_check(XYZ, ZXY)) # a

    YYYY = np.array([*'111111110'], dtype = np.int8)
    XXXY = np.array([*'111100010'], dtype = np.int8)
    XXYY = np.array([*'111100110'], dtype = np.int8)
    XXYZ = np.array([*'111000110'], dtype = np.int8)
    XZXY = np.array([*'101101010'], dtype = np.int8)
    XZYY = np.array([*'101101110'], dtype = np.int8)
    ZYXZ = np.array([*'011011010'], dtype = np.int8)

    print('4-operator chains')
    print(comm_check(YYYY, YYYY)) # c
    print(comm_check(YYYY, XXXY)) # a
    print(comm_check(XXXY, XXYY)) # a
    print(comm_check(XXYY, XXYZ)) # a
    print(comm_check(XXYZ, XZXY)) # a
    print(comm_check(XZXY, XZYY)) # a
    print(comm_check(XZYY, ZYXZ)) # c

    print('Test anticommuting strings')
    a1a = pauli_rand(1)
    a1b = pauli_rand(1)
    a1c = pauli_rand(1)
    a1d = pauli_rand(1)
    a2a = pauli_rand(2)
    a2b = pauli_rand(2)
    a2c = pauli_rand(2)
    a2d = pauli_rand(2)
    a3a = pauli_rand(3)
    a3b = pauli_rand(3)
    a3c = pauli_rand(3)
    a3d = pauli_rand(3)
    a4a = pauli_rand(4)
    a4b = pauli_rand(4)
    a4c = pauli_rand(4)
    a4d = pauli_rand(4)
    a5a = pauli_rand(5)
    a5b = pauli_rand(5)
    a5c = pauli_rand(5)
    a5d = pauli_rand(5)

    b1a = pauli_anti(a1a)
    b1b = pauli_anti(a1b)
    b1c = pauli_anti(a1c)
    b1d = pauli_anti(a1d)
    b2a = pauli_anti(a2a)
    b2b = pauli_anti(a2b)
    b2c = pauli_anti(a2c)
    b2d = pauli_anti(a2d)
    b3a = pauli_anti(a3a)
    b3b = pauli_anti(a3b)
    b3c = pauli_anti(a3c)
    b3d = pauli_anti(a3d)
    b4a = pauli_anti(a4a)
    b4b = pauli_anti(a4b)
    b4c = pauli_anti(a4c)
    b4d = pauli_anti(a4d)
    b5a = pauli_anti(a5a)
    b5b = pauli_anti(a5b)
    b5c = pauli_anti(a5c)
    b5d = pauli_anti(a5d)


    print('Anticommutation output = 1')
    print(comm_check(a1a, b1a))
    print(comm_check(a1b, b1b))
    print(comm_check(a1c, b1c))
    print(comm_check(a1d, b1d))
    print(comm_check(a2a, b2a))
    print(comm_check(a2b, b2b))
    print(comm_check(a2c, b2c))
    print(comm_check(a2d, b2d))
    print(comm_check(a3a, b3a))
    print(comm_check(a3b, b3b))
    print(comm_check(a3c, b3c))
    print(comm_check(a3d, b3d))
    print(comm_check(a4a, b4a))
    print(comm_check(a4b, b4b))
    print(comm_check(a4c, b4c))
    print(comm_check(a4d, b4d))


    # unitary multiplication check
    X1 = np.array([1,0,0,0])
    X2 = np.array([0,1,0,0])
    Z1 = np.array([0,0,1,0])
    Z2 = np.array([0,0,0,1])

    U1 = np.array([[0, 1, 0, 0],
                   [1, 1, 0, 0],
                   [0, 0, 1, 1],
                   [0, 0, 1, 0]])

    U2 = np.array([[1, 1, 0, 0],
                   [1, 1, 1, 1],
                   [1, 0, 1, 0],
                   [1, 0, 1, 1]])

    U = (U2@U1)%2

    print(f"\n{U}")

    # Uprime2 tests
    print("\nU prime test")

    Upa= Uprime(a2a, b2a)
    Upb= Uprime(a2b, b2b)
    Upc= Uprime(a2c, b2c)
    Upd= Uprime(a2d, b2d)

    print(f"\nFinal U'a = \n{Upa}")
    print(f"\nFinal U'b = \n{Upb}")
    print(f"\nFinal U'c = \n{Upc}")
    print(f"\nFinal U'd = \n{Upd}")

    # Validating Unitaries
    print("\n Validating Up unitaries")
    print(validate_unitary(Upa))
    print(validate_unitary(Upb))
    print(validate_unitary(Upc))
    print(validate_unitary(Upd))

    print("\n Validating random Cliffords")
    Uc2 = cliff_rand(2)
    Uc3 = cliff_rand(3)
    Uc4 = cliff_rand(4)
    Uc5 = cliff_rand(5)
    
    print(validate_unitary(Uc2))
    print(validate_unitary(Uc3))
    print(validate_unitary(Uc4))
    print(validate_unitary(Uc5))