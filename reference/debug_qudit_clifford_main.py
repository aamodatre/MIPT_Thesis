import numpy as np
import itertools as it
from tqdm import tqdm
import itertools
import os

def extendToUnitary(Xn, Zn, qdim):
    print(f"Inputs {Xn = }, {Zn = }")

    n = int(len(Xn)/2)                  # numQudits

    for i in range(n):
        # Identify first anticommuting qudit - without preserving oommutation relations
        if not comm_check(np.array([Xn[i],Xn[i+n]]),np.array([Zn[i],Zn[i+n]]), qdim) == 0:
            first = i
            break

    # DONE: setup u' templates
    Xtrans = np.zeros((n, 2*n), dtype = int)
    Xtrans[:, :n] = np.identity(n, dtype = int)
    Xtrans[first] = Xn
    Xtrans[[0, first]] = Xtrans[[first, 0]] # the first row is the initial, fixed  stabilizer

    Ztrans = np.zeros((n, 2*n), dtype = int)
    Ztrans[:, n:] = np.identity(n, dtype = int)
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
            assert qdim == 2, "Alg not calibrated for higher dimensions"

            # check among the remaining Xs
            for j in range(i, n):
                if comm_check(Xtrans[j], Ztrans[i], qdim) == -1%qdim:
                    print(f"\n\t\tZtrans[i] and Xtrans[j] anticommute, Rearrange Xtrans\n")
                    print(f"\n\t\tXtrans = \n{Xtrans}\n")
                    Xtrans[[i, j]] = Xtrans[[j, i]]
                    print(f"\n\t\tXtrans = \n{Xtrans}\n")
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
            print("\n\tWe're at the final pair => prepare the Xi string")
            print(Xtrans[0], Ztrans[0], comm_check(Xtrans[0], Ztrans[0], qdim))
            print(Xtrans[1], Ztrans[1], comm_check(Xtrans[1], Ztrans[1], qdim))

            if comm_check(Xtrans[1], Ztrans[1], qdim) != -1%qdim:
                Xtrans[1] += Xtrans[1]
                # Xtrans[1] += Ztrans[1]
                Xtrans[1] %= qdim
            
            print(Xtrans[1], Ztrans[1], comm_check(Xtrans[1], Ztrans[1], qdim))
            print(Xtrans[0], Ztrans[1], comm_check(Xtrans[0], Ztrans[1], qdim))
            print(Ztrans[0], Ztrans[1], comm_check(Ztrans[0], Ztrans[1], qdim))
            
            # DONE: make sure that Xi commutes with all Xj and Zj with j<i
            for j in range(i):
                if comm_check(Xtrans[i], Xtrans[j], qdim) != 0:
                    print("bad x")
                    for _ in range(qdim - comm_check(Xtrans[i], Xtrans[j], qdim)):
                        Xtrans[i] +=  Ztrans[j] 
                    Xtrans[i] %=  qdim

                if comm_check(Xtrans[i], Ztrans[j], qdim) != 0:
                    print("bad z")
                    for _ in range(comm_check(Xtrans[i], Ztrans[j], qdim)):
                        Xtrans[i] +=  Xtrans[j] 
                    Xtrans[i] %=  qdim

                print(Xtrans[j], Xtrans[i], comm_check(Xtrans[j], Xtrans[i], qdim))
                print(Ztrans[j], Xtrans[i], comm_check(Ztrans[j], Xtrans[i], qdim))

    Xtrans[[0,n-1]] = Xtrans[[n-1, 0]]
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

def generateAllCliffordUnitaries(n):
    '''
    Generates an array of all possible Clifford unitaries acting on n qubits. Based on the method described in the paper
    "Measurement-driven entanglement transition in hybrid quantum circuits" by Yaodong Li, Xiao Chen and Matthew P. A. Fisher.
    
    Parameters:
    ----------
    n: int
        Number of qubits of the Clifford group.
        
    Returns:
    --------
    Unitaries: array_like
        An array with all the possible Clifford unitaries acting on a system of n qubits.
        Each element in the array is a (2n)x(2n) matrix specifying the images of X_i and Z_i (for all i in [1, n]). Each
        row of specifies the image of an operator in the following order: X1, X2,..., Xn, Z1, Z2,...,Zn. 
    '''
    
    if os.path.isfile('./Random_Clifford_Unitaries_data/Unitaries' + str(n) + '.npy'):
        return np.load('./Random_Clifford_Unitaries_data/Unitaries' + str(n) + '.npy')
    elif not os.path.isdir('./Random_Clifford_Unitaries_data'):
        os.mkdir('./Random_Clifford_Unitaries_data')
        
    
    if n == 1:
        
        Unitaries = []
        binaries = map(list, itertools.product([0, 1], repeat=4)) # generates all possible arrays of 4 bits.
        for p in binaries:
            if comm_check(np.array(p[0:2]), np.array(p[2:])):
                Unitaries.append(np.array([p[0:2], p[2:]]))
        
        Unitaries = np.array(Unitaries)
        np.save('./Random_Clifford_Unitaries_data/Unitaries1.npy', Unitaries)
        
        return Unitaries
        
    else:
        Unitaries = []
        Vs = generateAllCliffordUnitaries(n-1) # all possible Vs
        V = np.zeros((2*n, 2*n), dtype = int)
        V[n-1, n-1] = 1
        V[2*n - 1, 2*n-1] = 1 #V acts trivially on qubit n
        
        binaries = map(list, itertools.product([0, 1], repeat=4*n)) # to find images of X_n and Z_n
        for p in binaries:
            if comm_check(np.array(p[0:2*n]), np.array(p[2*n:])):
                Uprime = extendToUnitary(p[0:2*n], p[2*n:], 2) # creates a unitary with the given images for X_n and Z_n
                for v in Vs:
                    V[:n-1, :n-1] = v[:n-1, :n-1]
                    V[:n-1, n:2*n-1] = v[:n-1, n-1:]
                    V[n:2*n-1, :n-1] = v[n-1:, :n-1]
                    V[n:2*n-1, n:2*n-1] = v[n-1:, n-1:]
                    Unitaries.append(np.matmul(V, Uprime) % 2) 
        
        Unitaries = np.array(Unitaries)
        np.save('./Random_Clifford_Unitaries_data/Unitaries' + str(n) + '.npy', Unitaries)
        assert unique_unitaries(Unitaries)
        return Unitaries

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
            Umaps = np.empty(shape = (xzmaps.shape[0], 2*k, 2*k), dtype = np.int8)

            for nxzm, xzm in enumerate(xzmaps):
                print(f"{nxzm = }")
                Umaps[nxzm] = extendToUnitary(*xzmaps[nxzm], qdim)
            V = np.einsum('ijk, pkl -> ipjl', V, Umaps).reshape(Umaps.shape[0]*V.shape[0], 2*k, 2*k)%qdim
            assert unique_unitaries(V), "All Clifford Cl(d,N) maps must be unique"
        return V

def unique_unitaries(Umaps:np.ndarray):
    """
    Checks whether all the Clifford unitaries maps in an array are unique.
    
    Return
        1 if True
    """
    num_equal = 0
    for i in tqdm(range(Umaps.shape[0])):
        for j in range(i+1, Umaps.shape[0]):
                if np.all(Umaps[i] == Umaps[j]):
                    assert 0, f"replica found {i, j}"
    return True

def i2b(n, b):
    """
    integer to base-b converter
    """
    bi = ''
    while n:
            bi+=str(n%b)
            n//=b
    return bi[::-1]


if __name__ == "__main__":
    qdim = 2
    k = 2
    # acomm = lambda x: comm_check(x[0], x[1], qdim) == (-1%qdim)            # filtering function !lambda function possibly slow
    # xzcombs = np.array(list(it.product(list(it.product(list(range(qdim)), repeat = 2*k))[1:], repeat = 2)))     # generates all combintations
    # xzmaps = np.array(list(filter(acomm, xzcombs)))                                                             # retain anti. combinations

    # for nm, m in enumerate(xzmaps):
    #     print(nm)
    #     extendToUnitary(*m, qdim)
    #     if nm == 5:
    #         break

    generate_group(2,2)

        #  Tasks:
        #   1. Import code from qudit clifford group. 
        #   2. write a script that accurate samples cliff 2,2
        #   3. test the uniqueness of cliff 2,2
        #   4. justify why changes are made for d = 3
        #   5. generate cliffords 3,2
        #   6. test uniqueness of cliff 3,2
        #   7. if successful, generate cliff 5,2