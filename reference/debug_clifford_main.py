#!/usr/bin/env python
# without the sign of the stabilizers

import numpy as np
import itertools
import os

def doesCommute(g1, g2, N):
    '''
    Checks if two given stabilizers commute or anticommute.
    
    Parameters:
    ----------
    g1, g2: array_like
        The two stabilizers (must be the same size).
    N: int
        Number of qubits of the system (2*N must be equal to len(g1) and len(g2)).    
        
    Returns:
    --------
    True if the stabilizers commute, False if they anticommute.
    '''
    
    return (np.dot(g1[0:N], g2[N:2*N]) + np.dot(g2[0:N], g1[N:2*N])) % 2 == 0

def extendToUnitary(Xn, Zn):
    '''
    Given the image of Xn and Zn under a unitary, it completes the unitary with images of all the other generators. 
    
    Parameters:
    ----------
    Xn, Zn: array_like
        The transformation of Xn and Zn under the unitary transformation. They must anticommute.
        
    Returns:
    --------
    A full unitary with the given transformation of Xn and Zn.
    '''
    print(Xn, Zn)   
    n = int(len(Xn)/2)
    
    for i in range(n):
        print(f"{i = }")
        print(doesCommute(np.array([Xn[i],Xn[i+n]]),np.array([Zn[i],Zn[i+n]]), 1))
        if not doesCommute(np.array([Xn[i],Xn[i+n]]),np.array([Zn[i],Zn[i+n]]), 1):
            first = i # first qubit for which Xn and Zn do not commute
            print(first)
            break
    
    # TODO : why do we determine the variable "first" and 
    # assign the corresponding stabilizer with the input 
    # strings, (below)? What difference does this make?

    Xtrans = np.zeros((n, 2*n), dtype = int)
    Xtrans[:, :n] = np.identity(n, dtype = int)
    print(f"\n Xtrans = \n{Xtrans}\n")
    Xtrans[first] = Xn
    print(f"\n Xtrans = \n{Xtrans}\n")
    Xtrans[[0, first]] = Xtrans[[first, 0]] # the first row is the initial, fixed  stabilizer
    print(f"\n Xtrans = \n{Xtrans}\n")

    Ztrans = np.zeros((n, 2*n), dtype = int)
    Ztrans[:, n:] = np.identity(n, dtype = int)
    print(f"\n Ztrans = \n{Ztrans}\n")
    Ztrans[first] = Zn
    print(f"\n Ztrans = \n{Ztrans}\n")
    Ztrans[[0, first]] = Ztrans[[first, 0]] # the first row is the initial, fixed  stabilizer
    print(f"\n Ztrans = \n{Ztrans}\n")

    for i in range(1,n):
        print(f"\n{i = }")
        print(f"\n\tZtrans[i] = {Ztrans[i]}\n")

        # find Zi
        
        # make sure that Zi commutes with all Xj and Zj with j<i
        for j in range(i):
            print(f"\n\t{i = }, {j = }")
            print(f"\n\t\tXtrans[j] = {Xtrans[j]}\n")
            print(f"\n\t\tZtrans[j] = {Ztrans[j]}\n")
        
            if not doesCommute(Ztrans[i], Xtrans[j], n):
                print(f"\t\tif Xj, add Zj")
                Ztrans[i] = (Ztrans[i] + Ztrans[j]) % 2
                print(f"\n\t\tZtrans[i] = {Ztrans[i]}\n")

            if not doesCommute(Ztrans[i], Ztrans[j], n):
                print(f"\t\tif Zj, add Xj")
                Ztrans[i] = (Ztrans[i] + Xtrans[j]) % 2
                print(f"\n\t\tZtrans[i] = {Ztrans[i]}\n")
    
            if doesCommute(Ztrans[i], Ztrans[j], n) and doesCommute(Ztrans[i], Xtrans[j], n):
                print("\n\t\tZi>j commuting with input strings found\n")

        # find a row that does not commute with Zi, and call it Xi
        foundPair = False

        print("\n\tSearching for Xi\n")
        # check among the remaining Xs
        for j in range(i, n):
            print(f"\n\t{i = }, {j = }, {Ztrans[i] = }, {Xtrans[j] = }")    
            if not doesCommute(Ztrans[i], Xtrans[j], n):
                print(f"\n\t\tZtrans[i] and Xtrans[j] anticommute, Rearrange Xtrans\n")
                print(f"\n\t\tXtrans = \n{Xtrans}\n")
                Xtrans[[i, j]] = Xtrans[[j, i]]
                print(f"\n\t\tXtrans = \n{Xtrans}\n")
                foundPair = True
                break
        
        # if not found, check among remaining Zs
        if not foundPair:
            for j in range(i+1, n):
                print("\n\t\tStill Constructing Xi")
                print(f"\n\t\t{i = }, {j = }, Unknown step")   
                if not doesCommute(Ztrans[i], Ztrans[j], n):
                    Ztrans[j] = (Ztrans[j] + Xtrans[i]) % 2     # TODO: Why is this step required - seems to work fine without it?
                    print(f"\n\t\t{Ztrans[j] = }")
                    Xtrans[i] = (Ztrans[j] + Xtrans[i]) % 2
                    print(f"\n\t\t{Xtrans[i] = }")
                    Ztrans[j] = (Ztrans[j] + Xtrans[i]) % 2 # to exchange rows
                    print(f"\n\t\t{Ztrans[j] = }")
                    foundPair = True
                    break
    
        if not foundPair:
            raise ValueError("Error in the construction of the unitary")
            
        # make sure that Xi commutes with all Xj and Zj with j<i
        for j in range(i):

            # TODO: I'm curious: I would have expected that this method of
            # ensuring commutation would need to be done recursively. I can 
            # see how it works because of the (anti-)commutation properties 
            # of (d=2) pauli strings. This has been used once above too - tricky 
            # to see how this may generalize :)  

            if not doesCommute(Xtrans[i], Xtrans[j], n):
                Xtrans[i] = (Xtrans[i] + Ztrans[j]) % 2
            if not doesCommute(Xtrans[i], Ztrans[j], n):
                Xtrans[i] = (Xtrans[i] + Xtrans[j]) % 2
    

    print("\nConclusion")
    print(f"\n Xtrans = \n{Xtrans}\n")
    print(f"\n Ztrans = \n{Ztrans}\n")
    Xtrans[[0,n-1]] = Xtrans[[n-1, 0]]
    Ztrans[[0,n-1]] = Ztrans[[n-1, 0]]
    print(f"\n Xtrans = \n{Xtrans}\n")
    print(f"\n Ztrans = \n{Ztrans}\n")
    
    return np.concatenate((Xtrans, Ztrans))
   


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
            if not doesCommute(p[0:2], p[2:], 1):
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
            if not doesCommute(p[0:2*n], p[2*n:], n):
                Uprime = extendToUnitary(p[0:2*n], p[2*n:]) # creates a unitary with the given images for X_n and Z_n
                for v in Vs:
                    V[:n-1, :n-1] = v[:n-1, :n-1]
                    V[:n-1, n:2*n-1] = v[:n-1, n-1:]
                    V[n:2*n-1, :n-1] = v[n-1:, :n-1]
                    V[n:2*n-1, n:2*n-1] = v[n-1:, n-1:]
                    # Unitaries.append(np.matmul(V, Uprime) % 2) 
                    Unitaries.append(np.matmul(Uprime, V) % 2) 
        
        Unitaries = np.array(Unitaries)
        np.save('./Random_Clifford_Unitaries_data/Unitaries' + str(n) + '.npy', Unitaries)
        
        return Unitaries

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

if __name__ == "__main__":
    pair2 = np.array([[1,1,0,1],[1,0,0,1]])             # 2-qubit pair - XY, XZ
    pair3a = np.array([[1,1,0,0,1,1],[1,0,1,1,1,0]])     # 3-qubit pair - XYZ, YZX
    pair3b = np.array([[1,0,1,0,0,0],[1,0,0,0,0,1]])     # 3-qubit pair - XIX, XIZ

    extendToUnitary(*pair2)