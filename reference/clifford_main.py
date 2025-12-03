#!/usr/bin/env python
# coding: utf-8

# In[ ]:

# without the sign of the stabilizers


import numpy as np
import itertools
import os
from numba import jit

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


    
def measurement_general(a, g, gentable, N, L):
    '''
    Applies a measurement of the operator g (a Pauli string) acting on the L qubits a, a+1, ..., a+L-1 in a system of N qubits,
    and updates the state of the system.
    
    Parameters:
    ----------
    a: int
        First qubit of the chain that is going to be measured, a must be in [0, N-L].
    g: array_like
        Pauli string of L operators (vector of 2*L elements).
    gentable: array_like
        Numpy matrix of stabilizers fixing the state. 
    N: int
        Number of qubits (2*N must be equal to len(gentable)).
    L: int
        Number of qubits to be measured (2*L must be equal to len(g)).
    
    Returns:
    --------
    gentable: array_like
        The table of generators describing the state of the system after the measurement.
        Warning: It modifies gentable.
    '''
    
    aux_vector = np.zeros(N)
    
    for i in range(L):
        if g[i] == 1:
            aux_vector += gentable[:, a + i + N]
        if g[i + L] == 1:
            aux_vector += gentable[:, a + i]
    
    ps = np.nonzero(aux_vector % 2 != 0)[0]

    if len(ps) != 0: # case 1, random outcome

        for i in range(len(ps)-1):
            gentable[ps[i]] = (gentable[ps[i]] + gentable[ps[i+1]])%2
        
        gentable[ps[-1]] = np.zeros(2*N)
        
        gentable[ps[-1], a:a+L] = g[:L]
        gentable[ps[-1], a+N:a+L+N] = g[L:]
        
    return gentable # case 2, fixed outcome, no updating of the state


def expected_value_general(gentable, N, g):
    '''
    Calculates the absolute value of the expected value of the operator g (a Pauli string).
    
    Parameters:
    ----------
    gentable: array_like
        Numpy matrix of stabilizers fixing the state. 
    N: int
        Number of qubits (2*N must be equal to len(gentable)).
    g: array_like
        Pauli string operator for which the expected value is needed.
    
    Returns:
    --------
    expected_value: int
        Absolute value of the expected value of the operator g.
    '''
    
    for stab in gentable:
        
        if not doesCommute(g, stab, N):
            return 0
    
    return 1



@jit(nopython=True)
def entanglement_entropy_general(stabtable, rangeA):
    '''
    Measures the entanglement entropy of some qubits in the state defined by a table of stabilizers.
    The stabilizers table need not be in the clipped gauge.
    
    Parameters:
    ----------
    stabtable: array_like
        Numpy matrix of the table of generators containing the stabilizers (N rows). 
        rangeA: list or array_like
        Position of the qubits contained in the region for which we want the entanglement entropy.
    
    Returns:
    --------
    entropy: int
        Entanglement entropy of the state for the given range of qubits.
    '''
    
    N = len(stabtable)
    nA = len(rangeA)
    if nA < N - nA: # we want the region A to be the largest possible so use that S(A) = S(N\A) to work with the most convenient
        outsideA = rangeA
        rangeA = np.delete(np.arange(N), rangeA)
        nA = N-nA
    else:
        outsideA = np.delete(np.arange(N), rangeA)
    
    stab_outside = stabtable[:, np.concatenate((outsideA, outsideA+N))]
    
    for i in range(2*(N-nA)):
        indices = np.nonzero(stab_outside[:, i])[0]
        if len(indices) != 0:
            for j in indices[1:]:
                stab_outside[j] = (stab_outside[j] + stab_outside[indices[0]]) % 2
            stab_outside = np.concatenate((stab_outside[:indices[0], :], stab_outside[indices[0]+1:, :]))
    
    entropy = nA - len(stab_outside)
    
    return entropy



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
    
    n = int(len(Xn)/2)
    
    for i in range(n):
        if not doesCommute(np.array([Xn[i],Xn[i+n]]),np.array([Zn[i],Zn[i+n]]), 1):
            first = i # first qubit for which Xn and Zn do not commute
            break
    

    Xtrans = np.zeros((n, 2*n), dtype = int)
    Xtrans[:, :n] = np.identity(n, dtype = int)
    Xtrans[first] = Xn
    Xtrans[[0, first]] = Xtrans[[first, 0]] # the first row is the initial, fixed  stabilizer
    
    Ztrans = np.zeros((n, 2*n), dtype = int)
    Ztrans[:, n:] = np.identity(n, dtype = int)
    Ztrans[first] = Zn
    Ztrans[[0, first]] = Ztrans[[first, 0]] # the first row is the initial, fixed  stabilizer
    
    for i in range(1,n):
        
        # find Zi
        
        # make sure that Zi commutes with all Xj and Zj with j<i
        for j in range(i):
            if not doesCommute(Ztrans[i], Xtrans[j], n):
                Ztrans[i] = (Ztrans[i] + Ztrans[j]) % 2
            if not doesCommute(Ztrans[i], Ztrans[j], n):
                Ztrans[i] = (Ztrans[i] + Xtrans[j]) % 2
    
        # find a row that does not commute with Zi, and call it Xi
        
        foundPair = False
        
        # check among the remaining Xs
        for j in range(i, n):
            if not doesCommute(Ztrans[i], Xtrans[j], n):
                Xtrans[[i, j]] = Xtrans[[j, i]]
                foundPair = True
                break
        
        # if not found, check among remaining Zs
        if not foundPair:
            for j in range(i+1, n):
                if not doesCommute(Ztrans[i], Ztrans[j], n):
                    Ztrans[j] = (Ztrans[j] + Xtrans[i]) % 2
                    Xtrans[i] = (Ztrans[j] + Xtrans[i]) % 2
                    Ztrans[j] = (Ztrans[j] + Xtrans[i]) % 2 # to exchange rows
                    foundPair = True
                    break
        
        if not foundPair:

            raise ValueError("Error in the construction of the unitary")
            
        # make sure that Xi commutes with all Xj and Zj with j<i
        for j in range(i):
            if not doesCommute(Xtrans[i], Xtrans[j], n):
                Xtrans[i] = (Xtrans[i] + Ztrans[j]) % 2
            if not doesCommute(Xtrans[i], Ztrans[j], n):
                Xtrans[i] = (Xtrans[i] + Xtrans[j]) % 2
    
    Xtrans[[0,n-1]] = Xtrans[[n-1, 0]]
    Ztrans[[0,n-1]] = Ztrans[[n-1, 0]]
    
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
                    Unitaries.append(np.matmul(V, Uprime) % 2) 
        
        Unitaries = np.array(Unitaries)
        np.save('./Random_Clifford_Unitaries_data/Unitaries' + str(n) + '.npy', Unitaries)
        
        return Unitaries
    

def find_Symmetric_Unitaries(n, Symms, name):
    '''
    Generates an array of all possible Clifford unitaries acting on n qubits satifying certain symmetries.
    The symmetries must be under certain Pauli strings.
    
    Parameters:
    ----------
    n: int
        Number of qubits of the Clifford group.
    Symms: list of array_like
        List of all the symmetries that the unitaries must preserve.
    name: str
        Name of the file where the unitaries will be saved.
        
    Returns:
    --------
    Unitaries: array_like
        An array with all the possible Clifford unitaries acting on a system of n qubits respecting the symmetries.
        Each element in the array is a (2n)x(2n) matrix specifying the images of X_i and Z_i (for all i in [1, n]). Each
        row of specifies the image of an operator in the following order: X1, X2,..., Xn, Z1, Z2,...,Zn. 
    '''
    
    if os.path.isfile('./Random_Clifford_Unitaries_data/' + name + 'Unitaries' + str(n) + '.npy'):
        return np.load('./Random_Clifford_Unitaries_data/' + name + 'Unitaries' + str(n) + '.npy')
    elif not os.path.isdir('./Random_Clifford_Unitaries_data'):
        os.mkdir('./Random_Clifford_Unitaries_data')
        
        
    Unitaries = generateAllCliffordUnitaries(n)
    
    Symm_Unitaries = []
    
    indices_nonzero = []
    for symm in Symms:
        indices_nonzero.append(np.nonzero(symm != 0)[0])
    
    for U in Unitaries:
        
        i = 0
        check = True
        while check and i < len(Symms):
            aux_vector = np.zeros(2 * n, int)
            for index in indices_nonzero[i]:
                aux_vector += U[index]
            aux_vector = aux_vector % 2
            check = np.array_equal(aux_vector, Symms[i])
            i += 1
            
        if check:
            Symm_Unitaries.append(U)
            
    Symm_Unitaries = np.array(Symm_Unitaries)
    np.save('./Random_Clifford_Unitaries_data/' + name + 'Unitaries' + str(n) + '.npy', Symm_Unitaries)
    
    return Symm_Unitaries



def apply_Unitary(gentable, U, qubits, n, N):
    '''
    Applies a Clifford unitary acting on certain qubits of a stabilizer table describing the state of the system.
    
    Parameters:
    ----------
    gentable: array_like
        Numpy matrix of Pauli string operators to which we apply the Clifford unitary. 
    U: array_like
        Numpy matrix describing the transformation of the matrices X1,...,Xn,Z1,...,Zn under the unitary.
    qubits: list or array_like
        Indices of the qubits to which the unitary is applied (len(qubits) = len(U)/2).
    n: int
        Number of qubits in which the unitary act (n=len(qubits)=len(U)/2)
    N: int
        Number of qubits of gentable (N=len(gentable))
        
    Returns:
    --------
    gentable: array_like
        The table of generators describing the state of the system after the Clifford unitary.
        Warning: It modifies gentable.
    '''

    qubits = np.array(qubits)
    qubits = np.concatenate((qubits, qubits + N))
    
    gentable[:, qubits] = np.dot(gentable[:, qubits], U) % 2

    return gentable

def mutual_information(gentable, A, B, N):
    '''
    Returns the mutual information between subregions A and B.
    
    Parameters:
    ----------
    gentable: array_like
        Numpy matrix of Pauli string operators to which we apply the Clifford unitary. 
    A: list or array_like
        Positions of the qubits in region A.
    B: list or array_like
        Positions of the qubits in region B.
    N: int
        Number of qubits of gentable (N=len(gentable)).
        
    Returns:
    --------
    mut_info: float
        The mutual information between A and B.
    '''

    A = np.array(A)
    B = np.array(B)
    
    mut_info = entanglement_entropy_general(gentable, A) + entanglement_entropy_general(gentable, B) - entanglement_entropy_general(gentable, np.concatenate((A,B)))
    
    return mut_info
    
    
def clipping(gentable, N):
    '''
    Transforms a given matrix of stabilizers describing a state to the clipped gauge.
   
    Parameters:
    ----------
    gentable: array_like
        Numpy matrix of the table of generators containing the stabilizers (N rows).
    N: int
        Number of qubits in the system.
   
    Returns:
    --------
    clippedmatrix: array_like
        Numpy matrix of the table of generators containing the stabilizers (N rows) in clipped gauge.
    '''  
   

    clippedmatrix = []
    counter = np.zeros(N) # counts the number of right and left endpoints at each position
    leftendpoint = np.zeros(N) # position of the left endpoint of each stabilizer
   
    # do it in two steps:
    # first assure that rho_l(x) <= 2 in all sites
   
    for i in range(N): # loop over qubits
        auxiliarmatrix = [] # operators acting nontrivially on qubit i
        values = [] # operator acting on qubit i
        indices = [] # indices of the stabilizers with nontrivial content on qubit i
        for j in range(len(gentable)): # loop over rows
            if gentable[j][i] + gentable[j][i+N] != 0:
                auxiliarmatrix.append(gentable[j])
                values.append([gentable[j][i],gentable[j][i+N]])
                indices.append(j)
       
       
        gentable = np.delete(gentable, indices, axis=0)
       

        # take the first stabilizer with nontrivial content in i and add it to the clipped matrix:
       
        if len(indices) == 0:
            continue # in case no stabilizer has nontrivial content on qubit i, continues with other qubits
        elif len(clippedmatrix)==0:
            leftendpoint[0] = i + 1 # +1 to have a value between 1 and N
            clippedmatrix.append(auxiliarmatrix[0])
        else:
            leftendpoint[len(clippedmatrix)] = i + 1
            clippedmatrix = np.vstack((clippedmatrix, auxiliarmatrix[0]))


        counter[i] += 1
       
       
        # check if there is another stabilizer with nontrivial and different content in i (different wrt the previously chosen)
        for k in range(len(values)-1):
            if values[0] != values[k+1]:
                leftendpoint[len(clippedmatrix)] = i + 1
                clippedmatrix = np.vstack((clippedmatrix, auxiliarmatrix[k+1]))
                counter[i] += 1
                index = k+1
                break
       
        if counter[i] == 2:
            for k in range(1, len(values)):
                if k == index:
                    continue
                elif values[k] == values[0]:
                    gentable = np.vstack((gentable, (auxiliarmatrix[0]+ auxiliarmatrix[k])%2))
                elif values[k] == values[index]:
                    gentable = np.vstack((gentable, (auxiliarmatrix[index] + auxiliarmatrix[k])%2))
                else:
                    gentable = np.vstack((gentable, (auxiliarmatrix[0]+ auxiliarmatrix[k] + auxiliarmatrix[index])%2))
        else:
            for k in range(1,len(values)):
                gentable = np.vstack((gentable, (auxiliarmatrix[0] + auxiliarmatrix[k])%2))

    # second, go in the reversed order, from right to left, eliminating right endpoints
    # always eliminate long stabilizer by a shorter one

    done = [] # stabilizers that are already in final form    

    for i in reversed(range(N)):
        lengthshortest1 = N+1 # N+1 so that at first any stabilizer is shorter
        valueshortest1 = [0,0]
        indexshortest1 = -1
        lengthshortest2 = N+1 # N+1 so that at first any stabilizer is shorter
        valueshortest2 = [0,0]
        indexshortest2 = -1
        lengthshortest3 = N+1 # N+1 so that at first any stabilizer is shorter
        valueshortest3 = [0,0]
        indexshortest3 = -1
        indices1 = [] # indices of stabilizer with right endpoint in i but not among the shortest with the same content as shortest1
        indices2 = [] # indices of stabilizer with right endpoint in i but not among the shortest with the same content as shortest2
        indices3 = [] # indices of stabilizer with right endpoint in i but not among the shortest with other content
       
       
        for j in range(N): # loop over rows
            if j in done:
                continue
               
            value = [clippedmatrix[j][i], clippedmatrix[j][i+N]]

            if value[0] + value[1] != 0:
                a = 0
                while clippedmatrix[j][a] + clippedmatrix[j][a+N] == 0:
                    a += 1
                length = i - a
               
                if valueshortest1 == [0,0] or value == valueshortest1:
                    if length < lengthshortest1:
                        lengthshortest1 = length
                        valueshortest1 = value
                        if indexshortest1 == -1:
                            indexshortest1 = j
                        else:
                            indices1.append(indexshortest1)
                            indexshortest1 = j
                    else:
                        indices1.append(j)
               
                elif valueshortest2 == [0,0] or value == valueshortest2:
                    if length < lengthshortest2:
                        lengthshortest2 = length
                        valueshortest2 = value
                        if indexshortest2 == -1:
                            indexshortest2 = j
                        else:
                            indices2.append(indexshortest2)
                            indexshortest2 = j
                    else:
                        indices2.append(j)
               
                else:
                    if length < lengthshortest3:
                        lengthshortest3 = length
                        valueshortest3 = value
                        if indexshortest3 == -1:
                            indexshortest3 = j
                        else:
                            indices3.append(indexshortest3)
                            indexshortest3 = j
                    else:
                        indices3.append(j)
       

        if indexshortest3 != -1:
            if lengthshortest3 >= lengthshortest2 and lengthshortest3 >= lengthshortest1:
                indices3.append(indexshortest3)
            elif lengthshortest2 >= lengthshortest1 and lengthshortest2 >= lengthshortest3:
                indices2.append(indexshortest2)
                indices2, indices3 = indices3, indices2
                indexshortest2, indexshortest3 = indexshortest3, indexshortest2
            elif lengthshortest1 >= lengthshortest2 and lengthshortest1 >= lengthshortest3:
                indices1.append(indexshortest1)
                indices1, indices3 = indices3, indices1
                indexshortest1, indexshortest3 = indexshortest3, indexshortest1

       
        if indexshortest1 != -1:
            done.append(indexshortest1)
        if indexshortest2 != -1:
            done.append(indexshortest2)
       

        for k in indices1:
            clippedmatrix[k] = (clippedmatrix[k] + clippedmatrix[indexshortest1])%2

        for k in indices2:
            clippedmatrix[k] = (clippedmatrix[k] + clippedmatrix[indexshortest2])%2

        for k in indices3:
            clippedmatrix[k] = (clippedmatrix[k] + clippedmatrix[indexshortest1] + clippedmatrix[indexshortest2])%2
       

       
    return(clippedmatrix)



def isclipped(gentable):
    '''
    Checks whether a given matrix of stabilizers is in the clipped gauge.
   
    Parameters:
    ----------
    gentable: array_like
        Numpy matrix of the table of generators containing the stabilizers (N rows).
   
    Returns:
    --------
    True if the gentable is in the clipped gauge and False otherwise.
    '''  
   
    N = len(gentable)
   
    left = np.zeros((N,3))
    right = np.zeros((N,3))
   
    for i in range(N):
        for j in range(N):
            if gentable[i][j] + gentable[i][j+N] != 0:
                if left[j][0] == 0:
                    left[j][0] += 1
                    left[j][1] = gentable[i][j]
                    left[j][2] = gentable[i][j+N]
                    break
                elif left[j][0] == 1:
                    if left[j][1] == gentable[i][j] and left[j][2] == gentable[i][j+N]:
                        return False
                    else:
                        left[j][0] += 1
                        break                    
                else:
                    return False
       
        for j in range(N):        
            if gentable[i][N-j-1] + gentable[i][2*N-1-j] != 0:
                if right[N-j-1][0] == 0:
                    right[N-j-1][0] += 1
                    right[N-j-1][1] = gentable[i][N-j-1]
                    right[N-j-1][2] = gentable[i][2*N-j-1]
                    break
                elif right[N-j-1][0] == 1:
                    if right[N-j-1][1] == gentable[i][N-j-1] and right[N-j-1][2] == gentable[i][2*N-j-1]:
                        return False
                    else:
                        right[N-j-1][0] += 1
                        break
                else:
                    return False
                break
               
    for i in range(N):
        if left[i][0] + right[i][0] != 2:
            return False
   
    return True
    
    
def length_stabilizers_clipped(gentable, N, isclipped = False):
    '''
    Transforms a given matrix of stabilizers describing a state to the clipped gauge.
   
    Parameters:
    ----------
    gentable: array_like
        Numpy matrix of the table of generators containing the stabilizers (N rows).
    N: int
        Number of qubits in the system.
    isclipped: bool
        True if the given gentable is in the clipped gauge. False otherwise (default).
   
    Returns:
    --------
    stabilizer_length_distribution: array_like
        Length distribution of the stabilizers of the system in the clipped gauge.
    '''  
    
    if not isclipped:
        gentable = clipping(gentable, N)
        
    stabilizer_length_distribution = np.zeros(N)
    
    aux_matrix = gentable[:,:N] + gentable[:,N:]
    
    for vec in aux_matrix:
        for i in range(N):
            if vec[i] == 0:
                continue
            else:
                first = i
                break
        for i in range(N-1, -1, -1):
            if vec[i] == 0:
                continue
            else:
                stabilizer_length_distribution[i - first] += 1
                break
                
    return stabilizer_length_distribution
                
   

    
