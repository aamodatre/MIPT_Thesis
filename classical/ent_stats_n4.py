"""
Python script to find the entropy after the application of all 
2-qudit unitaries
"""

from functools import partial
import numpy as np, itertools as it
import lzma, pickle

cliff_dir       = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/cliff_Alg_Ali/"      # directory containing complete Cl(d,2) sets
xzmap_dir       = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/XZ_maps/"            # directory containing Cl(d,2) maps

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

def generate_anticomm_N2(qdim):
    partial_pred8 = partial(predicate8, q = qdim)
    xzmaps = it.filterfalse(partial_pred8, (list(prod) for prod in it.product(range(qdim), repeat = 8)))
    print(f"Anti-Comm Generated Cl(d = {qdim}, n = 2)\n")
    return xzmaps

def generate_anticomm_N1(qdim):
    partial_pred4 = partial(predicate4, q = qdim)
    xzmaps = it.filterfalse(partial_pred4, (list(prod) for prod in it.product(range(qdim), repeat = 4)))
    print(f"Anti-Comm Generated Cl(d = {qdim}, n = 1)\n")
    return xzmaps

def predicate8(x, q):
    # anticommutation check for the filter false iterator function
    return not ((x[2]*x[4] + x[3]*x[5])-(x[0]*x[6] + x[1]*x[7]))%q == -1%q

def predicate4(x, q):
    return not (x[1]*x[2] - x[0]*x[3])%q == -1%q

def comm_check(ps1, ps2, qdim = 2):
    """
    Symplectic product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"
    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]-ps1[:N]@ps2[N:2*N])%qdim

def random_cliff_dynamic(Xn, Zn, qdim):
    """
        return a clifford unitary Cl(d, n = 2) for a 
        provided pair of anticommuting pauli strings
    """

    Nq_Cliff = 2
    datatype = np.int16 if qdim > 7 else np.int8
    for i in range(Nq_Cliff):
        # Identify first anticommuting qudit - without preserving commutation relations
        if not comm_check(np.array([Xn[i],Xn[i+Nq_Cliff]]),np.array([Zn[i],Zn[i+Nq_Cliff]]), qdim) == 0:
            first = i
            break

    Xtrans, Ztrans = np.identity(2 * Nq_Cliff, dtype = datatype).reshape(2, Nq_Cliff, 2*Nq_Cliff)
    Xtrans[first] = Xn
    Xtrans[[0, first]] = Xtrans[[first, 0]] # the first row is the initial, fixed  stabilizer

    Ztrans[first] = Zn
    Ztrans[[0, first]] = Ztrans[[first, 0]] # the first row is the initial, fixed  stabilizer

    for i in range(1, Nq_Cliff): 

        # make sure that Zi commutes with all Xj and Zj with j<i
        for j in range(i):
            comm_check_zixj = comm_check(Ztrans[i], Xtrans[j], qdim)
            if comm_check_zixj != 0:
                Ztrans[i] +=  (qdim - comm_check_zixj) * Ztrans[j] 
                Ztrans[i] %=  qdim

            comm_check_zizj = comm_check(Ztrans[i], Ztrans[j], qdim)
            if comm_check_zizj != 0:
                Ztrans[i] +=  comm_check_zizj * Xtrans[j] 
                Ztrans[i] %=  qdim

            # # TODO: remove this later
            if not comm_check(Ztrans[i], Ztrans[j], qdim) == 0 or not comm_check(Ztrans[i], Xtrans[j], qdim) == 0:
                assert 0, "Zi commutation check failure"

        # find a row that does not commute with Zi, and call it Xi
        foundPair = False

        temp_x = Xtrans[i].copy()
        while comm_check(Xtrans[i], Ztrans[i], qdim) != -1%qdim:
            Xtrans[i] += temp_x
            Xtrans[i] %= qdim

        # make sure that Xi commutes with all Xj and Zj with j<i
        for j in range(i):
            comm_check_xixj = comm_check(Xtrans[i], Xtrans[j], qdim)
            if comm_check_xixj != 0:
                Xtrans[i] += (qdim - comm_check_xixj)* Ztrans[j] 
                Xtrans[i] %= qdim


            comm_check_xizj = comm_check(Xtrans[i], Ztrans[j], qdim)
            if comm_check_xizj != 0:
                Xtrans[i] += (comm_check_xizj)*Xtrans[j] 
                Xtrans[i] %= qdim


    Xtrans[[0,Nq_Cliff-1]] = Xtrans[[Nq_Cliff-1, 0]]          # arrange according to basis
    Ztrans[[0,Nq_Cliff-1]] = Ztrans[[Nq_Cliff-1, 0]]
    U2 = np.concatenate((Xtrans, Ztrans))
    
    return U2
    # V = self.Ucliff[np.random.choice(self.Ucliff.shape[0])]
    # U1 = np.identity(self.cliff_dim, dtype = self.datatype)
    # U1[[0], [0,2]] = V[[0]]
    # U1[[2], [0,2]] = V[[1]]
    # return (U1@U2)%qdim

def entropy(Gs_ORIG, qdim, ai:int, af:int):
    """
    Return Renyi entropy for stabilizer bipartition
    http://arxiv.org/abs/quant-ph/0406168v1
    """
    Gs = Gs_ORIG.copy()
    Nq = 4 
    Nc = 1
    inds = list(range(2*Nq))
    sign = 0
    a_inds = inds[ai:Nq*sign + af + 1]
    a_inds += list(map(Nq .__add__, a_inds))                                   # indices in a-part. - without modulo
    b_inds = np.setdiff1d(np.arange(2*Nq), np.array(a_inds)%(2*Nq))       # indices in a-part. - without modulo - iterate
    # indep_gens = np.zeros((Nc), dtype=np.float32)
    indep_gens = 0
    for b_ind in b_inds:                                            # iterate b-indices/columns
        b_indx = np.arange(Nq)[Gs[:,b_ind]!=0]          # identify dependency
        if b_indx.shape[0]:
            valsx = Gs[:,b_ind][Gs[:,b_ind] != 0]       # dependency values
            old_gen = Gs[b_indx[0]]                     # first dependency
            addsx = ((qdim - valsx) * pow(int(valsx[0]), -1, mod = qdim))%qdim       # required multiplication
            Gs[b_indx] += np.tensordot(addsx, old_gen, axes = 0)
            Gs[b_indx] %= qdim
    indep_gens = np.count_nonzero(Gs.sum(axis = 1))
    return len(a_inds)*0.5 - indep_gens

# Algorithm
# 1. Import/Create XZ-N2 map
# 2. Use XZ-N2 map to create on unitary
# 3. Multiply each unitary with the XZ-N1 map

# Approach
# 1. Use iterator objects to store XZ-N2 map
# 2. pop()/next() the iterator to generate an unitary
# 3A. Use numpy array to multiply pregenerated XZ-N1 maps
# 3B. Use iterator objects repeatedly to multiply XZ-N1 maps => copy iterator objects!

# Task 1:
# 1. Try the approach with d = 2, n = 3
# 2. Initialize a bell state [0,1]
# 3. Apply unitary on qudits [1,2]

def print_Gs(Gs_type):
    match Gs_type:
        case 0:
            print("""\n\r
            -----   -----
            |   |   |   |
            0   0   0   0
            |   |   |   |
            -----   -----\n\r""")

        case 1:
            print("""\n\r
                ---------            
            ----|----   |
            |   |   |   |
            0   0   0   0
            |   |   |   |
            |   ----|----
            ---------\n\r""")

        case 2:
            print("""\n\r
            -------------            
            |   -----   |
            |   |   |   |
            0   0   0   0
            |   |   |   |
            |   -----   |
            -------------\n\r""")

        case 3:
            print("""\n\r
                        
             --   --    -       
            /  \ /  \  | |
            0   0   0   0
            |       | 
            ---------\n\r""")

def get_init_GS(datatype, qdim, Gs_type):
    Nq = 4
    # Bell State on Qudits 0,1. Qudit 3 stabilized by Z3
    match Gs_type:

        case 0:
            Gs = np.array([ 
                            [1,1,0,0,  0,0,0,0],
                            [0,0,0,0,  1,qdim-1,0,0],
                            [0,0,1,1,  0,0,0,0],
                            [0,0,0,0,  0,0,1,qdim-1],
                            ], dtype = datatype)
        
        case 1:
            Gs = np.array([ 
                            [1,0,1,0,  0,0,0,0],
                            [0,1,0,1,  0,0,0,0],
                            [0,0,0,0,  1,0,qdim-1,0],
                            [0,0,0,0,  0,1,0,qdim-1],
                            ], dtype = datatype)

        case 2:
            Gs = np.array([ 
                            [1,0,0,1,  0,0,0,0],
                            [0,0,0,0,  1,0,0,qdim-1],
                            [0,1,1,0,  0,0,0,0],
                            [0,0,0,0,  0,1,qdim-1,0],
                            ], dtype = datatype)

        case 3:
            Gs = np.array([[0,1,0,0,  1,0,0,0],
                            [0,1,0,0,  0,0,1,0],
                            [1,0,1,0,  0,1,0,0],
                            [0,0,0,0,  0,0,0,1],
                            ], dtype = datatype)

    return Gs

def unique_unitaries(Umaps:np.ndarray, qdim:int, N:int):
    """
    Checks whether all the Clifford unitaries maps in an array are unique.
    
    Return
        1 if True
    """
    counts = np.unique(Umaps, axis = 0, return_counts=True)[1]
    assert counts.shape[0] == cliff_order(qdim, N)
    return 1 in set(counts) and len(set(counts))

def comm_check(ps1, ps2, qdim = 2):
    """
    Symplectic product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"
    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]-ps1[:N]@ps2[N:2*N])%qdim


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

def validate_stabilizer(Gs, qdim):
    for nr1 in Gs:
        for nr2 in Gs:
            assert comm_check(nr1, nr2, qdim) == 0
    
def clippity_clip(Gs):

    Hs = Gs.copy()
    

    # rearrange: X1...XnZ1...Zn to X1Z1...XnZn
    Hs = Hs[:, np.arange(2 * Hs.shape[0]).reshape(2, 2 * Hs.shape[0]//2).T.flatten()]

    # pregauge condition
    #   first column element - set row echelon seed



    first_one = np.argmax(Hs.T.reshape(-1)>0)
    fo_col, fo_row = first_one//Hs.shape[0], first_one%Hs.shape[0]
    Hs[[0, fo_row]] = Hs[[fo_row, 0]]

    # gauge condition
    

if __name__ == "__main__":
    # qdims = np.array([3])#], 3, 5])#, 5, 7])
    # Nq = 4                  # number of qudits
    # Nq_Cliff = 2            # number of adjoining qudits upon which the unitary acts

    # for Gs_type in range(3,4):
    #     print_Gs(Gs_type)
    #     for q1 in range(Nq - 1):                        # qudit for unitary application
    #         for nqdim, qdim in enumerate(qdims):
    #             maps_q2_file = f"xzmaps_d{qdim}_n2.xz"
    #             unit_q1_file = f"cliff_d{qdim}_n1_Alg_Ali.xz"

    #             with lzma.open(xzmap_dir + maps_q2_file, "rb") as f:
    #                 maps_2n = pickle.load(f)

    #             with lzma.open(cliff_dir + unit_q1_file, "rb") as f:
    #                 unit_1n = pickle.load(f)

    #             datatype = np.int16 if qdim > 7 else np.int8
    #             count_XZN2 = cliff_order(qdim,2)//cliff_order(qdim,1)       # No. of XZ-N2 maps
    #             # cliff2_iter = generate_anticomm_N2(qdim)                    # XZ-N2 maps != Unitaries

    #             # form XZ-N1 map as iterator
    #             count_XZN1 = cliff_order(qdim, 1)                           # No. of XZ-N1 maps/unitaries
    #             # cliff1_iter = generate_anticomm_N1(qdim)                    # XZ-N1 maps => Unitaries
    #             # cliff1_iter_copies = np.array(it.tee(cliff1_iter, count_XZN2))
                
    #             # declare initial state
    #             entropies = []

    #             for nxzm in range(count_XZN2):                                   # iterate over XZ-N2 maps
    #                 # XZ_N2 = np.fromiter(next(cliff2_iter), dtype = datatype).reshape(2,4)            
    #                 XZ_N2 = maps_2n[nxzm]
    #                 U2 = random_cliff_dynamic(XZ_N2[0], XZ_N2[1], qdim)
                    
    #                 for nUnit in range(count_XZN1):
    #                     # print(nxzm*count_XZN1 + nUnit)
    #                     # U1 = np.fromiter(next(cliff1_iter_copies[nxzm]), dtype = datatype).reshape(2, 2)
    #                     U1 = unit_1n[nUnit]

    #                     U1_ext = np.identity(2 * Nq_Cliff, dtype = datatype)
    #                     U1_ext[[0], [0,2]] = U1[[0]]
    #                     U1_ext[[2], [0,2]] = U1[[1]]
    #                     V = (U1_ext@U2)%qdim

    #                     Gs  = get_init_GS(datatype, qdim, Gs_type)
    #                     # validate_stabilizer(Gs, qdim)         # TODO : Add for debugging
    #                     j = q1
    #                     ind = [j, (j+1)%Nq]                    # x indices
    #                     ind += list(map(Nq .__add__, ind))     # (x,z) indices
    #                     # Gs[:, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
    #                     Gs[:, ind] = np.einsum("cr, gc -> gr", V, Gs[:, ind])%qdim         # apply unitary: (U.T@S.T).T

    #                     entropies_nUnit = ''
    #                     entropies_nUnit+=str(int(entropy(Gs, int(qdim), 0, 0)))        # V_entropy_0 
    #                     entropies_nUnit+=str(int(entropy(Gs, int(qdim), 1, 1)))        # V_entropy_1 
    #                     entropies_nUnit+=str(int(entropy(Gs, int(qdim), 2, 2)))        # V_entropy_3 
    #                     entropies_nUnit+=str(int(entropy(Gs, int(qdim), 3, 3)))        # V_entropy_3

    #                     entropies_nUnit+=str(int(entropy(Gs, int(qdim), 0, 1)))        # V_entropy_3 
    #                     entropies_nUnit+=str(int(entropy(Gs, int(qdim), 1, 2)))        # V_entropy_3
                        
    #                     # entropies_nUnit+=str(int(entropy(Gs, int(qdim), 0, 2)))        # V_entropy_3 
    #                     # entropies_nUnit+=str(int(entropy(Gs, int(qdim), 2, 3)))        # V_entropy_0 
    #                     # entropies_nUnit+=str(int(entropy(Gs, int(qdim), 1, 3)))        # V_entropy_3                 

                        
    #                     # assert V_entropy == 0
    #                     # assert validate_unitary(V, qdim), "Invalid Unitary"   # TODO : Add for debugging
    #                     entropies.append(entropies_nUnit)
    #             elements, counts = np.unique(entropies, return_counts = True)
    #             print("\n\r", "-"*20, "\n")
    #             print(f"q-dim = {qdim}")
    #             print(f"\nInitial state : \n{get_init_GS(datatype, qdim, Gs_type)}\n")
    #             print(f"Unitary @ = qudit {q1}-{q1 + 1}")
    #             print(f"Entropies = {elements}")
    #             print(f"Counts    = {counts}")
    #             print(f"Fractions = {counts/counts.sum()}")
    #             print("\n\r", "-"*20, "\n")


    qdims = np.array([5])#], 3, 5])#, 5, 7])
    Nq = 4                  # number of qudits
    Nq_Cliff = 2            # number of adjoining qudits upon which the unitary acts

    for Gs_type in range(3,4):
        print_Gs(Gs_type)
        for q1 in range(Nq - 1):                        # qudit for unitary application
            for nqdim, qdim in enumerate(qdims):
                maps_q2_file = f"xzmaps_d{qdim}_n2.xz"
                unit_q1_file = f"cliff_d{qdim}_n1_Alg_Ali.xz"

                with lzma.open(xzmap_dir + maps_q2_file, "rb") as f:
                    maps_2n = pickle.load(f)

                with lzma.open(cliff_dir + unit_q1_file, "rb") as f:
                    unit_1n = pickle.load(f)

                datatype = np.int16 if qdim > 7 else np.int8
                count_XZN2 = cliff_order(qdim,2)//cliff_order(qdim,1)       # No. of XZ-N2 maps
                # cliff2_iter = generate_anticomm_N2(qdim)                    # XZ-N2 maps != Unitaries

                # form XZ-N1 map as iterator
                count_XZN1 = cliff_order(qdim, 1)                           # No. of XZ-N1 maps/unitaries
                # cliff1_iter = generate_anticomm_N1(qdim)                    # XZ-N1 maps => Unitaries
                # cliff1_iter_copies = np.array(it.tee(cliff1_iter, count_XZN2))
                
                # declare initial state
                entropies = []

                for nxzm in range(count_XZN2):                                   # iterate over XZ-N2 maps
                    # XZ_N2 = np.fromiter(next(cliff2_iter), dtype = datatype).reshape(2,4)            
                    XZ_N2 = maps_2n[nxzm]
                    U2 = random_cliff_dynamic(XZ_N2[0], XZ_N2[1], qdim)
                    
                    for nUnit in range(count_XZN1):
                        # print(nxzm*count_XZN1 + nUnit)
                        # U1 = np.fromiter(next(cliff1_iter_copies[nxzm]), dtype = datatype).reshape(2, 2)
                        U1 = unit_1n[nUnit]

                        U1_ext = np.identity(2 * Nq_Cliff, dtype = datatype)
                        U1_ext[[0], [0,2]] = U1[[0]]
                        U1_ext[[2], [0,2]] = U1[[1]]
                        V = (U1_ext@U2)%qdim

                        Gs  = get_init_GS(datatype, qdim, Gs_type)
                        # validate_stabilizer(Gs, qdim)         # TODO : Add for debugging
                        j = q1
                        ind = [j, (j+1)%Nq]                    # x indices
                        ind += list(map(Nq .__add__, ind))     # (x,z) indices
                        # Gs[:, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                        Gs[:, ind] = np.einsum("cr, gc -> gr", V, Gs[:, ind])%qdim         # apply unitary: (U.T@S.T).T

                        if nxzm == 40:
                            assert 0

                        entropies_nUnit = ''
                        entropies_nUnit+=str(int(entropy(Gs, int(qdim), 0, 0)))        # V_entropy_0 
                        entropies_nUnit+=str(int(entropy(Gs, int(qdim), 1, 1)))        # V_entropy_1 
                        entropies_nUnit+=str(int(entropy(Gs, int(qdim), 2, 2)))        # V_entropy_3 
                        entropies_nUnit+=str(int(entropy(Gs, int(qdim), 3, 3)))        # V_entropy_3

                        entropies_nUnit+=str(int(entropy(Gs, int(qdim), 0, 1)))        # V_entropy_3 
                        entropies_nUnit+=str(int(entropy(Gs, int(qdim), 1, 2)))        # V_entropy_3
                        
                        # entropies_nUnit+=str(int(entropy(Gs, int(qdim), 0, 2)))        # V_entropy_3 
                        # entropies_nUnit+=str(int(entropy(Gs, int(qdim), 2, 3)))        # V_entropy_0 
                        # entropies_nUnit+=str(int(entropy(Gs, int(qdim), 1, 3)))        # V_entropy_3                 

                        
                        # assert V_entropy == 0
                        # assert validate_unitary(V, qdim), "Invalid Unitary"   # TODO : Add for debugging
                        entropies.append(entropies_nUnit)
                elements, counts = np.unique(entropies, return_counts = True)
                print("\n\r", "-"*20, "\n")
                print(f"q-dim = {qdim}")
                print(f"\nInitial state : \n{get_init_GS(datatype, qdim, Gs_type)}\n")
                print(f"Unitary @ = qudit {q1}-{q1 + 1}")
                print(f"Entropies = {elements}")
                print(f"Counts    = {counts}")
                print(f"Fractions = {counts/counts.sum()}")
                print("\n\r", "-"*20, "\n")

