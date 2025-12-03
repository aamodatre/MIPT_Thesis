# python library imports
import numpy as np
import matplotlib.pyplot as plt

# programs to write
# - determine U'
# - determine V

# Questions:
# 1. Identity in pauli_rand()
# 2. 

def pauli_rand(N:int):
    """
    Returns a uniformly sampled random N-partite Pauli operator
    """
    x = np.random.choice([0,1], 2*N+1) 

    while np.all(x[:-1]== np.zeros(2*N, dtype = np.int8)):
        x = np.random.choice([0,1], 2*N+1)
    return x

def pauli_anti(ps:np.ndarray):
    """
    Returns a anticommuting pauli string
    """
    comm_dict  = { '00': ['00', '01', '10', '11'], '01': ['00', '01'], '10': ['00', '10'], '11': ['00', '11']}
    acomm_dict = { '01': ['11', '10'], '10': ['11', '01'], '11': ['01', '10']}
    
    N = ps.shape[0]//2
    rds = np.hstack((ps[:N-1], ps[N:2*N-1], ps[-1]))        # reduced string of N-1 operators
    lop = f'{ps[N-1]}{ps[2*N-1]}'                           # last operator in the string
    
    if N == 1:
        a,b = np.array([*np.random.choice(acomm_dict[lop])], dtype = np.int8)   
        return np.array([a, b, np.random.choice([0,1])])
    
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

        return np.hstack((np.insert(rns[:-1].reshape(2,N-1), N-1, [a,b], axis = 1).flatten(), rns[-1]))

def comm_check(ps1, ps2):
    """
    Symplectic inner product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"
    assert ps1.shape[0]%2 == 1, "Phase not included in Pauli string"    # Phase doesn't affect the commutation calc.
    
    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]+ ps1[:N]@ps2[N:2*N])%2

def test_random(N:int):
    """
    Checking uniform distribution in the sampled Pauli strings
    """

    ntests = 5000

    icount = 0
    xcount = 0
    ycount = 0
    zcount = 0

    p1count = 0

    for _ in range(ntests):

        rp = pauli_rand(N)
        ph = rp[-1] # phase
        xs = rp[:N] # Xs in check matrix
        zs = rp[N:-1] # Zs in check matrix
        cs = xs + 2*zs # linear comb. 

        icount += np.sum((cs == 0)*1)
        xcount += np.sum((cs == 1)*1)
        zcount += np.sum((cs == 2)*1)
        ycount += np.sum((cs == 3)*1)
        p1count += ph

    print(icount,xcount, zcount, ycount, p1count)

def Uprime(xu, zu):
    """
    Return an unitary U' which satisfies equations A9-A12 in arXiv:1901.08092v2
    xu, zu : Pauli string operators @site(k+1) transformed by
             the random unitary U, in C(k+1).
    """

    # Reverse maps xu and zu back to x_(k+1) and z_(k+1)
    # Reverse maps P(k) elements to P(k) - Perform the check on all elements of P(k)

    # # ignoring phases for now:
    # xu = xu[:-1]
    # zu = zu[:-1]

    set = np.array([0,1])

    N = xu.shape[0]//2                  # n = k+1 qubits
    k = N-1
    # np.random.seed(0)

    # generate a k string -

    


    # create the zero matrix
    Z = np.zeros((2*N+1, 2*N+1), dtype = np.int8)
    Z[:,N-1] = xu
    Z[:,(2*N)-1] = zu

    # test for one new string
    xk = pauli_rand((k))
    xk = np.insert(xk, [k, 2*k],0)
    print(xk)

    # check commutation
    for j in range(Z.shape[0]-1):           # exclude phase col. from comm check
        print(j, comm_check(xk, Z[:,j]))
        if comm_check(xk, Z[:,j]):                      # if anti commutes, make it commute
            print("anti")
    return Z

def Uprime2(xnu:np.ndarray, znu:np.ndarray):
    """
    Returns an unitary map satisfying Eq. A9-A12 in arXiv:1901.08092v2
    -----------------
    
    xnu, znu : Pauli string operators @site(n = k+1) transformed by
               the random unitary U, in C(k+1).

    
    """
    # TODO: (possibly) include two staggers to the for-loop,
    #       since the first search need not be succesful

    assert comm_check(xnu, znu), "Input Pauli strings must anticommute"

    N = xnu.shape[0]//2                 # n = k+1 qubits
    preq = N-1                          # k pairs are required.

    ops_set = np.vstack((xnu, znu))                     # Unitary U'
    for nN in range(1,2**(2*N)):                        # iterate over all binary strings \ {I}

        bin_nN = np.array([*bin(nN)[2:].zfill(2*N), "0"], dtype = np.int8)                      # create binary array
        if np.sum([comm_check(bin_nN, ops_set[i,:]) for i in range(ops_set.shape[0])]):         # eliminate anti. ops.
            continue

        # only xk-op., which commutes with (xnu, znu), remain 

        for zN in range(nN+1,2**(2*N)):     # finding zk-op. 

            bin_zN = np.array([*bin(zN)[2:].zfill(2*N), "0"], dtype = np.int8)
            if not np.sum([comm_check(bin_zN, ops_set[i,:]) for i in range(ops_set.shape[0])]) and comm_check(bin_nN, bin_zN):
                # IF : zk commutes with all existing U' strings
                # IF : zk anti. with the selected xk

                preq -= 1
                # ops_set = np.vstack((ops_set, bin_nN))        # append new ops.
                # ops_set = np.vstack((ops_set, bin_zN))

                ops_set = np.insert(ops_set, 0, bin_nN, axis = 0)        # append new ops.
                ops_set = np.insert(ops_set, N-preq, bin_zN, axis = 0)
                break
         
        if preq == 0:
            # TODO: append the row of phases
            return ops_set

    # incase of a failed search, return 0
    assert 0, "Search for U' failed\n"



    
def V(N):
    """
    Returns randomly sampled anti. Pauli string in P(k = N-1)
    """
    assert N>1, "Strng dim. out of bounds"

    pass



if __name__ == "__main__":
    # np.random.seed(0)
    # commutation relations check

    YYY = np.array([*'1111110'], dtype = np.int8)
    XXY = np.array([*'1110010'], dtype = np.int8)
    XXZ = np.array([*'1100010'], dtype = np.int8)
    XZX = np.array([*'1010100'], dtype = np.int8)
    XYZ = np.array([*'1100110'], dtype = np.int8)
    ZXY = np.array([*'0111010'], dtype = np.int8)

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

    U1p = np.array([[0, 0, 1, 0],
                   [1, 0, 1, 0],
                   [0, 1, 0, 1],
                   [0, 1, 0, 0]])

    U2p = np.array([[1, 0, 1, 0],
                   [1, 1, 1, 1],
                   [1, 1, 0, 0],
                   [1, 1, 0, 1]])

    U = (U2@U1)%2

    Up = ((U1p.T@U2p.T)%2).T

    print(f"\n{U}")
    print(f"\n{Up}")

    # Uprime2 tests
    print("\nU prime test")

    Upa= Uprime2(a2a, b2a)
    Upb= Uprime2(a2b, b2b)
    Upc= Uprime2(a2c, b2c)
    Upd= Uprime2(a2d, b2d)

    print(f"\nFinal U'a = \n{Upa}")
    print(f"\nFinal U'b = \n{Upb}")
    print(f"\nFinal U'c = \n{Upc}")
    print(f"\nFinal U'd = \n{Upd}")


        # def measure(self):
    #     """
    #     local measurement in the computational basis
    #     """
    #     np.random.seed(1)
    #     mset = 1*(np.random.rand(self.Nc, self.Nq) < self.p).reshape(self.Nc, -1)      # select qubits independently
    #     print(mset)
        
    #     # ops = np.dstack((np.zeros((self.Nc, self.Nq, self.Nq),              # measurement operators 
    #     #         dtype = np.int8), np.einsum("ni, ij -> nij", 
    #     #         mset, np.identity(self.Nq, dtype = np.int8))))

    #     ops = np.einsum("ni, ij -> nij", mset, np.identity(self.Nq, dtype = np.int8))

    #     mres = np.zeros((self.Nc, self.Nq, self.Nq), dtype = np.int8)   # comm_res = (circuit, m_op, gen)
    #     for o_row in range(ops.shape[1]):   
    #         # print("Ops\n", ops2[:, o_row])   # all circuits, print o_row
    #         for sx_row in range(cc.Gs.shape[1]):
    #             # print("Gens\n", cc.Gs[:, sx_row, :N])
    #             mres[:, o_row, sx_row] = (ops[:,o_row] * cc.Gs[:, sx_row, :N]).sum(axis = 1)

    #     for circ in range(mres.shape[0]):       # update generators
    #         for op in range(mres.shape[1]):
    #             ind1 = np.where(mres[circ,op])[0]
    #             print(ind1)
    #             if not ind1.shape[0]:           # skip empty arrays
    #                 continue
    #             x = self.Gs[circ, ind1[0]]
    #             self.Gs[circ, ind1] += x          # rowsum
    #             self.Gs[circ, ind1] %= 2          # mod2
    #             self.Gs[circ, ind1[0]] += np.hstack((np.zeros_like(ops[circ,op]), ops[circ,op]))

    #     # Tasks
    #         # 1. pick the first 1 in mres
    #         # 2. multiply/rowsum the other 1s in mres
    #         # 3. replace the first row with z
    #     return ops, mres
