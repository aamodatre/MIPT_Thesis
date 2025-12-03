
# in-built libraries
import os, subprocess, sys      
import lzma, pickle, bz2
from functools import partial
import itertools as it
from time import time
from multiprocessing import Pool

# library imports
import numpy as np
import matplotlib.pyplot as plt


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
        
class LCFD(object):
    """
    Li-Chen-Fischer circuits for d-dim single particle Hilbert space
    """

    def __init__(self, qdim:int, Nqudits:int, Ncirc:int, T:int, cliffs : np.ndarray, mmtprob:float, xzmaps = None, debug = 0, OBC:bool = False):
        """
        If xzmaps == None       => cliffs = full Cl(qdim, 2) set
        If xzmaps == np.array   => cliffs = Cl(qdim, 2) maps 
        """

        # init params.
        self.qdim = qdim                # 1p hilbert space dim
        self.datatype = np.int8 if self.qdim < 11 else np.int16        # datatype dimension

        # circuit params.
        self.Nq = Nqudits                           # Nqudits
        self.Nc = Ncirc                             # ensemble size
        self.T  = T if not debug else 5             # evolution time/depth
        self.T_therm = 10 if not debug else 2      # Thermalization time of qdim = 2
        assert self.T > self.T_therm                
        self.T_steady = self.T - self.T_therm       

        # evolution params.
        self.Ucliff = cliffs            # complete clifford set Cl(qdim, n = 1 or 2) 
        self.xzmaps = xzmaps            # pauli maps for Cl(qdim, n = 2)
        self.p = mmtprob                # mmt. prob at each site
        self.Gs = np.zeros((self.Nc, self.Nq, self.Nq*2), dtype = self.datatype)  # current stabilizer state
        self.stab_init()                # trivial state initialization
        self.OBC = OBC
        self.loop_test = True
        # observables
        # self.renyi      = np.zeros((self.Nc, self.T+1), dtype = np.float64)         # thermal + steady observable

        # evolve
        if type(xzmaps) != None and self.Ucliff.shape[-1] == 2:                     
            self.evolution_type = "dynamic"
            # dynamic clifford sampling
            # check: Cl(qdim, 2) maps are provided AND Ucliff are Cl(qdim, 1)
            self.Cl_n2_dim  = self.xzmaps.shape[0]       # number of unique XZ maps in Cl(d,n=2)
            self.cliff_dim  = self.xzmaps.shape[-1]      # unitary matrix dimension, e.g. Cl(d,n=2) => Matrix is 4x4

            if self.OBC and not self.loop_test:
                print("Running OBC")
                self.evolve_dynamic_cliffords_OBC()

            if self.OBC and self.loop_test:
                print("Running OBC for loop indep testing")
                self.evolve_dynamic_cliffords_OBC_loop()
                
                # show stabilizer structure
                print(self.Gs)
                print(self.Gs[:,:,:self.Nq]+self.Gs[:,:,self.Nq:])
                
                # test that the stabilizer is correct
                self.validate_genset()
                
                # check disentanglement
                self.loop_disentanglement_test()


            else:
                self.evolve_dynamic_cliffords()
    
    def loop_disentanglement_test(self):
        assert self.Nq==4
        for i in range(self.qdim):
            for j in range(self.qdim):
                Gs_copy = self.Gs.copy()
                flag = 1
                
                print(i,j, Gs_copy[:,0])
                Gs_copy[:,0] += Gs_copy[:,1]*i
                Gs_copy[:,0] += Gs_copy[:,2]*j
                Gs_copy %= self.qdim
                if Gs_copy[:,0,[1,2,5,6]].sum() == 0:
                    flag = 0
                print(i,j, Gs_copy[:,0], flag if flag else f"{flag} -- INDEP." )
            

    def random_cliff_dynamic(self):
        """
            sample random Cl(d, n=2) given Cl(d, n=1)
            using a modified Ali-Algorithm
            
            Note:
            Doesn't scale well with ensemble size
            => treat ensembles independently
        """

        Xn, Zn = self.xzmaps[np.random.choice(self.Cl_n2_dim)]                  # sample random map
        Nq_Cliff = 2   
                                                                 # 
        for i in range(Nq_Cliff):
            # Identify first anticommuting qudit - without preserving commutation relations
            if not comm_check(np.array([Xn[i],Xn[i+Nq_Cliff]]),np.array([Zn[i],Zn[i+Nq_Cliff]]), self.qdim) == 0:
                first = i
                break

        Xtrans, Ztrans = np.identity(self.cliff_dim, dtype = self.datatype).reshape(2, Nq_Cliff, 2*Nq_Cliff)
        # Xtrans = np.zeros((Nq_Cliff, 2*Nq_Cliff), dtype = self.datatype)
        # Xtrans[:, :Nq_Cliff] = np.identity(Nq_Cliff, dtype = self.datatype)
        Xtrans[first] = Xn
        Xtrans[[0, first]] = Xtrans[[first, 0]] # the first row is the initial, fixed  stabilizer

        # Ztrans = np.zeros((Nq_Cliff, 2*Nq_Cliff), dtype = self.datatype)
        # Ztrans[:, Nq_Cliff:] = np.identity(Nq_Cliff, dtype = self.datatype)
        Ztrans[first] = Zn
        Ztrans[[0, first]] = Ztrans[[first, 0]] # the first row is the initial, fixed  stabilizer

        for i in range(1, Nq_Cliff): 

            # make sure that Zi commutes with all Xj and Zj with j<i
            for j in range(i):
                comm_check_zixj = comm_check(Ztrans[i], Xtrans[j], self.qdim)
                # if comm_check(Ztrans[i], Xtrans[j], self.qdim) != 0:
                #     for _ in range(self.qdim - comm_check(Ztrans[i], Xtrans[j], self.qdim)):
                #         Ztrans[i] +=  Ztrans[j] 
                #     Ztrans[i] %=  self.qdim

                if comm_check_zixj != 0:
                    Ztrans[i] +=  (self.qdim - comm_check_zixj) * Ztrans[j] 
                    Ztrans[i] %=  self.qdim
 
                comm_check_zizj = comm_check(Ztrans[i], Ztrans[j], self.qdim)
                # if comm_check(Ztrans[i], Ztrans[j], self.qdim) != 0:
                #     for _ in range(comm_check(Ztrans[i], Ztrans[j], self.qdim)):
                #         Ztrans[i] +=  Xtrans[j] 
                #     Ztrans[i] %=  self.qdim

                if comm_check_zizj != 0:
                    Ztrans[i] +=  comm_check_zizj * Xtrans[j] 
                    Ztrans[i] %=  self.qdim

                # # TODO: remove this later
                if not comm_check(Ztrans[i], Ztrans[j], self.qdim) == 0 or not comm_check(Ztrans[i], Xtrans[j], self.qdim) == 0:
                    assert 0, "Zi commutation check failure"

            # find a row that does not commute with Zi, and call it Xi
            foundPair = False

            temp_x = Xtrans[i].copy()
            while comm_check(Xtrans[i], Ztrans[i], self.qdim) != -1%self.qdim:
                Xtrans[i] += temp_x
                Xtrans[i] %= self.qdim

            # make sure that Xi commutes with all Xj and Zj with j<i
            for j in range(i):
                comm_check_xixj = comm_check(Xtrans[i], Xtrans[j], self.qdim)
                # if comm_check(Xtrans[i], Xtrans[j], self.qdim) != 0:
                #     for _ in range(self.qdim - comm_check(Xtrans[i], Xtrans[j], self.qdim)):
                #         Xtrans[i] +=  Ztrans[j] 
                #     Xtrans[i] %=  self.qdim

                if comm_check_xixj != 0:
                    Xtrans[i] += (self.qdim - comm_check_xixj)* Ztrans[j] 
                    Xtrans[i] %= self.qdim


                comm_check_xizj = comm_check(Xtrans[i], Ztrans[j], self.qdim)
                # if comm_check(Xtrans[i], Ztrans[j], self.qdim) != 0:
                #     for _ in range(comm_check(Xtrans[i], Ztrans[j], self.qdim)):
                #         Xtrans[i] +=  Xtrans[j] 
                #     Xtrans[i] %=  self.qdim

                if comm_check_xizj != 0:
                    Xtrans[i] += (comm_check_xizj)*Xtrans[j] 
                    Xtrans[i] %= self.qdim


        Xtrans[[0,Nq_Cliff-1]] = Xtrans[[Nq_Cliff-1, 0]]          # arrange according to basis
        Ztrans[[0,Nq_Cliff-1]] = Ztrans[[Nq_Cliff-1, 0]]
        U2 = np.concatenate((Xtrans, Ztrans))
        
        V = self.Ucliff[np.random.choice(self.Ucliff.shape[0])]
        # k = 1
        # Vc = V.copy()
        # V = np.insert(V, (k,2*k), 0, axis = 0)
        # V = np.insert(V, (k,2*k), 0, axis = 1)
        # V[k,k] = 1
        # V[2*k+1,2*k+1] = 1


        U1 = np.identity(self.cliff_dim, dtype = self.datatype)
        U1[[0], [0,2]] = V[[0]]
        U1[[2], [0,2]] = V[[1]]
        # print("\n",F,"\n")
        # print(np.all(F==V))
        return (U1@U2)%self.qdim

    def stab_init(self):
        # Unentangled {Z1, Z2 ...Zn} stabilized states
        self.Gs[:,:,self.Nq:] = np.identity(self.Nq)

        # Unentangled {X1, X2 ...Xn} stabilized states
        # self.Gs[:,:,:self.Nq] = np.identity(self.Nq)

    def get_layers_dynamic(self):
        """
        Returns an even-odd layer pair of 
        Clifford unitaries for the ensemble
        """ 
        return np.array([self.random_cliff_dynamic() for _ in range(self.Nc * self.Nq)],
                 dtype = self.datatype).reshape(2, self.Nc,self.Nq//2, self.cliff_dim, self.cliff_dim)

    def get_layers_dynamic_OBC(self):
        """
        Returns an even-odd layer pair of 
        Clifford unitaries for the ensemble
        with Open Boundary Conditions
        """ 
        return np.array([self.random_cliff_dynamic() for _ in range(self.Nc * (self.Nq - 1))],
                 dtype = self.datatype).reshape(self.Nc, self.Nq - 1, self.cliff_dim, self.cliff_dim)
        # return np.array([self.random_cliff_dynamic() for _ in range(self.Nc * self.Nq)],
                #  dtype = self.datatype).reshape(2, self.Nc,self.Nq//2, self.cliff_dim, self.cliff_dim)


    def get_layers_static(self):
        """
        Returns an even-odd layer pair of 
        Clifford unitaries for the ensemble
        """

        NUnit = self.Ucliff.shape[0]             # number of unitaries in the group
        L1_choice = np.random.choice(NUnit, size = (self.Nc, self.Nq//2))
        L2_choice = np.random.choice(NUnit, size = (self.Nc, self.Nq//2))
        L1 = self.Ucliff[L1_choice]
        L2 = self.Ucliff[L2_choice]
        return np.array([L1, L2])

    def evolve_dynamic_cliffords(self):
        """
        Evolution under dynamically generated random Clifford unitaries
        """
        t_init_ev = time()

        # self.renyi[:, 0] = self.entropy(0, int(self.Nq/2)-1)    # initial obs.

        for t in range(self.T_therm):                           # Thermalization evolution
            if t%10==0:
                print(f"{t = }")
            Ut = self.get_layers_dynamic()                      # one pair of layers for each traj. 
            for k in [0,1]:                                     # even/odd layers
                for nj, j in enumerate(range(k, self.Nq, 2)):   # alternate qudits
                    ind = [j, (j+1)%self.Nq]                    # x indices
                    ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                    self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                    # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%self.qdim       # alternative  : S@U
        
        assert self.Nc == 1, "single-traj test"
        while N45_entropy_struct(self.Gs[0], self.qdim) != '1111-2222':
            t += 1
            if t%10==0:
                print(f"{t = }")

            Ut = self.get_layers_dynamic()                      # one pair of layers for each traj. 
            for k in [0,1]:                                     # even/odd layers
                for nj, j in enumerate(range(k, self.Nq, 2)):   # alternate qudits
                    ind = [j, (j+1)%self.Nq]                    # x indices
                    ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                    self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
            
        t_fin_ev = time()
        print(f"Runtime = {t_fin_ev - t_init_ev:.6f}, p = {self.p}, qdim = {self.qdim}, Nq = {self.Nq}, Nc = {self.Nc}, T = {self.T}")

    def evolve_dynamic_cliffords_OBC(self):
        """
        Evolution under dynamically generated random Clifford unitaries
        """
        t_init_ev = time()

        # self.renyi[:, 0] = self.entropy(0, int(self.Nq/2)-1)    # initial obs.

        for t in range(self.T_therm):                           # Thermalization evolution
            if t%10==0:
                print(f"{t = }")
            Ut = self.get_layers_dynamic_OBC()                      # one pair of layers for each traj. 
            inds = [j for k in [0, 1] for nj, j in enumerate(range(k, self.Nq - 1, 2))]
            for n_ind, ind in enumerate(inds):
                ind = [ind, (ind+1)%self.Nq]                    # x indices
                ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[:,n_ind], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%self.qdim       # alternative  : S@U
        
        assert self.Nc == 1, "single-traj test"
        while N45_entropy_struct(self.Gs[0], self.qdim) != '1111-2222':
            t += 1
            if t%10==0:
                print(f"{t = }")

            Ut = self.get_layers_dynamic_OBC()                      # one pair of layers for each traj. 
            inds = [j for k in [0, 1] for nj, j in enumerate(range(k, self.Nq - 1, 2))]
            for n_ind, ind in enumerate(inds):
                ind = [ind, (ind+1)%self.Nq]                    # x indices
                ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[:,n_ind], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%self.qdim       # alternative  : S@U
            
        t_fin_ev = time()
        print(f"Runtime = {t_fin_ev - t_init_ev:.6f}, p = {self.p}, qdim = {self.qdim}, Nq = {self.Nq}, Nc = {self.Nc}, T = {self.T}")

    def evolve_dynamic_cliffords_OBC_loop(self):     
        """
        Evolution under dynamically generated random Clifford unitaries
        """
        t_init_ev = time()

        # self.renyi[:, 0] = self.entropy(0, int(self.Nq/2)-1)    # initial obs.

        for t in range(self.T_therm):                           # Thermalization evolution
            if t%10==0:
                print(f"{t = }")
            Ut = self.get_layers_dynamic_OBC()                      # one pair of layers for each traj. 
            inds = [j for k in [0, 1] for nj, j in enumerate(range(k, self.Nq - 1, 2))]
            for n_ind, ind in enumerate(inds):
                ind = [ind, (ind+1)%self.Nq]                    # x indices
                ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%self.qdim       # alternative  : S@U
                
                # thermalize first and last stabilizers
                self.Gs[:, 0, ind] = np.einsum("ecr, ec -> er", Ut[:,n_ind], self.Gs[:, 0, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                self.Gs[:, -1, ind] = np.einsum("ecr, ec -> er", Ut[:,n_ind], self.Gs[:, -1, ind])%self.qdim         # apply unitary: (U.T@S.T).T

                if ind[0] == 1:
                    # thermalize middle stabilizers
                    self.Gs[:, 1, ind] = np.einsum("ecr, ec -> er", Ut[:,n_ind], self.Gs[:, 1, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                    self.Gs[:, 2, ind] = np.einsum("ecr, ec -> er", Ut[:,n_ind], self.Gs[:, 2, ind])%self.qdim         # apply unitary: (U.T@S.T).T


        # assert self.Nc == 1, "single-traj test"
        while np.all(N45_entropy_struct(self.Gs, self.qdim) != '1111-2020') or self.N45_comm_test() >0  :
            t += 1
            if t%10==0:
                print(f"{t = }")

            Ut = self.get_layers_dynamic_OBC()                      # one pair of layers for each traj. 
            inds = [j for k in [0, 1] for nj, j in enumerate(range(k, self.Nq - 1, 2))]
            for n_ind, ind in enumerate(inds):
                ind = [ind, (ind+1)%self.Nq]                    # x indices
                ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                # self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[:,n_ind], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%self.qdim       # alternative  : S@U
                                # thermalize first and last stabilizers
                self.Gs[:, 0, ind] = np.einsum("ecr, ec -> er", Ut[:,n_ind], self.Gs[:, 0, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                self.Gs[:, -1, ind] = np.einsum("ecr, ec -> er", Ut[:,n_ind], self.Gs[:, -1, ind])%self.qdim         # apply unitary: (U.T@S.T).T

                if ind[0] == 1:
                    # thermalize middle stabilizers
                    self.Gs[:, 1, ind] = np.einsum("ecr, ec -> er", Ut[:,n_ind], self.Gs[:, 1, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                    self.Gs[:, 2, ind] = np.einsum("ecr, ec -> er", Ut[:,n_ind], self.Gs[:, 2, ind])%self.qdim         # apply unitary: (U.T@S.T).T
            
        t_fin_ev = time()
        print(f"Runtime = {t_fin_ev - t_init_ev:.6f}, p = {self.p}, qdim = {self.qdim}, Nq = {self.Nq}, Nc = {self.Nc}, T = {self.T}")

    def N45_comm_test(self):
        circ_sum = 0
        for ncirc, circ, in enumerate(range(self.Nc)):
            circ_sum += np.abs(comm_check(self.Gs[circ,0], self.Gs[circ, -1], self.qdim))   # must be 0
            circ_sum += np.abs(comm_check(self.Gs[circ,0], self.Gs[circ, 1], self.qdim))    # must be 0
            circ_sum += np.abs(comm_check(self.Gs[circ,0], self.Gs[circ, 2], self.qdim))    # must be 0
            circ_sum += np.abs(comm_check(self.Gs[circ,-1], self.Gs[circ, 1], self.qdim))   # must be 0
            circ_sum += np.abs(comm_check(self.Gs[circ,-1], self.Gs[circ, 2], self.qdim))   # must be 0
        return circ_sum




    def evolve_static_cliffords(self):
        """
        Evolution under pre-sampled random Clifford unitaries
        """
        # Approach 1:
        # Extend the unitaries and combine them - apply one for each layer

        # Approach 2: Implemented
        # Extract state vector - apply unitary - replace back

        t_init_ev = time()

        self.renyi[:, 0] = self.entropy(0, int(self.Nq/2)-1)    # initial obs.

        for t in range(self.T_therm):
            if t%100==0:
                print(f"{t = }")
            Ut = self.get_layers_static()                              # one pair of layers for each traj. 
            for k in [0,1]:                                     # even/odd layers
                for nj, j in enumerate(range(k, self.Nq, 2)):   # alternate qudits
                    ind = [j, (j+1)%self.Nq]                    # x indices
                    ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                    self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                    # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%self.qdim       # alternative  : S@U
                self.measure()
                # self.validate_genset()
            self.renyi[:, t+1] = self.entropy(0, int(self.Nq/2)-1)

        for t in range(self.T_steady):
            if t%100==0:
                print(f"{t + self.T_therm = }")
            Ut = self.get_layers_static()                              # one pair of layers for each traj. 
            for k in [0,1]:                                     # even/odd layers
                for nj, j in enumerate(range(k, self.Nq, 2)):   # alternate qudits
                    ind = [j, (j+1)%self.Nq]                    # x indices
                    ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                    self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                    # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%self.qdim       # alternative  : S@U
                self.measure()
                # self.validate_genset()
            self.renyi[:, self.T_therm+t+1] = self.entropy(0, int(self.Nq/2)-1)
            mi_t = (self.entropy(0, int(self.Nq/8)-1) + 
                    self.entropy(self.Nq//2, self.Nq//2 + int(self.Nq/8)-1) - 
                    self.entropy_general([0, self.Nq//2], [int(self.Nq/8)-1, self.Nq//2 + int(self.Nq/8)-1]))
            self.mutual_inf[:] += mi_t
            self.mutual_inf_sq[:] += mi_t ** 2 
            self.renyi_prof[:] += self.entropy_profile()
 
        self.renyi_avg = np.average(self.renyi, axis = 0)
        self.renyi_sq_avg = np.average(self.renyi ** 2, axis = 0)
        self.renyi_prof_avg = np.average(self.renyi_prof/self.T_steady, axis = 0)       
        self.mutual_inf_avg = np.average(self.mutual_inf/self.T_steady, axis = 0)       
        self.mutual_inf_sq_avg = np.average(self.mutual_inf_sq/self.T_steady, axis = 0)
        t_fin_ev = time()
        print(f"Runtime = {t_fin_ev - t_init_ev:.6f}, p = {self.p}, qdim = {self.qdim}, Nq = {self.Nq}, Nc = {self.Nc}, T = {self.T}")

    def entropy_profile(self):
        """
        Effectively does:
        # for nq in range(self.Nq-1):
        #     self.entropy_general([0], [nq]))
        """
        return np.array(list(it.starmap(self.entropy_general, zip(it.repeat(0,self.Nq-1), it.count(0,1))))).T

    def entropy_general(self, nodes_in : np.ndarray, nodes_out: np.ndarray):
        """ 
        Return the Renyi entropy, in stabilizer rep, 
        for a 1D partition 

        nodes_in  = initial qudit indices
        nodes_out = final   qudit indices
        """
        # SKIP - assert disjointedness 
        # implement periodicity
        
        if type(nodes_in) == int:
            nodes_in = [nodes_in]
            nodes_out = [nodes_out]

        inds = list(range(2*self.Nq))
        a_inds = list(it.chain.from_iterable((range(i,j + 1) for i,j in zip(nodes_in, nodes_out))))
        a_inds += list(map(self.Nq .__add__, a_inds))                                   # indices in a-part. - without modulo
        b_inds = np.setdiff1d(np.arange(2*self.Nq), np.array(a_inds)%(2*self.Nq))       # indices in a-part. - without modulo - iterate
        gen_copy = self.Gs.copy()
        indep_gens = np.zeros((self.Nc), dtype=np.float32)

        for circ in range(self.Nc):                                         # for each traj.
            for b_ind in b_inds:                                            # iterate b-indices/columns
                b_indx = np.arange(self.Nq)[gen_copy[circ,:,b_ind]!=0]      # identify anti-gens
                if b_indx.shape[0]:
                    # print(f"{b_ind = }", "\n", gen_copy[circ])
                    valsx = gen_copy[circ,:,b_ind][gen_copy[circ,:,b_ind] != 0]     # anti-gen values
                    old_gen = gen_copy[circ, b_indx[0]]                             # first anti-gen
                    addsx = ((self.qdim - valsx) * pow(int(valsx[0]), -1, mod = self.qdim))%self.qdim       # required multiplication
                    gen_copy[circ, b_indx] += np.tensordot(addsx, old_gen, axes = 0)
                    gen_copy[circ, b_indx] %= self.qdim
            # print("final\n", gen_copy, "\nsum = ", np.count_nonzero(gen_copy[circ].sum(axis = 1)), len(a_inds)*0.5)
            indep_gens[circ] = np.count_nonzero(gen_copy[circ].sum(axis = 1))
        return len(a_inds)*0.5 - indep_gens

    def entropy(self, ai:int, af:int):
        """
        Return Renyi entropy for stabilizer bipartition
        http://arxiv.org/abs/quant-ph/0406168v1
        """

        absdiff = np.abs(ai-af)
        assert absdiff <= self.Nq - 1, "Incorrect partition specification"      # ensure the partition is within
        assert ai-af != 0, "Incorrect partition specification"                  # the number of qubits
        
        inds = list(range(2*self.Nq))
        sign = int(0.5*(1 - (af-ai)/absdiff))                                   # test: af>ai (0) or ai>af (1)
        a_inds = inds[ai:self.Nq*sign + af + 1]
        a_inds += list(map(self.Nq .__add__, a_inds))                                   # indices in a-part. - without modulo
        b_inds = np.setdiff1d(np.arange(2*self.Nq), np.array(a_inds)%(2*self.Nq))       # indices in a-part. - without modulo - iterate
        gen_copy = self.Gs.copy()
        indep_gens = np.zeros((self.Nc), dtype=np.float32)

        for circ in range(self.Nc):                                         # for each traj.
            for b_ind in b_inds:                                            # iterate b-indices/columns
                b_indx = np.arange(self.Nq)[gen_copy[circ,:,b_ind]!=0]      # identify anti-gens
                if b_indx.shape[0]:
                    valsx = gen_copy[circ,:,b_ind][gen_copy[circ,:,b_ind] != 0]     # anti-gen values
                    old_gen = gen_copy[circ, b_indx[0]]                             # first anti-gen
                    addsx = ((self.qdim - valsx) * pow(int(valsx[0]), -1, mod = self.qdim))%self.qdim       # required multiplication
                    gen_copy[circ, b_indx] += np.tensordot(addsx, old_gen, axes = 0)
                    gen_copy[circ, b_indx] %= self.qdim
            indep_gens[circ] = np.count_nonzero(gen_copy[circ].sum(axis = 1))
        return len(a_inds)*0.5 - indep_gens

    def measure(self):
        mset = 1*(np.random.rand(self.Nc, self.Nq) < self.p).reshape(self.Nc, -1)      # select qubits independently
        for circ in range(mset.shape[0]):                               # for each traj.
            for mes in range(mset.shape[1]):                            # for each mmt./qudit
                indsx = np.arange(self.Nq)[self.Gs[circ,:,mes]!=0]
                if mset[circ,mes] and indsx.shape[0]:                   # IF mmt AND IF antigen 
                    valsx = self.Gs[circ,:,mes][self.Gs[circ,:,mes] != 0]
                    old_gen = self.Gs[circ, indsx[0]]                   # first anti-gen

                    addsx = ((self.qdim - valsx) * pow(int(valsx[0]), -1, mod = self.qdim))%self.qdim
                    self.Gs[circ, indsx] += np.tensordot(addsx, old_gen, axes = 0)
                    self.Gs[circ, indsx] %= self.qdim
                    
                    new_gen = np.zeros(self.Nq * 2, dtype = self.datatype)
                    new_gen[self.Nq + mes ] = 1 #np.random.randint(1, self.qdim)          # TODO : See TODO #2 below   
                    self.Gs[circ, indsx[0]] = new_gen

                    # 1 TODO: Verify Gottesmanns' claim that there will never be an all commuting operator - DONE = FALSE
                    # 2 TODO: Verify whether the replaced stabilizer is random based on collapse - DONE it is not
                    # 3 TODO: Check the eigenvalue of Xd and Zd. - DONE - DG made the correct claim. 

    def validate_genset(self):
        """
        Function to verify that the generating set is a set
        of commuting Pauli strings through the evolution
        """
        for circ in range(self.Nc):
            circsum = 0
            for i in range(self.Gs.shape[1]):
                for j in range(i+1, self.Gs.shape[1]):
                    circsum += comm_check(self.Gs[circ, i], self.Gs[circ, j], self.qdim)
                    if circsum:
                        assert 0, f"Generating set not a stabilizer, error at {circ, i, j}"

    def generate_anticomm_set(self):
        Nq_Cliff = 2                                                                        # Num. Qudits for Cliff action
        acomm = lambda x: comm_check(x[0], x[1], self.qdim) == (-1%self.qdim)               # filtering function !lambda function possibly slow
        xzcombs = np.array(list(it.product(list(it.product(list(range(self.qdim)), repeat = 2*Nq_Cliff))[1:], repeat = 2)), dtype = self.datatype)     # generates all combintations
        self.xzmaps = np.array(list(filter(acomm, xzcombs)))
        print("Anti-Comm Generated\n")                                                             # retain anti. combinations

    def save_to_dict(self):
        """
        Save results and run parameters to a dictionary
        """
        run_data = {}
        run_data["qdim"] = self.qdim
        run_data["datatype"] = self.datatype
        run_data["Nq"] = self.Nq
        run_data["Nc"] = self.Nc
        run_data["T"] = self.T
        run_data["T_therm"] = self.T_therm
        run_data["T_steady"] = self.T_steady
        run_data["p"] = self.p

        run_data["renyi"] = self.renyi_avg
        run_data["renyi_sq"] = self.renyi_sq_avg
        run_data["renyi_prof"] = self.renyi_prof_avg
        run_data["mutual_inf"] = self.mutual_inf_avg
        run_data["mutual_inf_sq"] = self.mutual_inf_sq_avg
        filename = f"cliff_{self.evolution_type}_d{self.qdim}_L{self.Nq}_p{self.p}_T{self.T}_therm{self.T_therm}"
        print(f"Saving: {filename}")

        with bz2.BZ2File(filename + ".pbz2", 'wb') as f:
            pickle.dump(run_data, f)


def comm_check(ps1, ps2, qdim = 2):
    """
    Symplectic product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"
    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]-ps1[:N]@ps2[N:2*N])%qdim


def entropy(Gs_ORIG, qdim, ai:int, af:int):
    """
    Return Renyi entropy for stabilizer bipartition
    http://arxiv.org/abs/quant-ph/0406168v1
    """
    Gs = Gs_ORIG.copy()
    Nq = Gs.shape[0]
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

def N45_entropy_struct(Gs_steady, qdim):

    Nc = Gs_steady.shape[0]
    entropies_nUnit_ensemble = []
    for circ in range(Nc):
        # measure ent structure
        entropies_nUnit = ''

        # 1-site entropies
        for i in range(Nq):
            entropies_nUnit+=str(int(entropy(Gs_steady[circ], int(qdim), i, i)))
        entropies_nUnit+='-'
        
        # 2-site entropies
        for i in range(Nq-1):
            entropies_nUnit+=str(int(entropy(Gs_steady[circ], int(qdim), i, i+1)))
        entropies_nUnit+=str(int(entropy(Gs_steady[circ], int(qdim), 1, Nq-2)))
        entropies_nUnit_ensemble.append(entropies_nUnit)
    return np.array(entropies_nUnit_ensemble)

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


if __name__ == "__main__":
    cliff_dir       = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/cliff_Alg_Ali/"      # directory containing complete Cl(d,2) sets
    xzmap_dir       = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/XZ_maps/"            # directory containing Cl(d,2) maps
    # save_dir        = "/home/t30/all/ge85cip/Documents/CMT_Thesis/circuit/data/circuit/LCFD_data/data_dicts/"    # directory to save the dictionary to

    Nq_Cliff = 2
    Nq = 4
    qdims = np.array([2, 3]) #, 3, 5, 7, 11])
    Ncirc = 1
    T = 100
    debug = 0
    mmtprob = 0
    print(f"{debug = }")
    
    for nqdim, qdim in enumerate(qdims):
        qdim = int(qdim)
        # import cliffords for each qdim
        cliff1_filename  = f"cliff_d{qdim}_n1_Alg_Ali.xz"
        cliff2_filename  = f"cliff_d{qdim}_n2_Alg_Ali.xz"
        xzmap_filename  = f"xzmaps_d{qdim}_n2.xz"

        with lzma.open(cliff_dir + cliff1_filename, "rb") as cliff_file:
            cliff_d_n1 = pickle.load(cliff_file)

        with lzma.open(xzmap_dir + xzmap_filename, "rb") as xzmap_file:
            xzmap_d_n2 = pickle.load(xzmap_file)

        cc = LCFD(qdim, Nq, Ncirc, T, cliff_d_n1, mmtprob, xzmap_d_n2, debug = debug, OBC = 1)
        Gs_steady = cc.Gs[0]
        # print(N45_entropy_struct(Gs_steady, qdim))
    
        # datatype = np.int16 if qdim > 7 else np.int8
        # count_XZN2 = cliff_order(qdim,2)//cliff_order(qdim,1)       # No. of XZ-N2 maps
        # count_XZN1 = cliff_order(qdim,1)                           # No. of XZ-N1 maps/unitaries

        # for nxzm in range(count_XZN2):                                   # iterate over XZ-N2 maps
        #     # XZ_N2 = np.fromiter(next(cliff2_iter), dtype = datatype).reshape(2,4)            
        #     XZ_N2 = xzmap_d_n2[nxzm]
        #     U2 = random_cliff_dynamic(XZ_N2[0], XZ_N2[1], qdim)
            
        #     for nUnit in range(count_XZN1):
        #         # print(nxzm*count_XZN1 + nUnit)
        #         # U1 = np.fromiter(next(cliff1_iter_copies[nxzm]), dtype = datatype).reshape(2, 2)
        #         U1 = cliff_d_n1[nUnit]

        #         U1_ext = np.identity(2 * Nq_Cliff, dtype = datatype)
        #         U1_ext[[0], [0,2]] = U1[[0]]
        #         U1_ext[[2], [0,2]] = U1[[1]]
        #         V = (U1_ext@U2)%qdim

        #         # apply unitary
        #         j   = 1
        #         ind = [j, (j+1)%Nq]                    # x indices
        #         ind += list(map(Nq .__add__, ind))     # (x,z) indices
        #         # Gs[:, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
        #         Gs_steady[:, ind] = np.einsum("cr, gc -> gr", V, Gs_steady[:, ind])%qdim         # apply unitary: (U.T@S.T).T

        #         if entropy(Gs_steady, int(qdim), 0, 1) == 0:
        #             print(nxzm*count_XZN1 + nUnit)




# Tasks:
#. Evolve for 30-40 gates
#. Apply all unitaries on the central link
#. Count number of unitaries which completely disentangle
#. Perform 200 trajectories. 
#. Move from d = 2, 3, 5. (applying all 7 unitaries is excruciating)
