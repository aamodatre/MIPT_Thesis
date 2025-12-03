
# in-built libraries
import os, subprocess
import lzma, pickle, bz2
from functools import partial
import itertools as it
from time import time
from multiprocessing import Pool

# library imports
import numpy as np
import matplotlib.pyplot as plt


# TODO: TASKS to improve simulations
# 1. DONE: Split T into T_thermalization + T_steady_evolution
# 2. SKIP: Consider logspace sampling for T_thermalization (*Not necessary since short T_therm*)
# 3. Observable List
#  . DONE: Renyi entropy (S)  (@ T_therm + T_steady)  + Fluctuations
#  . DONE: Entropy Profile    (Renyi entropy at each bond - @ T_steady)
#  . DONE: Mutual information (MI) (@ T_steady) 
#  
# 4. Steady state observables (e.g. MI, not S)
#  . DONE: only measure in T_steady_evolution
#  . DONE: consider updating the observable variable - don't store an array
#
# 5. Save the run as a dictionary (for my beloved publication :3)
# 6. Consider: storing stabilizers at the end of T_therm
# 7. pip install --upgrade numpy==1.26.4

class LCFD(object):
    """
    Li-Chen-Fischer circuits for d-dim single particle Hilbert space
    """

    def __init__(self, qdim:int, Nqudits:int, Ncirc:int, T:int, cliffs : np.ndarray, mmtprob:float, xzmaps = None, debug = 0):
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
        self.T  = 2 * int(np.ceil(self.Nq/2)) if not debug else 5             # evolution time/depth
        self.T_therm = int(np.ceil(self.Nq/2)) if not debug else 2        # Thermalization time of qdim = 2
        assert self.T >= self.T_therm                
        self.T_steady = self.T - self.T_therm       # Evolution occuring steadily

        # evolution params.
        self.Ucliff = cliffs            # complete clifford set Cl(qdim, n = 1 or 2) 
        self.xzmaps = xzmaps            # pauli maps for Cl(qdim, n = 2)
        self.p = mmtprob                # mmt. prob at each site
        self.Gs = np.zeros((self.Nc, self.Nq, self.Nq*2), dtype = self.datatype)  # current stabilizer state
        self.stab_init()                # trivial state initialization

        # observables
        self.renyi      = np.zeros((self.Nc, self.T+1), dtype = np.float64)         # thermal + steady observable
        self.renyi_sq   = np.zeros((self.Nc, self.T+1), dtype = np.float64)         # thermal + steady observable
        
        self.renyi_prof = np.zeros((self.Nc, self.Nq - 1), dtype = np.float64)      # steady-obs = Paige-like curve
        self.renyi_prof_T = np.zeros((self.Nc, self.T+1, self.Nq-1), dtype = np.float64)      # steady-obs = Paige-like curve
        
        self.mutual_inf = np.zeros((self.Nc), dtype = np.float64)                   # steady obs = disjoint entropy
        self.mutual_inf_sq = np.zeros((self.Nc), dtype = np.float64)                # steady obs = fluctuations
        
        self.mset = np.zeros((self.Nc, 2*self.T, self.Nq), dtype = np.int8)

        # evolve
        if type(xzmaps) != None and self.Ucliff.shape[-1] == 2:                     
            # dynamic clifford sampling
            # self.evolution_type = "dynamic"
            self.evolution_type = "pyramid"

            # check: Cl(qdim, 2) maps are provided AND Ucliff are Cl(qdim, 1)
            self.Cl_n2_dim  = self.xzmaps.shape[0]       # number of unique XZ maps in Cl(d,n=2)
            self.cliff_dim  = self.xzmaps.shape[-1]      # unitary matrix dimension, e.g. Cl(d,n=2) => Matrix is 4x4
            # self.evolve_dynamic_cliffords()
            self.evolve_pyramid_cliffords()

        else:
            # static clifford sampling
            self.evolution_type = "static"
            # self.evolve_static_cliffords()
        
        # self.save_to_dict()           # do not use when running in parallel
        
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

    def get_layers_pyramid(self, num_gates):
        """
        Returns a single layer or random Clifford unitaries 
        following a pyramidal configuration layer pair of 
        """
        return np.array([self.random_cliff_dynamic() for _ in range(self.Nc * num_gates)],
                 dtype = self.datatype).reshape(self.Nc, num_gates, self.cliff_dim, self.cliff_dim)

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

        self.renyi[:, 0] = self.entropy(0, int(self.Nq/2)-1)    # initial obs.
        self.renyi_prof_T[:, 0, :] += self.entropy_profile()

        for t in range(self.T_therm):                           # Thermalization evolution
            if t%100==0:
                print(f"{t = }")
            Ut = self.get_layers_dynamic()                      # one pair of layers for each traj. 
            for k in [0,1]:                                     # even/odd layers
                for nj, j in enumerate(range(k, self.Nq, 2)):   # alternate qudits
                    ind = [j, (j+1)%self.Nq]                    # x indices
                    ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                    self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                    # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%self.qdim       # alternative  : S@U
                
                self.t_mset = 2*t+k
                self.measure()
                # self.validate_genset()
                # self.renyi[:, t+1] += self.entropy(0, int(self.Nq/2)-1)/2
                self.renyi_prof_T[:, 2*t+k+1, :] += self.entropy_profile()
            # self.renyi[:, t+1] = self.entropy(0, int(self.Nq/2)-1)

        for t in range(self.T_steady):                          # Steady state evolution
            if t%100==0:
                print(f"{t + self.T_therm = }")
            Ut = self.get_layers_dynamic()                      # one pair of layers for each traj. 
            for k in [0,1]:                                     # even/odd layers

                for nj, j in enumerate(range(k, self.Nq, 2)):   # alternate qudits
                    ind = [j, (j+1)%self.Nq]                    # x indices
                    ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                    self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                    # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%self.qdim       # alternative  : S@U
                
                self.t_mset = 2*t+k
                self.measure()
                # self.validate_genset()
                # self.renyi[:, t+1] += self.entropy(0, int(self.Nq/2)-1)/2
                self.renyi_prof_T[:, 2*t+k+1, :] += self.entropy_profile()

                ###########################
                # TODO : Uncomment
                # renyi_profile_t = self.entropy_profile()/2
                # self.renyi_prof[:] += renyi_profile_t
                # self.renyi[:, self.T_therm + t + 1] += renyi_profile_t[:, (self.Nq//2) -1]   # self.entropy(0, int(self.Nq/2)-1)/2
                # # self.renyi[:, self.T_therm + t + 1] += self.entropy(0, int(self.Nq/2)-1)/2
                # if self.Nq >= 32:
                #     mi_t = (self.entropy(0, int(self.Nq/8)-1) + 
                #             self.entropy(self.Nq//2, self.Nq//2 + int(self.Nq/8)-1) - 
                #             self.entropy_general([0, self.Nq//2], [int(self.Nq/8)-1, self.Nq//2 + int(self.Nq/8)-1]))
                #     self.mutual_inf[:] += (mi_t/2)
                #     self.mutual_inf_sq[:] += (mi_t/2) ** 2 
                ###########################


            # print(self.entropy(0, int(self.Nq/2)-1))
            # self.renyi[:, self.T_therm + t + 1] = self.entropy(0, int(self.Nq/2)-1)
            # mi_t = (self.entropy(0, int(self.Nq/8)-1) + 
            #         self.entropy(self.Nq//2, self.Nq//2 + int(self.Nq/8)-1) - 
            #         self.entropy_general([0, self.Nq//2], [int(self.Nq/8)-1, self.Nq//2 + int(self.Nq/8)-1]))
            # self.mutual_inf[:] += mi_t
            # self.mutual_inf_sq[:] += mi_t ** 2 
            # self.renyi_prof[:] += self.entropy_profile()

        self.renyi_avg = np.average(self.renyi, axis = 0)
        self.renyi_sq_avg = np.average(self.renyi ** 2, axis = 0)
        self.renyi_prof_avg = np.average(self.renyi_prof/self.T_steady, axis = 0)       
        self.mutual_inf_avg = np.average(self.mutual_inf/self.T_steady, axis = 0)
        self.mutual_inf_sq_avg = np.average(self.mutual_inf_sq/self.T_steady, axis = 0)

        t_fin_ev = time()
        print(f"Runtime = {t_fin_ev - t_init_ev:.6f}, p = {self.p}, qdim = {self.qdim}, Nq = {self.Nq}, Nc = {self.Nc}, T = {self.T}")

    def evolve_pyramid_cliffords(self):
        """
        Evolution under dynamically generated random Clifford unitaries in a pyramid configuration
        """
        t_init_ev = time()

        # self.renyi[:, 0] = self.entropy(0, int(self.Nq/2)-1)    # initial obs.
        self.renyi_prof_T[:, 0, :] += self.entropy_profile()    # TODO: edit to account for periodicity

        ######## thermalization ######## 
        # number of gates 
        lx = self.Nq // 2
        num_gates = int(lx * (lx + 1)/2)
        num_gates += lx if self.Nq%2!=0 else 0

        # locations of gates
        pyr_loc = [np.arange(i, self.Nq - i, 2) for i in range(self.T_therm)]
        pyr_flags = np.arange(self.Nq//2, 0, -1)
        if self.Nq % 2 !=0 :
            pyr_loc[0] = np.delete(pyr_loc[0], -1)
            pyr_flags = np.insert(pyr_flags, 0,  pyr_flags[0])
        pyr_loc = np.concatenate(pyr_loc)
        pyr_flags = np.cumsum(pyr_flags)

        # sample random gates
        Ut = self.get_layers_pyramid(num_gates)         # dims : (Nc, num_gates, 4, 4)

        for nj, j in enumerate(pyr_loc):
            j = int(j)                                  # convert to int as numpy doesn't have __add__ method
            ind = [j, (j+1)%self.Nq]                    # x indices
            ind += list(map(self.Nq.__add__, ind))         # (x,z) indices
            self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[:, nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
            entropy_check = np.where(pyr_flags == nj+1)[0]
            if entropy_check.shape[0]:
                self.renyi_prof_T[:, entropy_check[0] + 1, :] += self.entropy_profile()
        
        ######## steady evolution ######## 

        for t in range(self.T_steady):                          # Steady state evolution
            Ut = self.get_layers_dynamic()                      # one pair of layers for each traj. 
            for k in [0,1]:                                     # even/odd layers
                for nj, j in enumerate(range(k, self.Nq, 2)):   # alternate qudits
                    ind = [j, (j+1)%self.Nq]                    # x indices
                    ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                    self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T

            self.renyi_prof_T[:, t + self.T_therm + 1, :] += self.entropy_profile()

        
        # self.renyi_avg = np.average(self.renyi, axis = 0)
        # self.renyi_sq_avg = np.average(self.renyi ** 2, axis = 0)
        self.renyi_prof_T_avg = np.average(self.renyi_prof_T, axis = 0)       
        # self.mutual_inf_avg = np.average(self.mutual_inf/self.T_steady, axis = 0)
        # self.mutual_inf_sq_avg = np.average(self.mutual_inf_sq/self.T_steady, axis = 0)

        t_fin_ev = time()
        print(f"Runtime = {t_fin_ev - t_init_ev:.6f}, p = {self.p}, qdim = {self.qdim}, Nq = {self.Nq}, Nc = {self.Nc}, T = {self.T}")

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
        self.mset[:, self.t_mset,:] = mset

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

def run_parallel(seed:int, qdim:int, Nqudits:int, Ncirc:int, T:int, cliffs : np.ndarray, mmtprob:float, xzmaps = None, debug = 0):
    # np.random.seed(100 - seed)
    np.random.seed(int(time()) + seed)
    cc = LCFD(qdim, Nqudits, Ncirc, T, cliffs, mmtprob, xzmaps, debug = debug)
    return [cc.renyi_avg,
            cc.renyi_sq_avg,
            cc.renyi_prof_avg,
            cc.mutual_inf_avg,
            cc.mutual_inf_sq_avg]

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

def list_Ps():
    """
    return a list of measurement probabilities 
    for a given qdim
    """

    Ps_dict = {}

    p0 = np.arange(.0,.1, 0.02)
    p1 = np.arange(.1,.2, 0.01)
    p2 = np.arange(.2,.36, 0.02)
    p3 = np.arange(.36,.8, 0.04)
    Ps2 = np.concatenate((p0, p1, p2, p3))

    Ps_dict["2"] = Ps2

    p0 = np.arange(.0,.24, 0.02)
    p1 = np.arange(.24,.265, 0.01)
    p2 = np.arange(.265,.279, 0.005)
    p3 = np.arange(.280,.40, 0.01)
    p4 = np.arange(.4,.559, 0.02)
    p5 = np.arange(.56,.84, 0.04)
    Ps3 = np.concatenate((p0, p1, p2, p3, p4, p5))

    Ps_dict["3"] = Ps3

    p0 = np.arange(.0,.12, 0.04)
    p1 = np.arange(.12,.3, 0.02)
    p2 = np.arange(.3,.4, 0.01)
    p3 = np.arange(.4,.6, 0.02)
    p4 = np.arange(.6,.84, 0.04)
    Ps5 = np.concatenate((p0, p1, p2, p3, p4))

    Ps_dict["5"] = Ps5  

    p0 = np.arange(.0,.20, 0.04)
    p1 = np.arange(.20,.32, 0.02)
    p2 = np.arange(.32,.48, 0.01)
    p3 = np.arange(.48,.6, 0.02)
    p4 = np.arange(.6,.84, 0.04)
    Ps7 = np.concatenate((p0, p1, p2, p3, p4))

    Ps_dict["7"] = Ps7


    p0 = np.arange(.0,.24, 0.04)
    p1 = np.arange(.24,.39, 0.02)
    p2 = np.arange(.40,.559, 0.01)
    p3 = np.arange(.56,.68, 0.02)
    p4 = np.arange(.68,.84, 0.04)
    Ps11 = np.concatenate((p0, p1, p2, p3, p4))

    Ps_dict["11"] = Ps11

    p0 = np.arange(.0,.24, 0.04)
    p1 = np.arange(.24,.39, 0.02)
    p2 = np.arange(.40,.559, 0.01)
    p3 = np.arange(.56,.68, 0.02)
    p4 = np.arange(.68,.84, 0.04)
    Ps13 = np.concatenate((p0, p1, p2, p3, p4))

    Ps_dict["13"] = Ps13

    # p0 = np.arange(.0,.20, 0.04)
    # p1 = np.arange(.20,.32, 0.02)
    # p2 = np.arange(.32,.48, 0.01)
    # p3 = np.arange(.48,.6, 0.02)
    # p4 = np.arange(.6,.84, 0.04)
    # Ps17 = np.concatenate((p0, p1, p2, p3, p4))

    # Ps_dict["17"] = Ps17

    return Ps_dict



if __name__ == "__main__":
    # subprocess.run("rm -rf __pycache__", shell = 1)
    # np.random.seed(1)     # !Only use when debugging
    """
    Testing the disentangling nature of a single stabilizer.
    """
    Gs = np.array([[1, 1, 1, 1, 0, 0, 0, 0,],
                  [0, 1, 1, 0, 1, 1, 0, 0,],
                  [0, 0, 0, 0, 0, 1, 1, 0,],
                  [0, 1, 1, 0, 0, 0, 1, 1,]], dtype = np.int32)

    # print("\nSimulation using Full Cliff Set")
    # dd = LCFD(qdim, Nqudits, Ncirc, T, cliff_d_n2, p, debug = debug)

    cliff_dir       = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/cliff_Alg_Ali/"      # directory containing complete Cl(d,2) sets
    xzmap_dir       = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/XZ_maps/"            # directory containing Cl(d,2) maps
    # save_dir        = "/home/t30/all/ge85cip/Documents/CMT_Thesis/circuit/data/circuit/LCFD_data/data_dicts/"    # directory to save the dictionary to

    qdims = np.array([2])
    for q1 in range(1,2):   # apply qudit at unitary-1 of lattice (0, 1, 2, 3)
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
            comms12 = []
            comms13 = []
            comms23 = []

            count = 1
            # print(count_XZN1, count_XZN2)

            for nxzm in range(count_XZN2):                                   # iterate over XZ-N2 maps
            #     # XZ_N2 = np.fromiter(next(cliff2_iter), dtype = datatype).reshape(2,4)            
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

                    # Gs  = get_init_GS(datatype, qdim)
                    # validate_stabilizer(Gs, qdim)         # TODO : Add for debugging
                    j   = q1 
                    ind = [j, (j+1)%Nq]                    # x indices
                    ind += list(map(Nq .__add__, ind))     # (x,z) indices
                    # Gs[:, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                    Gs[:, ind] = np.einsum("cr, gc -> gr", V, Gs[:, ind])%qdim         # apply unitary: (U.T@S.T).T

                    entropies_nUnit = ''
                    entropies_nUnit+=str(int(entropy(Gs, int(qdim), 0, 0)))        # V_entropy_0 
                    entropies_nUnit+=str(int(entropy(Gs, int(qdim), 1, 1)))        # V_entropy_1 
                    entropies_nUnit+=str(int(entropy(Gs, int(qdim), 2, 2)))        # V_entropy_3 

                    # assert V_entropy == 0
                    # assert validate_unitary(V, qdim), "Invalid Unitary"   # TODO : Add for debugging
                    entropies.append(entropies_nUnit)

                
            elements, counts = np.unique(entropies, return_counts = True)
            print("\n\r", "-"*20, "\n")
            print(f"q-dim = {qdim}")
            print(f"\nInitial state : \n{get_init_GS(datatype, qdim)}\n")
            print(f"Unitary @ = qudit {q1}-{q1 + 1}")
            print(f"Entropies = {elements}")
            print(f"Counts    = {counts}")
            print(f"Fractions = {counts/counts.sum()}")
            print("\n\r", "-"*20, "\n")