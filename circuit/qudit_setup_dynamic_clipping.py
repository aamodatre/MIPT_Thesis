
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
        self.T  = T if not debug else 5             # evolution time/depth
        self.T_therm = 200 if not debug else 2      # Thermalization time of qdim = 2
        assert self.T > self.T_therm                
        self.T_steady = self.T - self.T_therm       

        # evolution params.
        self.Ucliff = cliffs            # complete clifford set Cl(qdim, n = 1 or 2) 
        self.xzmaps = xzmaps            # pauli maps for Cl(qdim, n = 2)
        self.p = mmtprob                # mmt. prob at each site
        self.Gs = np.zeros((self.Nc, self.Nq, self.Nq*2), dtype = self.datatype)  # current stabilizer state
        self.stab_init()                # trivial state initialization

        # observables
        self.renyi      = np.zeros((self.Nc, self.T+1), dtype = np.float64)         # thermal + steady observable
        self.renyi_sq   = np.zeros((self.Nc, self.T+1), dtype = np.float64)         # thermal + steady observable
        # self.mutual_inf = np.zeros((self.Nc), dtype = np.float64)                   # steady obs = disjoint entropy
        # self.mutual_inf_sq = np.zeros((self.Nc), dtype = np.float64)                # steady obs = fluctuations
        self.stab_len_dist = np.zeros(self.Nq+1, dtype = np.float64)         # stabilizer length distribution

        # evolve
        if type(xzmaps) != None and self.Ucliff.shape[-1] == 2:                     
            self.evolution_type = "dynamic"
            # dynamic clifford sampling
            # check: Cl(qdim, 2) maps are provided AND Ucliff are Cl(qdim, 1)
            self.Cl_n2_dim  = self.xzmaps.shape[0]       # number of unique XZ maps in Cl(d,n=2)
            self.cliff_dim  = self.xzmaps.shape[-1]      # unitary matrix dimension, e.g. Cl(d,n=2) => Matrix is 4x4
            self.evolve_dynamic_cliffords()

        else:
            # static clifford sampling
            self.evolution_type = "static"
            self.evolve_static_cliffords()
        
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
                self.measure()
                # self.validate_genset()
                self.renyi[:, t+1] += self.entropy(0, int(self.Nq/2)-1)/2
            # self.renyi[:, t+1] = self.entropy(0, int(self.Nq/2)-1)

        for t in range(self.T_steady):                          # Steady state evolution
            # if t%100==0:
            print(f"{t + self.T_therm = }")
            Ut = self.get_layers_dynamic()                      # one pair of layers for each traj. 
            for k in [0,1]:                                     # even/odd layers
                for nj, j in enumerate(range(k, self.Nq, 2)):   # alternate qudits
                    ind = [j, (j+1)%self.Nq]                    # x indices
                    ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                    self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                    # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%self.qdim       # alternative  : S@U
                self.measure()
                # self.validate_genset()
                self.renyi[:, self.T_therm + t + 1] += self.entropy(0, int(self.Nq/2)-1)/2
                self.stab_len_dist[:] += self.compute_SLD()/2

                # if self.Nq >= 32:
                    # mi_t = (self.entropy(0, int(self.Nq/8)-1) + 
                            # self.entropy(self.Nq//2, self.Nq//2 + int(self.Nq/8)-1) - 
                            # self.entropy_general([0, self.Nq//2], [int(self.Nq/8)-1, self.Nq//2 + int(self.Nq/8)-1]))
                    # self.mutual_inf[:] += (mi_t/2)
                    # self.mutual_inf_sq[:] += (mi_t/2) ** 2 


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
        self.stab_len_dist_avg = self.stab_len_dist/self.T_steady/self.Nq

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

    def compute_SLD(self):

        Gs_copy = self.Gs.copy()
        # clipped_Gs = np.array([clipping(i, self.Nq, qdim = self.qdim) for i in Gs_copy])
        clipped_Gs = np.array([qudit_clipping(i, self.Nq, qdim = self.qdim) for i in Gs_copy])
        # print(clipped_Gs[0])
        # print(clipped_Gs[0, :, :self.Nq] + clipped_Gs[0, :, self.Nq:])

        for ntraj in range(clipped_Gs.shape[0]):
            while not isclipped(clipped_Gs[ntraj]):
                # print(isclipped(clipped_Gs[ntraj]))
                clipped_Gs[ntraj] = qudit_clipping(clipped_Gs[ntraj], self.Nq, qdim = self.qdim)
                # print(isclipped(clipped_Gs[ntraj]))
        assert np.all([isclipped(i) for i in clipped_Gs])

        first_non_zero_indices = np.argmax(clipped_Gs != 0, axis=2)

        # Reverse the array along axis 2 (columns) to find the last non-zero element
        last_non_zero_indices = np.argmax(np.flip(clipped_Gs != 0, axis=2), axis=2)

        # Revert the last non-zero indices back to the original order
        last_non_zero_indices = self.Nq - 1 - last_non_zero_indices

        # Handle the case where a row is completely zero
        # If no non-zero element is found, set the difference to 0
        # first_non_zero_indices[clipped_Gs.sum(axis=2) == 0] = 0
        # last_non_zero_indices[clipped_Gs.sum(axis=2) == 0] = 0

        # Compute the difference between the first and last non-zero element indices along axis 2
        clipped_Gs_lengths = last_non_zero_indices - first_non_zero_indices + 1
        clipped_Gs_lengths[clipped_Gs.sum(axis=2) == 0] = 0
        vals, counts = np.unique(clipped_Gs_lengths, return_counts = True)         # distribution sum for self.Nc ensembles

        SLD_Nc = np.zeros(self.Nq+1, dtype = np.float64)
        SLD_Nc[vals] += counts
        SLD_Nc[vals] /= self.Nc

        # find the lengths
        # arrange them in a 1 to L-1 array
        # print(SLD_Nc)
        return SLD_Nc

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
                        # print(f"Left doesn't anti-commute {i,j}")
                        return False
                    else:
                        left[j][0] += 1
                        break                    
                else:
                    # print(f"Too many Lefts {i,j}")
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
                        # print(f"Right doesn't anti-commute {i,j}")
                        return False
                    else:
                        right[N-j-1][0] += 1
                        break
                else:
                    # print(f"Too many rights {i,j}")
                    return False
                break
               
    for i in range(N):
        if left[i][0] + right[i][0] != 2:
            return False
   
    return True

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

def debug_comm(qdim = 2):
    qudits = np.array([[i,j] for i in range(qdim) for j in range(qdim)])

    N = qudits[0].shape[0]//2
    comm_list = np.array([i[N:]*j[:N] - i[:N]*j[N:] for i in qudits for j in qudits]).reshape(qudits.shape[0], qudits.shape[0])
    comm_nums = 0
    for i in range(-(qdim - 1) ** 2, (qdim - 1) ** 2 + 1):
        print(i, i % qdim, i in comm_list)
        if i % qdim == 0:
            comm_nums += 1
    
    print(f"{comm_nums = }")
    return qudits, comm_list

def clipping(ps1:np.ndarray, qdim):
    """
    converts a stabilizer generating set into the Clipped Gauge.
    """
    # convert the stabilizer into clipped gauge

    N = ps1.shape[0]//2                 # num qudits

    ps1_copy = ps1.copy()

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

def qudit_clipping(gentable, N, qdim):
    '''
    Transforms a given matrix of stabilizers describing a state to the clipped gauge.
   
    Parameters:
    ----------
    gentable: array_like
        Numpy matrix of the table of generators containing the stabilizers (N rows).
    N: int
        Number of qubits in the system.
    qdim : int
        Local Hilbert space dimension
   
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

        # all possible values in the cycle of value[0]
        elim_dict_1 = {tuple((q_fac * np.array(values[0])) % qdim): qdim - q_fac for q_fac in range(1, qdim)}      # stabilizer 2 cycle

        # check if there is another stabilizer with nontrivial and different content in i (different wrt the previously chosen)
        for k in range(len(values)-1):
            if tuple(values[k+1]) not in elim_dict_1.keys():
            # if values[0] != values[k+1]:
                leftendpoint[len(clippedmatrix)] = i + 1
                clippedmatrix = np.vstack((clippedmatrix, auxiliarmatrix[k+1]))
                counter[i] += 1
                index = k+1
                
                # all possible values in the cycle of value[k+1]
                elim_dict_2 = {tuple((q_fac * np.array(values[k+1])) % qdim): qdim - q_fac for q_fac in range(1, qdim)}      # stabilizer 2 cycle

                # all possible values
                prep_dict_12   = {tuple(((np.array(values[0])*p + np.array(values[k+1])*r)%qdim)): [p, r] for p in range(qdim) for r in range(qdim)}
                complements_12 = {tuple(((np.array(values[0])*p + np.array(values[k+1])*r)%qdim)): tuple(np.array([qdim, qdim] - (np.array(values[0])*p + np.array(values[k+1])*r)%qdim)%qdim) for p in range(qdim) for r in range(qdim)}
                break
        if counter[i] == 2:
            for k in range(1, len(values)):
                if k == index:
                    continue

                else:
                    factor_1, factor_2 = prep_dict_12[complements_12[tuple(values[k])]]
                    gentable = np.vstack((gentable, (auxiliarmatrix[k] + factor_1 * np.array(auxiliarmatrix[0]) + factor_2 * np.array(auxiliarmatrix[index]))%qdim))

                # elif values[k] == values[0]:
                #     gentable = np.vstack((gentable, (auxiliarmatrix[0]+ auxiliarmatrix[k])%2))
                # elif values[k] == values[index]:
                #     gentable = np.vstack((gentable, (auxiliarmatrix[index] + auxiliarmatrix[k])%2))
                # else:
                #     gentable = np.vstack((gentable, (auxiliarmatrix[0]+ auxiliarmatrix[k] + auxiliarmatrix[index])%2))
        else:
            for k in range(1,len(values)):
                factor_1 = elim_dict_1[tuple(values[k])]
                gentable = np.vstack((gentable, (auxiliarmatrix[k] + factor_1 * np.array(auxiliarmatrix[0]))%qdim))
                # gentable = np.vstack((gentable, (auxiliarmatrix[0] + auxiliarmatrix[k])%2))

    # second, go in the reversed order, from right to left, eliminating right endpoints
    # always eliminate long stabilizer by a shorter one

    done = [] # stabilizers that are already in final form    

    for i in reversed(range(N)):
        # print(f"\n{i = }")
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

        # quditloc1 = [] # corresponding column to index
        # quditloc2 = [] # corresponding column to index
        # quditloc3 = [] # corresponding column to index
       
        
        for j in range(N): # loop over rows
            if j in done:
                # asserting endpoint
                continue
               
            value = [clippedmatrix[j][i], clippedmatrix[j][i+N]]

            if value[0] + value[1] != 0:
                a = 0
                while clippedmatrix[j][a] + clippedmatrix[j][a+N] == 0:
                    a += 1
                length = i - a

                if valueshortest1 == [0,0] or tuple(value) in valueshortest_elim_dict_1.keys():
                # if valueshortest1 == [0,0] or value == valueshortest1:
                    if length < lengthshortest1:
                        lengthshortest1 = length
                        valueshortest1 = value
                        if indexshortest1 == -1:
                            indexshortest1 = j
                            valueshortest_elim_dict_1 = {tuple((q_fac * np.array(valueshortest1)) % qdim): qdim - q_fac for q_fac in range(1, qdim)}

                        else:
                            indices1.append(indexshortest1)
                            indexshortest1 = j

                    else:
                        indices1.append(j)
                    # print(1, indices1)
               
                elif valueshortest2 == [0,0] or tuple(value) in valueshortest_elim_dict_2.keys():
                # elif valueshortest2 == [0,0] or value == valueshortest2:
                    if length < lengthshortest2:
                        lengthshortest2 = length
                        valueshortest2 = value
                        if indexshortest2 == -1:
                            indexshortest2 = j
                            valueshortest_elim_dict_2 = {tuple((q_fac * np.array(valueshortest2)) % qdim): qdim - q_fac for q_fac in range(1, qdim)}

                        else:
                            indices2.append(indexshortest2)
                            indexshortest2 = j

                    else:
                        indices2.append(j)
                    # print(2, indices2)
                else:
                    if length < lengthshortest3:
                        lengthshortest3 = length
                        valueshortest3 = value
                        # valueshortest_elim_dict_3 = {tuple((q_fac * np.array(valueshortest3)) % qdim): qdim - q_fac for q_fac in range(1, qdim)}
                        if indexshortest3 == -1:
                            indexshortest3 = j
                        else:
                            indices3.append(indexshortest3)
                            indexshortest3 = j
                    else:
                        indices3.append(j)
                    # print(3, indices3)

        if indexshortest3 != -1:
            if lengthshortest3 >= lengthshortest2 and lengthshortest3 >= lengthshortest1:
                indices3.append(indexshortest3)
            
            elif lengthshortest2 >= lengthshortest1 and lengthshortest2 >= lengthshortest3:
                indices2.append(indexshortest2)
                
                indices2, indices3 = indices3, indices2
                indexshortest2, indexshortest3 = indexshortest3, indexshortest2
                valueshortest2, valueshortest3 = valueshortest3, valueshortest2
            
            elif lengthshortest1 >= lengthshortest2 and lengthshortest1 >= lengthshortest3:
                indices1.append(indexshortest1)
            
                indices1, indices3 = indices3, indices1
                indexshortest1, indexshortest3 = indexshortest3, indexshortest1
                valueshortest1, valueshortest3 = valueshortest3, valueshortest1
       
        if indexshortest1 != -1:
            done.append(indexshortest1)
        if indexshortest2 != -1:
            done.append(indexshortest2)
       
        # create the same two tables as before
        prep_dict_12_r   = {tuple(((np.array(valueshortest1)*p + np.array(valueshortest2)*r)%qdim)): [p, r] for p in range(qdim) for r in range(qdim)}
        complements_12_r   = {tuple(((np.array(valueshortest1)*p + np.array(valueshortest2)*r)%qdim)): tuple(np.array([qdim, qdim] - (np.array(valueshortest1)*p + np.array(valueshortest2)*r)%qdim)%qdim) for p in range(qdim) for r in range(qdim)}
        # print(indices1, indices2, indices3)
        for k in indices1:
            # print(f"{k = }")
            # print(clippedmatrix[:, [i, i+N]])    
            factor_1_r, factor_2_r = prep_dict_12_r[complements_12_r[tuple((clippedmatrix[k][i], clippedmatrix[k][i + N]))]]
            clippedmatrix[k] += factor_1_r * clippedmatrix[indexshortest1] + factor_2_r * clippedmatrix[indexshortest2]
            clippedmatrix[k] %= qdim
            # assert commutation rules here

        for k in indices2:
            # print(f"{k = }")
            # print(clippedmatrix[:, [i, i+N]]) 
            factor_1_r, factor_2_r = prep_dict_12_r[complements_12_r[tuple((clippedmatrix[k][i], clippedmatrix[k][i + N]))]]
            clippedmatrix[k] += factor_1_r * clippedmatrix[indexshortest1] + factor_2_r * clippedmatrix[indexshortest2]
            clippedmatrix[k] %= qdim

        for k in indices3:
            # print(f"{k = }")
            # print(clippedmatrix[:, [i, i+N]]) 
            factor_1_r, factor_2_r = prep_dict_12_r[complements_12_r[tuple((clippedmatrix[k][i], clippedmatrix[k][i + N]))]]
            clippedmatrix[k] += factor_1_r * clippedmatrix[indexshortest1] + factor_2_r * clippedmatrix[indexshortest2]
            clippedmatrix[k] %= qdim
        # print(clippedmatrix[:, [i, i+N]]) 
    return(clippedmatrix)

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
    
def clipping(gentable, N, qdim = 2):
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

if __name__ == "__main__":
    # subprocess.run("rm -rf __pycache__", shell = 1)
    # np.random.seed(1)     # !Only use when debugging
    
    for qdim in [3]:
        # qdim = 2   # do not proceed beyond 10 on local machine
        cliff_dir       = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/cliff_Alg_Ali/"      # directory containing complete Cl(d,2) sets
        xzmap_dir       = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/XZ_maps/"            # directory containing Cl(d,2) maps
        cliff1_filename  = f"cliff_d{qdim}_n1_Alg_Ali.xz"   
        # cliff2_filename  = f"cliff_d{qdim}_n2_Alg_Ali.xz"   
        xzmap_filename  = f"xzmaps_d{qdim}_n2.xz"   

        with lzma.open(cliff_dir + cliff1_filename, "rb") as cliff_file:
            cliff_d_n1 = pickle.load(cliff_file)

        with lzma.open(xzmap_dir + xzmap_filename, "rb") as xzmap_file:
            xzmap_d_n2 = pickle.load(xzmap_file)

        
        # with lzma.open(cliff_dir + cliff2_filename, "rb") as cliff_file:
        #     cliff_d_n2 = pickle.load(cliff_file)
        
        # cliff_d2_n1 = np.load(cliffdir + "cliff_d2_n1_Alg_Ali.npy")
        # cliff_d3_n1 = np.load(cliffdir + "cliff_d3_n1_Alg_Ali.npy")
        # cliff_d5_n1 = np.load(cliffdir + "cliff_d5_n1_Alg_Ali.npy")

        Ncirc = 1     # ensemble size
        Nqudits = 4
        T = 300
        p = 0
        debug = 0
        print(f"{debug = }")

        assert Nqudits%2 == 0

        print("\nSimulation using dynamically generated Cliffords")
        cc = LCFD(qdim, Nqudits, Ncirc, T, cliff_d_n1, p, xzmap_d_n2, debug = debug)

        print(f"{cc.stab_len_dist_avg.sum()= }")
        x = cc.stab_len_dist_avg.shape[0]
        plt.plot(range(x), cc.stab_len_dist_avg, label = qdim)
    plt.legend()
    plt.show()

    ##################### some random debugging ############################
    # qudits = np.array([[i,j] for i in range(qdim) for j in range(qdim)])
    # qcomms = debug_comm(qdim)

    # a = np.arange(-(qdim - 1) ** 2, (qdim -1)**2 + 1)
    # for i in a:
    #     f = a[(a+i)%qdim == qdim - 1]
    #     fp = f % qdim
    #     print(i, f, f.shape[0], fp)
    ##################### some random debugging ############################

    # print("\nSimulation using Full Cliff Set")
    # dd = LCFD(qdim, Nqudits, Ncirc, T, cliff_d_n2, p, debug = debug)

    # cliff_dir       = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/cliff_Alg_Ali/"      # directory containing complete Cl(d,2) sets
    # xzmap_dir       = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/XZ_maps/"            # directory containing Cl(d,2) maps
    # save_dir        = "/home/t30/all/ge85cip/Documents/CMT_Thesis/circuit/data/circuit/LCFD_data/data_dicts/"    # directory to save the dictionary to

    # Ls = np.array([32, 40])
    # qdims = np.array([2])
    # Ncirc = 4
    # T = 300
    # debug = 0
    # print(f"{debug = }")
    # # parallisation and datastorage
    # SLURM_cores = 4
    # assert Ncirc%SLURM_cores == 0, f"Ensemble size must be divisible by {SLURM_cores}"

    # # p0 = np.arange(.0,.1, 0.02)
    # # p1 = np.arange(.1,.2, 0.01)
    # # p2 = np.arange(.2,.36, 0.02)
    # # p3 = np.arange(.36,.8, 0.04)
    # # Ps = np.hstack((p0, p1))
    # # Ps = np.hstack((Ps, p2))
    # # Ps = np.hstack((Ps, p3))
    
    # for nqdim, qdim in enumerate(qdims):
    #     qdim = int(qdim)
    #     # import cliffords for each qdim
    #     cliff1_filename  = f"cliff_d{qdim}_n1_Alg_Ali.xz"
    #     cliff2_filename  = f"cliff_d{qdim}_n2_Alg_Ali.xz"
    #     xzmap_filename  = f"xzmaps_d{qdim}_n2.xz"

    #     with lzma.open(cliff_dir + cliff1_filename, "rb") as cliff_file:
    #         cliff_d_n1 = pickle.load(cliff_file)

    #     with lzma.open(xzmap_dir + xzmap_filename, "rb") as xzmap_file:
    #         xzmap_d_n2 = pickle.load(xzmap_file)

    #     # define datafile name
    #     datafile = f"cliff_dyn_d{qdim}_test.pbz2"
    #     # datafile = 0
        
    #     # Ps = np.array([0.14, 0.16, 0.18])
    #     Ps = list_Ps()[f'{qdim}']

    #     # define observables
    #     renyi      = np.zeros((Ls.shape[0], Ps.shape[0], T+1), dtype = np.float64)         # thermal + steady observable
    #     renyi_sq   = np.zeros((Ls.shape[0], Ps.shape[0], T+1), dtype = np.float64)         # thermal + steady observable
    #     # renyi_prof = np.zeros((Ls.shape[0], Ps.shape[0], Nqudits - 1), dtype = np.float64)      # steady-obs = Paige-like curve
    #     renyi_prof = []                                                                         # steady-obs = Paige-like curve
    #     mutual_inf = np.zeros((Ls.shape[0], Ps.shape[0]), dtype = np.float64)                   # steady obs = disjoint entropy
    #     mutual_inf_sq = np.zeros((Ls.shape[0], Ps.shape[0]), dtype = np.float64)                # steady obs = fluctuations

    #     if not datafile in os.listdir(save_dir):
    #         print("generating data")

    #         for nL, L in enumerate(Ls):
    #             renyi_prof_L = np.zeros((Ps.shape[0], L - 1), dtype = np.float64)      # steady-obs = Paige-like curve
    #             for nprob, p in enumerate(Ps):
    #                 print(f"\nRunning {qdim = }, {L = }, {p = }")
    #                 with Pool(SLURM_cores) as pool:
    #                     # partial_init = partial(run_parallel, qdim = qdim, Nqudits = L, Ncirc = Ncirc//SLURM_cores, T = T, cliffs = cliff, mmtprob = p)
    #                     partial_init = partial(run_parallel, qdim = qdim, Nqudits = L, Ncirc = Ncirc//SLURM_cores, T = T, cliffs = cliff_d_n1, mmtprob = p, xzmaps = xzmap_d_n2, debug = 0)
    #                     pool_result = np.array(pool.map(partial_init,range(SLURM_cores)), dtype = object)
                        
    #                     renyi[nL, nprob] = np.average(pool_result[:,0], axis = 0)
    #                     renyi_sq[nL, nprob] = np.average(pool_result[:, 1], axis = 0)
    #                     renyi_prof_L[nprob] = np.average(pool_result[:, 2], axis = 0)
    #                     mutual_inf[nL, nprob] = np.average(pool_result[:, 3], axis = 0)
    #                     mutual_inf_sq[nL, nprob] = np.average(pool_result[:, 4], axis = 0)
    #             renyi_prof.append(renyi_prof_L)

    #         # save to dictionary for each qdim
    #         T_therm = 200
    #         run_data = {}

    #         # params
    #         run_data["qdim"] = qdim
    #         run_data["datatype"] = np.int8 if qdim <= 11 else np.int16
    #         run_data["Ls"] = Ls
    #         run_data["Ps"] = Ps
    #         run_data["Nc"] = Ncirc
    #         run_data["T"] = T + 1
    #         run_data["T_therm"] = T_therm
    #         run_data["T_steady"] = T - T_therm,

    #         # observables
    #         run_data["renyi"] = renyi
    #         run_data["renyi_sq"] = renyi_sq
    #         run_data["renyi_prof"] = renyi_prof
    #         run_data["mutual_inf"] = mutual_inf
    #         run_data["mutual_inf_sq"] = mutual_inf_sq
    #         print(f"Saving: {datafile}")

    #         with bz2.BZ2File(save_dir + datafile, 'wb') as f:
    #             pickle.dump(run_data, f)

# END

#     # Plotting Data
#     f2 = "cliff_dyn_d2_avg.pbz2"
#     f3 = "cliff_dyn_d3_avg.pbz2"
#     with bz2.BZ2File(f2, 'rb') as f:
#         data2 = pickle.load(f)

#     with bz2.BZ2File(f3, 'rb') as f:
#         data3 = pickle.load(f)

#     fig, ax = plt.subplots(2, 2, figsize = (22, 10))
#     ax[0,0].plot(range(31), data2["renyi_prof"][0][0], label = "d2, L32, p0")
#     ax[0,0].plot(range(31), data2["renyi_prof"][0][1], label = "d2, L32, p1")
#     ax[0,0].plot(range(31), data2["renyi_prof"][0][2], label = "d2, L32, p2")
#     ax[1,0].plot(range(63), data2["renyi_prof"][1][0], label = "d2, L64, p0")
#     ax[1,0].plot(range(63), data2["renyi_prof"][1][1], label = "d2, L64, p1")
#     ax[1,0].plot(range(63), data2["renyi_prof"][1][2], label = "d2, L64, p2")

#     ax[0,1].plot(range(31), data3["renyi_prof"][0][0], label = "d3, L32, p0")
#     ax[0,1].plot(range(31), data3["renyi_prof"][0][1], label = "d3, L32, p1")
#     ax[0,1].plot(range(31), data3["renyi_prof"][0][2], label = "d3, L32, p2")
#     ax[1,1].plot(range(63), data3["renyi_prof"][1][0], label = "d3, L64, p0")
#     ax[1,1].plot(range(63), data3["renyi_prof"][1][1], label = "d3, L64, p1")
#     ax[1,1].plot(range(63), data3["renyi_prof"][1][2], label = "d3, L64, p2")
#     ax[0,0].legend()
#     ax[0,1].legend()
#     ax[1,0].legend()
#     ax[1,1].legend()
#     plt.savefig("test_avg.png")
#     plt.close()