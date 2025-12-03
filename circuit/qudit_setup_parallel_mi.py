import numpy as np
import os
import matplotlib.pyplot as plt
from multiprocessing import Pool
from functools import partial
from time import time

# Tasks
# Use Pool to create multiple ntasks
# Each task will be assigned one node
# Each task(node) will utilize x cores

class LCFD(object):
    """
    Li-Chen-Fischer circuits for d-dim single particle Hilbert space
    """

    def __init__(self, qdim:int, Nqudits:int, Ncirc:int, T:int, cliffs : np.ndarray, mmtprob:float):
        # init params.
        self.qdim = qdim                # 1p hilbert space dim
        self.Nq = Nqudits               # Nqubits
        self.Nc = Ncirc                 # ensemble size
        self.T = T                      # evolution depth
        
        # evolution params.
        self.Ucliff = cliffs            # clifford group unitaries
        self.p = mmtprob                # mmt. prob at each site
        self.Gs = np.zeros((self.Nc, self.Nq, self.Nq*2), dtype = np.int8)  # current stabilizer state
        self.stab_init()                # trivial state initialization
        
        # observables
        self.renyi = np.zeros((self.Nc, self.T+1), dtype = np.float64)
        self.renyi_A = np.zeros((self.Nc, self.T+1), dtype = np.float64)
        self.renyi_B = np.zeros((self.Nc, self.T+1), dtype = np.float64)
        self.renyi_AB = np.zeros((self.Nc, self.T+1), dtype = np.float64)

        # evolve
        self.evolve()

    def stab_init(self):
        # Unentangled {Z1, Z2 ...Zn} stabilized states
        self.Gs[:,:,self.Nq:] = np.identity(self.Nq)

        # # Unentangled {X1, X2 ...Xn} stabilized states
        # self.Gs[:,:,:self.Nq] = np.identity(self.Nq)

    def get_layers(self):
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

    def evolve(self):
        """
        Evolution under random Clifford unitaries
        """
        # Approach 1:
        # Extend the unitaries and combine them - apply one for each layer

        # Approach 2: Implemented
        # Extract state vector - apply unitary - replace back

        t_init_ev = time()

        # self.renyi[:, 0] = self.entropy(0, int(self.Nq/2)-1)      # initial obs.
        self.renyi_A[:, 0] = self.entropy(0, int(self.Nq/8)-1)    # initial obs.
        self.renyi_B[:, 0] = self.entropy(self.Nq//2, self.Nq//2 + int(self.Nq/8)-1)    # initial obs.
        self.renyi_AB[:, 0] = self.entropy_disjoint(0, int(self.Nq/8)-1, self.Nq//2, self.Nq//2 + int(self.Nq/8)-1)    # initial obs.

        for t in range(self.T):
            Ut = self.get_layers()                              # one pair of layers for each traj. 
            for k in [0,1]:                                     # even/odd layers
                for nj, j in enumerate(range(k, self.Nq, 2)):   # alternate qudits
                    ind = [j, (j+1)%self.Nq]                    # x indices
                    ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                    self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%self.qdim         # apply unitary: (U.T@S.T).T
                    # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%self.qdim       # alternative  : S@U
                self.measure()
                # self.validate_genset()
            # self.renyi[:, t+1] = self.entropy(0, int(self.Nq/2)-1)
            self.renyi_A[:, t+1] = self.entropy(0, int(self.Nq/8)-1)    # initial obs.
            self.renyi_B[:, t+1] = self.entropy(self.Nq//2, self.Nq//2 + int(self.Nq/8)-1)    # initial obs.
            self.renyi_AB[:, t+1] = self.entropy_disjoint(0, int(self.Nq/8)-1, self.Nq//2, self.Nq//2 + int(self.Nq/8)-1)    # initial obs.


        # self.renyi_avg = np.average(self.renyi, axis = 0)
        self.renyi_A_avg = np.average(self.renyi_A, axis = 0)
        self.renyi_B_avg = np.average(self.renyi_B, axis = 0)
        self.renyi_AB_avg = np.average(self.renyi_AB, axis = 0)
        t_fin_ev = time()
        print(f"Runtime = {t_fin_ev - t_init_ev:.6f}, p = {self.p}, qdim = {self.qdim}, Nq = {self.Nq}, Nc = {self.Nc}, T = {self.T}")

    def entropy_disjoint(self, a1i:int, a1f:int, a2i:int, a2f:int):
        """
        Return Renyi entropy for stabilizer bipartition
        http://arxiv.org/abs/quant-ph/0406168v1
        """

        absdiffa1 = np.abs(a1i-a1f)
        absdiffa2 = np.abs(a2i-a2f)

        assert absdiffa1 <= self.Nq - 1, "Incorrect partition specification"      # ensure the partition is within
        assert a1i-a1f != 0, "Incorrect partition specification"                  # the number of qubits

        assert absdiffa2 <= self.Nq - 1, "Incorrect partition specification"      # ensure the partition is within
        assert a2i-a2f != 0, "Incorrect partition specification"                  # the number of qubits
        
        # assert disjointedness 
        assert a2i not in range(a1i, a1i + absdiffa1 + 1), "Ensure disjointedness"
        assert a2f not in range(a1i, a1i + absdiffa1 + 1), "Ensure disjointedness"

        inds = list(range(2*self.Nq))
        signa = int(0.5*(1 - (a1f-a1i)/absdiffa1))                                      # test: a1f>a1i (0) or a1i>a1f (1)

        inds = list(range(2*self.Nq))
        signb = int(0.5*(1 - (a2f-a2i)/absdiffa2))                                      # test: a2f>a2i (0) or a2i>a2f (1)

        a_inds = inds[a1i:self.Nq*signa + a1f + 1]                                      # disjoint a1-x   
        a_inds += inds[a2i:self.Nq*signa + a2f + 1]                                     # disjoint a2-x
        a_inds += list(map(self.Nq .__add__, a_inds))                                   # disjoint a1-z 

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
                    
                    new_gen = np.zeros(self.Nq * 2, dtype = np.int8)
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

def comm_check(ps1, ps2, qdim = 2):
    """
    Symplectic product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"
    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]-ps1[:N]@ps2[N:2*N])%qdim

def run_parallel(seed:int, qdim:int, Nqudits:int, Ncirc:int, T:int, cliffs : np.ndarray, mmtprob:float):
    np.random.seed(100 - seed)
    cc = LCFD(int(qdim), Nqudits, Ncirc, T, cliffs, mmtprob)
    avg_mi = np.average(cc.renyi_A_avg[150:])  + np.average(cc.renyi_B_avg[150:])  - np.average(cc.renyi_AB_avg[150:])
    std_mi = np.std(cc.renyi_A_avg[150:])      + np.std(cc.renyi_B_avg[150:])      - np.std(cc.renyi_AB_avg[150:])
    return [avg_mi, std_mi]

if __name__ == "__main__":

    # random seed
    # np.random.seed(1)     # !Only use when debugging

    # clifford group elements
    cliffdir = "/home/t30/all/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/cliff_Alg_Ali/"
    cliff2 = np.load(cliffdir + "cliff_d2_n2_Alg_Ali.npy")
    # cliff3 = np.load(cliffdir + "cliff_d3_n2_Alg_Ali.npy")
    # cliff5 = np.load(cliffdir + "cliff_d5_n2_Alg_Ali.npy")
    cliff = cliff2
    
    # circuit params.
    Ls = np.array([32])
    qdims = np.array([2])
    Ncirc = 16
    T = 2000
    p0 = np.arange(.0,.1, 0.02)
    p1 = np.arange(.1,.2, 0.01)
    p2 = np.arange(.2,.36, 0.02)
    p3 = np.arange(.36,.8, 0.04)
    Ps = np.concatenate((p0, p1, p2, p3))
    # datafile = f"d{qdim}_avg_mi_Nc{Ncirc}_T{T}.npy"
    datafile = 0
    
    # Slurm parallelisation params. 
    SLURM_ntasks = 4
    assert Ncirc%SLURM_ntasks == 0, f"Ensemble size must be divisible by {SLURM_ntasks}"

    if not datafile in os.listdir(os.getcwd()+"/LCFD_data/Benchmarks/"):
        print("generating data")
        avg_mi = np.zeros((Ps.shape[0]), dtype = np.float64)      # thermal phases
        std_mi = np.zeros((Ps.shape[0]), dtype = np.float64)      # thermal phases
        
        for nqdim, qdim in enumerate(qdims):
            for nL, L in enumerate(Ls):
                for nprob, p in enumerate(Ps):
                    with Pool(SLURM_ntasks) as pool:
                        partial_init = partial(run_parallel, qdim = qdim, Nqudits = L, Ncirc = Ncirc//SLURM_ntasks, T = T, cliffs = cliff, mmtprob = p)
                        pool_result = np.array(pool.map(partial_init,range(SLURM_ntasks)))
                        avg_mi[nprob] = np.average(pool_result[:,0])
                        std_mi[nprob] = np.average(pool_result[:,1])

        np.save(os.getcwd()+"/LCFD_data/Benchmarks/" + f"d{qdim}_avg_mi_pool_Nc{Ncirc}_T{T}.npy", avg_mi)
        np.save(os.getcwd()+"/LCFD_data/Benchmarks/" + f"d{qdim}_std_mi_pool_Nc{Ncirc}_T{T}.npy", std_mi)

    # avg_mi = np.load(os.getcwd()+"/LCFD_data/Benchmarks/" + datafile)
    plt.plot(Ps, avg_mi)
    plt.scatter(Ps, avg_mi, marker=".")
    plt.savefig("pool_mi.png")
    plt.show()