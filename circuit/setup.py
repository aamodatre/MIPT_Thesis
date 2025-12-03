import numpy as np
import matplotlib.pyplot as plt
from time import time

class LCF(object):
    """
    Li-Chen-Fischer circuits
    """

    def __init__(self, Nqubits:int, Ncirc:int, T:int, cliffs : np.ndarray, mmtprob:float):
        # init params.
        self.Nq = Nqubits               # Nqubits
        self.Nc = Ncirc                 # ensemble size
        self.T = T
        
        # evolution params.
        self.Ucliff = cliffs            # clifford group unitaries
        self.p = mmtprob                   # mmt. prob at each site
        self.Gs = np.zeros((self.Nc, self.Nq, self.Nq*2), dtype = np.int8)  # current stabilizer state
        self.stab_init()                # trivial state initialization
        
        # observables
        self.renyi = np.zeros((self.Nc, self.T+1), dtype = np.float64)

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
        Unitary evolution at the moment
        """
        # Approach 1:
        # Extend the unitaries and combine them - apply one for each layer

        # Approach 2: Implemented
        # Extract state vector - apply unitary - replace back

        t_init_ev = time()
    
        self.renyi[:, 0] = self.entropy(0, int(self.Nq/2)-1)    # initial obs.
        for t in range(self.T):
            Ut = self.get_layers()                              # one pair of layers for each traj.
            for k in [0,1]:
                for nj, j in enumerate(range(k, self.Nq, 2)):
                    ind = [j, (j+1)%self.Nq]                    # x indices
                    ind += list(map(self.Nq .__add__, ind))     # (x,z) indices
                    self.Gs[:, :, ind] = np.einsum("ecr, egc -> egr", Ut[k,:,nj], self.Gs[:, :, ind])%2         # apply unitary: (U.T@S.T).T
                    # self.Gs[:, :, ind] = np.einsum("egr, erc -> egc", self.Gs[:, :, ind], Ut[k,:,nj])%2       # alternative  : S@U
                self.measure()
            self.renyi[:, t+1] = self.entropy(0, int(self.Nq/2)-1)

        self.renyi_avg = np.average(self.renyi, axis = 0)
        t_fin_ev = time()
        print(f"Runtime = {t_fin_ev - t_init_ev:.6f}, p = {self.p}, Nq = {self.Nq}, Nc = {self.Nc}, T = {self.T}")

    def entropy(self, ai:int, af:int):
        """
        Return Renyi entropy for stabilizer bipartition
        http://arxiv.org/abs/quant-ph/0406168v1
        """

        absdiff = np.abs(ai-af)
        assert absdiff <= self.Nq - 1, "Incorrect partition specification"
        assert ai-af != 0, "Incorrect partition specification"
        
        inds = list(range(2*self.Nq))                   
        sign = int(0.5*(1 - (af-ai)/absdiff))           # check which index is greater
        a_inds = inds[ai:self.Nq*sign + af + 1]
        a_inds += list(map(self.Nq .__add__, a_inds))                                   # get indices in a-part. - excluding modulo
        b_inds = np.setdiff1d(np.arange(2*self.Nq), np.array(a_inds)%(2*self.Nq))       # b-part. x and z indices to iterate

        gen_copy = self.Gs.copy() 
        indep_gens = np.zeros((self.Nc), dtype=np.float32)
        
        for circ in range(self.Nc):
            for b_ind in b_inds:
                b_ind1 = np.where(gen_copy[circ,:,b_ind])[0]                # identify 1s
                if b_ind1.shape[0]:
                    old_gen = gen_copy[circ, b_ind1[0]]                     # first b-dependent gen.
                    gen_copy[circ, b_ind1] += old_gen                       # rowsum with all b-dep-gens
                    gen_copy[circ, b_ind1] %= 2                             # mod2

            indep_gens[circ] = np.count_nonzero(gen_copy[circ].sum(axis = 1))
        return len(a_inds)*0.5 - indep_gens

    def measure(self):
        mset = 1*(np.random.rand(self.Nc, self.Nq) < self.p).reshape(self.Nc, -1)      # select qubits independently

        for circ in range(mset.shape[0]):                               # for each traj.
            for mes in range(mset.shape[1]):                            # for each mmt.
                inds1 = np.where(self.Gs[circ,:,mes])[0]                # identify anti-gens
                if mset[circ,mes] and inds1.shape[0]:                   # IF mmt AND IF antigen
                    old_gen = self.Gs[circ, inds1[0]]                   # first anti-gen
                    self.Gs[circ, inds1] += old_gen                     # rowsum with all anti-gens
                    self.Gs[circ, inds1] %= 2                           # mod2
                    new_gen = np.zeros(self.Nq * 2, dtype = np.int8)    
                    new_gen[self.Nq + mes] = 1                          # new gen
                    self.Gs[circ, inds1[0]] = new_gen

    def validate_genset(self):
        """
        Function to verify that the generating set is a set
        of commuting Pauli strings through the evolution
        """
        for circ in range(self.Nc):
            circsum = 0
            for i in range(self.Gs.shape[1]):
                for j in range(i+1, self.Gs.shape[1]):
                    circsum += comm_check(self.Gs[circ, i], self.Gs[circ, j])
                    if circsum:
                        assert 0, f"Generating set not a stabilizer, error at {circ, i, j}"

def comm_check(ps1, ps2):
    """
    Symplectic inner product to test whether
    two pauli string operators (anti-)commute    
    """

    assert ps1.shape == ps2.shape, "Pauli string sizes don't match"

    N = ps1.shape[0]//2
    return (ps1[N:2*N]@ ps2[:N]+ps1[:N]@ps2[N:2*N])%2

if __name__ == "__main__":

    np.random.seed(15)     # !Only use when debugging
    
    cliff2 = np.load("../scratch/cliff2.npy")
    Ncirc = 20     # ensemble size
    Nqubits = 4
    T = 50
    p = 0.2
    
    assert Nqubits%2 == 0
    cc = LCF(Nqubits, Ncirc, T, cliff2, p)
    
    # plotting specifications
    fig, ax = plt.subplots(1,1, tight_layout = True, figsize = (12,8))
    headsize = 16
    fontsize = 14

    ax.plot(range(cc.T+1), cc.renyi_avg, label = f"p = {p}")
    
    ax.legend(fontsize = fontsize)
    ax.set_xlabel("t", fontsize = headsize)
    ax.set_ylabel("$S_A\;(p; |A| = L/2)$", fontsize = headsize)
    ax.set_title(f"L = {Nqubits}, T = {T}, # = {Ncirc}", fontsize = headsize)
    ax.tick_params(axis='x', labelsize=headsize)
    ax.tick_params(axis='y', labelsize=headsize)
    # plt.savefig(f"cliff2_p_{p}_{Nqubits}_{Ncirc}_{T}.png")
    plt.show()

    # setup time averaging scheme to observe the phase transition