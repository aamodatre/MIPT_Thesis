""" python library imports """
import os, subprocess, sys      
import lzma, pickle, bz2
from functools import partial
from time import time
import numpy as np
from multiprocessing import Pool

""" local imports """
from qinf_setup import *


class clipped_circuit():

    def __init__(self, L, T, p, measure_AM):
        self.L = L
        self.T = T
        self.p = p
        self.measure = measure_AM

        # initialize graph 
        self.init_stabilizer()

        # periodic unitaries
        self.even_unitaries = np.arange(0, self.L, 2)
        self.odd_unitaries = np.arange(1, self.L, 2)

        # observables 
        self.renyi = np.zeros(self.T + 1, dtype = np.float64)
        
        # dynamics
        self.evolve()

        self.renyi_sq = self.renyi ** 2
        self.stab_len_dist = stab_len_dist(self.AM)

    def init_stabilizer(self):
        self.AM = 2 * np.identity(self.L, dtype = np.int8)

    def entropy(self, ai, af):

        assert af >= ai, "Incorrect Indexing"

        if ai == af:
            entropy = (self.AM[ai, :ai].sum() + self.AM[ai,ai+1:].sum())/2
        
        elif af >= self.L:
            x = np.roll(self.AM,(self.L-1) - af, axis = (0, 1))
            entropy = x[ai+(self.L-1-af):,: ai + (self.L-1-af)].sum()/2

        else:
            entropy = (self.AM[ai:af+1, :ai].sum() + self.AM[ai:af+1, af+1:].sum())/2
        
        assert entropy == int(entropy), "Erroneous Entropy"
        return int(entropy)

    def evolve(self):

        t_init_ev = time()

        self.renyi[0] += 0.5 * self.entropy(0, self.L//2 -1)

        for t in range(self.T):
            
            # apply even layer of unitaries
            for n_unit in self.even_unitaries:
                (_,_,_), self.AM = unitary(self.AM, n_unit)
            
            # perform measurement
            mmt_locs = np.where(np.random.choice([0,1], size = self.L, p = [1-self.p, self.p]))[0]
            for mmt_loc in mmt_locs:
                self.AM = self.measure(self.AM, mmt_loc)

            # measure entropy - store in an array
            self.renyi[t+1] += 0.5 * self.entropy(0, self.L//2 -1)

            # apply odd layer of unitaries
            for n_unit in self.odd_unitaries:
                (_,_,_), self.AM = unitary(self.AM, n_unit)

            # perform measurement
            mmt_locs = np.where(np.random.choice([0,1], size = self.L, p = [1-self.p, self.p]))[0]
            for mmt_loc in mmt_locs:
                self.AM = self.measure(self.AM, mmt_loc)
            # measure entropy
            self.renyi[t+1] += 0.5 * self.entropy(0, self.L//2 -1)

        validate_AM(self.AM)
        t_fin_ev = time()
        print(f"Runtime = {t_fin_ev - t_init_ev:.6f}, p = {self.p}, Nq = {self.L}, T = {self.T}")


def run_parallel(seed:int, Nqudits:int, T:int, mmtprob:float):
    # np.random.seed(100 - seed)
    np.random.seed(int(time()) + seed)
    # cc = LCFD(qdim, Nqudits, Ncirc, T, cliffs, mmtprob, xzmaps, debug = debug)
    cc = clipped_circuit(Nqudits, T, mmtprob, measure)
    # print(cc.L, cc.renyi)
    # print(cc.L, cc.stab_len_dist)
    return [cc.renyi,
            cc.renyi_sq,
            cc.stab_len_dist]



if __name__ == "__main__":

    if len(sys.argv) > 1:
        SLURM_ARRAY_TASK_ID = int(sys.argv[1])
        MAX_JOBS = 100
    else:
        SLURM_ARRAY_TASK_ID = 0
        MAX_JOBS = 0
    OFFSET = MAX_JOBS * SLURM_ARRAY_TASK_ID

    # TODO;
    # 1. Test unitary-only evolution with various system sizes - DONE
    # 2. Implement observable 1 - bipartite entropy - DONE
    # 3. Implement observable 2 - stabilizer distribution - TODO
    # 4. Implement a parallelization with Pool to run trajectories - DONE

    # circuit parameters
    Ls = np.array([32])# 32, 64, 128, 256, 512, 1024])
    T  = 500
    Ncirc = 4

    # measurement parameters
    p1 = np.arange(0, 0.2, 0.04)
    p2 = np.arange(0.2, 0.439, 0.02)
    p3 = np.arange(0.44, 0.539, 0.01)
    p4 = np.arange(0.54, 0.63, 0.02)
    p5 = np.arange(0.64, 0.81, 0.04)
    Ps = np.concatenate((p1, p2, p3, p4, p5))

    # parallisation and datastorage
    save_dir        = "/home/t30/all/ge85cip/Documents/CMT_Thesis/circuit/data/classical/inf_sim/data_dicts/"    # directory to save the dictionary to
    datafile = f"cliff_dyn_dinf_maxL{Ls[-1]}_layer_avg_set{SLURM_ARRAY_TASK_ID}.pbz2"

    SLURM_cores = Ncirc
    assert Ncirc%SLURM_cores == 0, f"Ensemble size must be divisible by {SLURM_cores}"

    # define observables
    renyi      = np.zeros((Ls.shape[0], Ps.shape[0], T+1), dtype = np.float64)         # thermal + steady observable
    renyi_sq   = np.zeros((Ls.shape[0], Ps.shape[0], T+1), dtype = np.float64)         # thermal + steady observable
    stab_dists = []
    
    for nL, L in enumerate(Ls):
        stab_dists_L = np.zeros((Ps.shape[0], L), dtype = np.float64)      # steady-obs = Paige-like curve

        for nP, P in enumerate(Ps):
            
            with Pool(SLURM_cores) as pool:
                        # partial_init = partial(run_parallel, qdim = qdim, Nqudits = L, Ncirc = Ncirc//SLURM_cores, T = T, cliffs = cliff, mmtprob = p)
                        partial_init = partial(run_parallel, Nqudits = L, T = T, mmtprob = P)
                        pool_result = np.array(pool.map(partial_init, range(OFFSET, OFFSET + SLURM_cores)), dtype = object)
                        
                        renyi[nL, nP] = np.average(pool_result[:,0], axis = 0)
                        renyi_sq[nL, nP] = np.average(pool_result[:, 1], axis = 0)
                        stab_dists_L[nP] = np.average(pool_result[:, 2], axis = 0)
        stab_dists.append(stab_dists_L)

    # save to dictionary for each qdim
    run_data = {}

    # params
    run_data["Ls"] = Ls
    run_data["Ps"] = Ps
    run_data["Nc"] = Ncirc
    run_data["T"] = T + 1

    # observables
    run_data["renyi"] = renyi
    run_data["renyi_sq"] = renyi_sq
    run_data["stab_len_dist"] = stab_dists
    print(f"Saving: {datafile}")
    with bz2.BZ2File(save_dir + datafile, 'wb') as f:
        pickle.dump(run_data, f)


    

    

