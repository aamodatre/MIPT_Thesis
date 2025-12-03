# python library imports
import numpy as np
import matplotlib.pyplot as plt
import os

# local imports
from qudit_setup import *

if __name__ == "__main__":

    # circuit specifications
    transition = 0
    dynamics = 1

    cliffdir = "/home/t30/all/ge85cip/Documents/CMT_Thesis/scratch/cliff_Alg_Ali/"
    cliff2 = np.load(cliffdir + "cliff_d2_n2_Alg_Ali.npy")
    cliff3 = np.load(cliffdir + "cliff_d3_n2_Alg_Ali.npy")
    cliff5 = np.load(cliffdir + "cliff_d5_n2_Alg_Ali.npy")
    
    qdim = 3
    if qdim == 2:
        cliff = cliff2

    elif qdim == 3:
        cliff = cliff3

    elif qdim == 5:
        cliff = cliff5

    headsize = 16
    fontsize = 14
    
    if dynamics:
        mmtprobs = np.array([0, 0.04, 0.08, 0.12, 0.16, 0.18, 0.22, 0.24, 0.25, 0.26, 0.27, 0.30, 0.34, 0.38])
        Nqubits = 512                
        Ncirc = 6     # ensemble size
        T = 350
        
        assert Nqubits%2 == 0

        avg_renyi = np.zeros((mmtprobs.shape[0], T+1), dtype = np.float64)

        # plotting specifications
        fig, ax = plt.subplots(1,1, tight_layout = True, figsize = (12,8))

        for nmmp, mmtprob in enumerate(mmtprobs):
            print(mmtprob)
            cc = LCFD(qdim, Nqubits, Ncirc, T, cliff, mmtprob)
            avg_renyi[nmmp] = cc.renyi_avg
            ax.plot(range(cc.T+1), cc.renyi_avg, label = f"p = {mmtprob}")
        np.save("/space/ge85cip/CMT_Thesis/circuit/LCFD_data/EG/"+f"avg_renyi_cliffd{qdim}_varyP_{Nqubits}_{Ncirc}_{T}_set3", avg_renyi)
        
        ax.legend(fontsize = fontsize)
        ax.set_xlabel("t", fontsize = headsize)
        ax.set_ylabel("$S_A\;(p; |A| = L/2)$", fontsize = headsize)
        ax.set_title(f"d = {qdim}, L = {Nqubits}, T = {T}, # = {Ncirc}", fontsize = headsize)
        ax.tick_params(axis='x', labelsize=headsize)
        ax.tick_params(axis='y', labelsize=headsize)
        plt.savefig(f"cliffd{qdim}_varyP_{Nqubits}_{Ncirc}_{T}_set3.png")
        plt.show()

    if transition:
        datafile = f"d{qdim}_avg_renyi_T2000.npy"
        Ps = np.array([0, 0.04, 0.08, 0.12, 0.16, 0.18, 0.22, 0.24, 0.25, 0.26, 0.27, 0.30, 0.34, 0.38])
        Ls = np.array([4, 8, 16, 32, 64, 128, 256, 512])
        T = 2000
        Ncirc = 10

        if not datafile in os.listdir(os.getcwd()+"/LCFD_data/"):

            avg_renyi = np.zeros((Ps.shape[0], Ls.shape[0]), dtype = np.float64)      # thermal phases
            std_renyi = np.zeros((Ps.shape[0], Ls.shape[0]), dtype = np.float64)      # thermal phases
            
            for nprob, p in enumerate(Ps):
                for nL, L in enumerate(Ls):
                    cc = LCFD(qdim, L, Ncirc, T, cliff, p)
                    avg_renyi[nprob, nL] = np.average(cc.renyi_avg[400:]) 
                    std_renyi[nprob, nL] = np.std(cc.renyi_avg[400:])
            np.save(f"d{qdim}_avg_renyi_T{T}", avg_renyi)
            np.save(f"d{qdim}_std_renyi_T{T}", std_renyi)

        else:
            avg_renyi = np.load(os.getcwd()+"/LCFD_data/"+ datafile)
            fig, ax = plt.subplots(1,1, tight_layout = True, figsize = (12,8))

            for avr in range(avg_renyi.shape[0]):
                ax.plot(Ls, avg_renyi[avr], label = f"p = {Ps[avr]}")    
                ax.scatter(Ls, avg_renyi[avr])    
            
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.legend(fontsize = fontsize)
            ax.set_xlabel("L", fontsize = headsize)
            ax.set_ylabel("$S_A\;(p; |A| = L/2)$", fontsize = headsize)
            # ax.set_title(f"L = {Nqubits}, T = {T}, # = {Ncirc}", fontsize = headsize)
            ax.set_title(f"EPT", fontsize = headsize)
            ax.set_xticks(Ls, Ls)
            ax.set_yticks([1,5,10,50,100], [1,5,10,50,100])
            ax.tick_params(axis='x', labelsize=headsize)
            ax.tick_params(axis='y', labelsize=headsize)
            # plt.savefig(f"./LCF_replica_figs/cliff2_LCF_EPT.png")
            plt.show()