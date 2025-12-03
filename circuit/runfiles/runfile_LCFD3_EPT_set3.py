# python library imports
import numpy as np
import matplotlib.pyplot as plt
import os

# local imports
from qudit_setup import *

if __name__ == "__main__":

    # circuit specifications

    transition = 1
    dynamics = 0

    # cliffdir = "/home/t30/all/ge85cip/Documents/CMT_Thesis/scratch/cliff_Alg_Ali/"
    cliffdir = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/scratch/cliff_Alg_Ali/"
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
        mmtprobs = np.array([0, .03, .06, .09, .15, .20])
        Nqubits = 512                
        Ncirc = 6     # ensemble size
        T = 350
        
        assert Nqubits%2 == 0

        # plotting specifications
        fig, ax = plt.subplots(1,1, tight_layout = True, figsize = (12,8))

        for mmtprob in mmtprobs:
            print(mmtprob)
            cc = LCFD(qdim, Nqubits, Ncirc, T, cliff, mmtprob)
            ax.plot(range(cc.T+1), cc.renyi_avg, label = f"p = {mmtprob}")
        
        ax.legend(fontsize = fontsize)
        ax.set_xlabel("t", fontsize = headsize)
        ax.set_ylabel("$S_A\;(p; |A| = L/2)$", fontsize = headsize)
        ax.set_title(f"d = {qdim}, L = {Nqubits}, T = {T}, # = {Ncirc}", fontsize = headsize)
        ax.tick_params(axis='x', labelsize=headsize)
        ax.tick_params(axis='y', labelsize=headsize)
        plt.savefig(f"cliffd{qdim}_varyP_{Nqubits}_{Ncirc}_{T}.png")
        plt.show()

    if transition:
        T = 2000
        datafile = f"d{qdim}_avg_renyi_T{T}_set3.npy"
        # Ps = np.array([0, 0.04, 0.08, 0.12, 0.16, 0.18, 0.22, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30, 0.34, 0.38])
        Ps = np.arange(0.265, 0.285, 0.001)
        Ls = np.array([4, 8, 16, 32, 64, 128, 256, 512])
        Ncirc = 10

        if not datafile in os.listdir("/space/ge85cip/CMT_Thesis/circuit/LCFD_data/EPT/"):

            avg_renyi = np.zeros((Ps.shape[0], Ls.shape[0]), dtype = np.float64)      # thermal phases
            std_renyi = np.zeros((Ps.shape[0], Ls.shape[0]), dtype = np.float64)      # thermal phases
            
            for nprob, p in enumerate(Ps):
                for nL, L in enumerate(Ls):
                    cc = LCFD(qdim, L, Ncirc, T, cliff, p)
                    avg_renyi[nprob, nL] = np.average(cc.renyi_avg[400:]) 
                    std_renyi[nprob, nL] = np.std(cc.renyi_avg[400:])
            np.save(f"/space/ge85cip/CMT_Thesis/circuit/LCFD_data/EPT/d{qdim}_avg_renyi_T{T}_set3", avg_renyi)
            np.save(f"/space/ge85cip/CMT_Thesis/circuit/LCFD_data/EPT/d{qdim}_std_renyi_T{T}_set3", std_renyi)

        else:
            avg_renyi = np.load("/space/ge85cip/CMT_Thesis/circuit/LCFD_data/EPT/"+ datafile)
            fig, ax = plt.subplots(1,1, tight_layout = True, figsize = (12,8))

            for avr in range(avg_renyi.shape[0]):
                ax.plot(Ls, avg_renyi[avr], label = f"p = {Ps[avr]:.3f}")
                # ax.plot(Ls, np.log2(Ls), "black")    
                ax.scatter(Ls, avg_renyi[avr], s = 2)    
            
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.legend(fontsize = fontsize)
            ax.set_xlabel(f"\n\n\n\n\n\nL", fontsize = headsize)
            ax.set_ylabel("$S_A\;(p; |A| = L/2)$", fontsize = headsize)
            # ax.set_title(f"L = {Nqubits}, T = {T}, # = {Ncirc}", fontsize = headsize)
            ax.set_title(f"EPT", fontsize = headsize)
            ax.set_xticks(Ls, Ls)
            ax.set_yticks([1,5,10,50,100], [1,5,10,50,100])
            ax.tick_params(axis='x', labelsize=headsize)
            ax.tick_params(axis='y', labelsize=headsize)
            # plt.savefig(f"./LCFD_figs/cliffd{qdim}_LCFD_EPT_set3.png")
            plt.show()