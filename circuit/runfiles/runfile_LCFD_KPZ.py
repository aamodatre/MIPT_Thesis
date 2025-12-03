# python library imports
import numpy as np
import matplotlib.pyplot as plt
import os

# local imports
from qudit_setup_std import *

if __name__ == "__main__":

    # circuit specifications

    KPZ = 1
    SLP = 0
    transition = 0
    dynamics = 0

    cliff2 = np.load("../scratch/cliff_d2_n2.npy")
    cliff3 = np.load("../scratch/cliff_d3_n2.npy")
    cliff5 = np.load("../scratch/cliff_d5_n2.npy")
    
    qdim = 5
    if qdim == 2:
        cliff = cliff2

    elif qdim == 3:
        cliff = cliff3

    elif qdim == 5:
        cliff = cliff5

    headsize = 16
    fontsize = 14
    
    if KPZ:
        qdims = np.array([2,3,5])
        # mmtprobs = np.array([0])
        Nqubits = 512       
        Ncirc = 6     # ensemble size
        T = 350
        
        assert Nqubits%2 == 0
    
        avg_renyi = np.zeros((qdims.shape[0], T+1), dtype = np.float64)
        std_renyi = np.zeros((qdims.shape[0], T+1), dtype = np.float64)

        # plotting specifications
        # fig, ax = plt.subplots(1,1, tight_layout = True, figsize = (12,8))


        for nqdim, qdim in enumerate(qdims):    
            if qdim == 2:
                cliff = cliff2

            elif qdim == 3:
                cliff = cliff3

            elif qdim == 5:
                cliff = cliff5
            # for nmmp, mmtprob in enumerate(mmtprobs):
            print(f"\nrunning qdim {qdim}, L {Nqubits}, mmtprob {0}")
            cc = LCFD(int(qdim), Nqubits, Ncirc, T, cliff, 0)
            avg_renyi[nqdim] = cc.renyi_avg
            std_renyi[nqdim] = cc.renyi_std
            # ax.plot(range(cc.T+1), cc.renyi_avg, label = f"p = {mmtprob}")
        
        np.save(f"KPZ_avg_renyi_cliffd__P0_{Nqubits}_{Ncirc}_{T}", avg_renyi)
        np.save(f"KPZ_std_renyi_cliffd__P0_{Nqubits}_{Ncirc}_{T}", std_renyi)
        
        # ax.legend(fontsize = fontsize)
        # ax.set_xlabel("t", fontsize = headsize)
        # ax.set_ylabel("$S_A\;(p; |A| = L/2)$", fontsize = headsize)
        # ax.set_title(f"d = {qdim}, L = {Nqubits}, T = {T}, # = {Ncirc}", fontsize = headsize)
        # ax.tick_params(axis='x', labelsize=headsize)
        # ax.tick_params(axis='y', labelsize=headsize)
        # # plt.savefig(f"cliffd{qdim}_varyP_{Nqubits}_{Ncirc}_{T}_set2.png")
        # plt.show()

        

    if dynamics:
        mmtprobs = np.array([0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33, 0.34])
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
        np.save(f"avg_renyi_cliffd{qdim}_varyP_{Nqubits}_{Ncirc}_{T}_set2", avg_renyi)
        
        ax.legend(fontsize = fontsize)
        ax.set_xlabel("t", fontsize = headsize)
        ax.set_ylabel("$S_A\;(p; |A| = L/2)$", fontsize = headsize)
        ax.set_title(f"d = {qdim}, L = {Nqubits}, T = {T}, # = {Ncirc}", fontsize = headsize)
        ax.tick_params(axis='x', labelsize=headsize)
        ax.tick_params(axis='y', labelsize=headsize)
        plt.savefig(f"cliffd{qdim}_varyP_{Nqubits}_{Ncirc}_{T}_set2.png")
        plt.show()

    if transition:
        datafile = f"d{qdim}_avg_renyi_T2000.npy"
        Ps = np.array([0, 0.04, 0.08, 0.12, 0.16, 0.18, 0.22, 0.30, 0.34, 0.38])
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

    if SLP:
        qdims = np.array([2, 3, 5])
        Ncirc = 10
        T = 2000
        Ls = np.array([4, 8, 16, 32, 64, 128])#, 256])
        mmtprobs = np.hstack((np.arange(0, 0.44, .02), np.arange(0.44, 1.02, 0.04).round(3)))

        datafile_SP = f"SPtrans_T2000.npy"
        datafile_SLP = f"SLPtrans_T2000.npy"

        if not datafile_SLP in os.listdir(os.getcwd()+"/LCFD_SLP_data/"):
            SP = np.zeros((qdims.shape[0], Ls.shape[0], mmtprobs.shape[0]), dtype = np.float64)      # thermal phases
            SLP = np.zeros((qdims.shape[0], Ls.shape[0], mmtprobs.shape[0]), dtype = np.float64)      # thermal phases

            for nqdim, qdim in enumerate(qdims):

                if qdim == 2:
                    cliff = cliff2

                elif qdim == 3:
                    cliff = cliff3

                elif qdim == 5:
                    cliff = cliff5

                for nL, L in enumerate(Ls):
                    for nmmt, mmtprob in enumerate(mmtprobs):
                        print(f"\nrunning qdim {qdim}, L {L}, mmtprob {mmtprob}")
                        cc = LCFD(int(qdim), L, Ncirc, T, cliff, mmtprob)
                        SP[nqdim, nL, nmmt] = np.average(cc.renyi_avg[400:])
                        SLP[nqdim, nL, nmmt] = np.average(cc.renyi_avg[400:])/L

            np.save(datafile_SP, SP)
            np.save(datafile_SLP, SLP)
        
        # load data
        # plot later

            # std_renyi = np.zeros((Ps.shape[0], Ls.shape[0]), dtype = np.float64)      # thermal phases
            
            # for nprob, p in enumerate(Ps):
            #     for nL, L in enumerate(Ls):
            #         cc = LCFD(qdim, L, Ncirc, T, cliff, p)
            #         avg_renyi[nprob, nL] = np.average(cc.renyi_avg[400:]) 
            #         std_renyi[nprob, nL] = np.std(cc.renyi_avg[400:])
            # np.save(f"d{qdim}_avg_renyi_T{T}", avg_renyi)
            # np.save(f"d{qdim}_std_renyi_T{T}", std_renyi)

        # define data parameters

        # if data doesn't already exist
        # generate and save data
        
        # plot data
