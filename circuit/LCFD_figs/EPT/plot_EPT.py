import numpy as np
import matplotlib.pyplot as plt

fontsize = 14
headsize = 16
qdims = np.array([2, 3])#, 5])
datadir = "/space/ge85cip/CMT_Thesis/circuit/LCFD_data/EPT/"
figdir = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/LCFD_figs/EPT/"
fig, ax = plt.subplots(3, 1, tight_layout = True, figsize = (15, 24))
for nqdim, qdim in enumerate(qdims):
    if qdim == 2:
        datafile = "d2_avg_renyi_T2000_set2.npy" 
        print(nqdim, qdim, datadir + datafile)
        Ps = np.array([0, 0.04, 0.08, 0.12, 0.14, 0.15, 0.16, 0.17, 0.18, 0.22, 0.30, 0.34, 0.38])


    elif qdim == 3:
        datafile = "d3_avg_renyi_T2000_set2.npy"
        print(nqdim, qdim, datadir + datafile)
        # Ps = np.array([0, 0.04, 0.08, 0.12, 0.16, 0.18, 0.22, 0.24, 0.25, 0.26, 0.27, 0.30, 0.34, 0.38])
        Ps = np.array([0, 0.04, 0.08, 0.12, 0.16, 0.18, 0.22, 0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30, 0.34, 0.38])

        
    elif qdim == 5:
        datafile = "d5_avg_renyi_T2000_set2.npy"
        print(nqdim, qdim, datadir + datafile)
        Ps = np.array([0, .04, .08, .12, .18, .22, .26, .29, .30, .31, .32, .34, .38, .42])

    Ls = np.array([4, 8, 16, 32, 64, 128, 256, 512])
    T = 2000
    Ncirc = 10
    avg_renyi = np.load(datadir + datafile)
    for avr in range(avg_renyi.shape[0]):
        ax[nqdim].plot(Ls, avg_renyi[avr], label = f"p = {Ps[avr]}")
        ax[nqdim].scatter(Ls, avg_renyi[avr])    
        
    ax[nqdim].set_xscale("log")
    ax[nqdim].set_yscale("log")
    ax[nqdim].legend(fontsize = fontsize)
    ax[nqdim].set_xlabel("L", fontsize = headsize)
    ax[nqdim].set_ylabel(f"$S_A\;(p; |A| = L/2)$ | $d = {qdim}$", fontsize = headsize)
    # ax[nqdim].set_title(f"EPT", fontsize = headsize)
    ax[nqdim].set_xticks(Ls, Ls)
    ax[nqdim].set_yticks([1,5,10,50,100], [1,5,10,50,100])
    ax[nqdim].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4)
    ax[nqdim].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True)
# fig.suptitle(f", fontsize = headsize)

# fig.savefig(figdir + f"cliffd_LCFD_EPT.png")
plt.show()  