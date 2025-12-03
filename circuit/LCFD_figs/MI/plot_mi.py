import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)

data_directory = "/space/ge85cip/CMT_Thesis/circuit/LCFD_data/MI/"
d2mi = np.load(data_directory + "d2_avg_mi_Nc10_T2000.npy")
d3mi = np.load(data_directory + "d3_avg_mi_Nc10_T2000.npy")
d3mi2 = np.load(data_directory + "d3_avg_mi_Nc10_T2000_set2.npy")
d5mi = np.load(data_directory + "d5_avg_mi_Nc10_T2000.npy")
# d7mi = np.load(data_directory + "d7_avg_mi_Nc10_T2000.npy")
d7mi = np.load(data_directory + "d7_avg_mi_Nc10_T2000_set2.npy")

fig, ax = plt.subplots(4, 1, tight_layout = True, figsize = (10, 20))

Ncirc = 10
T = 2000
headsize = 16
fontsize = 14
qdims = np.array([2, 3, 5, 7])
# qdims = np.array([3])#, 3, 5])
Ls = np.array([32, 64, 128, 256])

for nqdim, qdim in enumerate(qdims):    
    print(qdim)
    if qdim == 2:
        datafile = d2mi
        p0 = np.arange(.0,.1, 0.02)
        p1 = np.arange(.1,.2, 0.01)
        p2 = np.arange(.2,.36, 0.02)
        p3 = np.arange(.36,.8, 0.04)
        Ps = np.concatenate((p0, p1, p2, p3))

    elif qdim == 3:
        p0 = np.arange(.0,.24, 0.02)
        p1 = np.arange(.24,.4, 0.01)
        p2 = np.arange(.4,.56, 0.02)
        p3 = np.arange(.56,.8, 0.04)
        Ps1 = np.concatenate((p0, p1, p2, p3))
        
        in2_3 = 0.26
        fi2_3 = 0.29
        inps2 = np.where(Ps1 <= in2_3)[0][-1]
        fips2 = np.where(Ps1 >= fi2_3)[0][0]
        numRemove = Ps1[inps2+1:fips2].shape[0]
        Ps2 = np.arange(0.265, 0.285, 0.001)
        Ps = np.concatenate((Ps1[:inps2+1], Ps2, Ps1[fips2:]))

        if f"in2_{qdim}" in locals():
            datafile1 = d3mi
            datafile2 = d3mi2
            datafile = np.concatenate((datafile1[:, :inps2+1], datafile2, datafile1[:, fips2:]), axis = 1)

    elif qdim == 5:
        datafile = d5mi
        p0 = np.arange(.0,.12, 0.04)
        p1 = np.arange(.12,.3, 0.02)
        p2 = np.arange(.3,.4, 0.01)
        p3 = np.arange(.4,.6, 0.02)
        p4 = np.arange(.6,.84, 0.04)
        Ps = np.concatenate((p0, p1, p2, p3, p4))
    
    elif qdim == 7:
        datafile = d7mi
        # Ps = np.arange(0,0.84, 0.04)
        p0 = np.arange(.0,.20, 0.04)
        p1 = np.arange(.20,.32, 0.02)
        p2 = np.arange(.32,.48, 0.01)
        p3 = np.arange(.48,.6, 0.02)
        p4 = np.arange(.6,.84, 0.04)
        Ps = np.concatenate((p0, p1, p2, p3, p4))

    for nL, L in enumerate(Ls):
        ax[nqdim].plot(Ps, datafile[nL], label = f"L = {L}")
        ax[nqdim].scatter(Ps, datafile[nL], marker='o', s = 15)
        
        ax[nqdim].legend(fontsize = fontsize)
        ax[-1].set_xlabel("\n$p$\n", fontsize = headsize+3)
        ax[nqdim].set_ylabel("\n$I_{AB}\;|\;$" + f"d = {qdim}\n", fontsize = headsize+3)
        ax[nqdim].set_xlim(0,0.8)
        ax[nqdim].set_ylim(-0.003,0.045)
        ax[nqdim].set_yticks(np.arange(0, 0.041, 0.01))
        ax[nqdim].grid(True, which='major', linewidth = 0.3, linestyle = "--")

        ax[nqdim].tick_params(axis='x', labelsize=headsize, which="both", size = 4, tickdir = "in")
        ax[nqdim].tick_params(axis='y', labelsize=headsize, which="both", size = 4, tickdir = "in")
        ax[nqdim].xaxis.set_minor_locator(AutoMinorLocator(10))
    ax[nqdim].axvline(Ps[np.argmax(datafile[nL])], linestyle=':', linewidth=3, color = "black")
fig.savefig(f"avg_mi_varydL_Nc{Ncirc}_T{T}.png")
plt.show()
