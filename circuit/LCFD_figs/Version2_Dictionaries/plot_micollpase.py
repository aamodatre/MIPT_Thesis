import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)
import os, bz2, pickle

def load_cliff_data_v2(qdim:int, test = 0):
    data_dir = "/home/t30/all/ge85cip/Documents/CMT_Thesis/circuit/data/circuit/LCFD_data/data_dicts/"
    # data_dir = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/circuit/LCFD_data/discarded/"
    if test:
        filename = f"cliff_dyn_d{qdim}_test.pbz2"

    else:
        filename = f"cliff_dyn_d{qdim}_layer_avg.pbz2"

        if filename in os.listdir(data_dir):
            pass
        else:
            filename = f"cliff_dyn_d{qdim}_maxL128_layer_avg.pbz2"

    with bz2.open(data_dir + filename) as f:
        data_dict = pickle.load(f)

    print("\nListing Data Loaded:\n")
    print(f"QDim = {data_dict['qdim']}")
    print(f"Datatype = {data_dict['datatype']}")
    print("\n")
    print(f"Ensemble size   = {data_dict['Nc']}")
    print(f"Circuit lengths = {data_dict['Ls']}")
    print(f"Mmt. probs.     = {data_dict['Ps']}")
    print("\n")
    print(f"Runtime             = {data_dict['T']}")
    print(f"Thermalization time = {data_dict['T_therm']}")
    print(f"Steady runtime      = {data_dict['T_steady']}")
    print("\n")
    print(f"Renyi observable size    = {data_dict['renyi'].shape}")
    print(f"Renyi_Sq observable size = {data_dict['renyi_sq'].shape}")
    print(f"MI  observable size      = {data_dict['mutual_inf'].shape}")
    print(f"MI_Sq observable size    = {data_dict['mutual_inf_sq'].shape}")
    print(f"Renyi prof observable size  = ({len(data_dict['renyi_prof'])}, L-1)")

    print("\n")

    return data_dict


def MI_collapse(data_dict, Pc = 0.16):
    nus = np.linspace(1, 1.4, 25)
    headsize = 16
    fontsize = 14

    fig, ax = plt.subplots(5,5, tight_layout = True, figsize = (27, 18))
    for Nnu, nu in enumerate(nus):          # iterate over crit. exp.
        for nL, L in enumerate(data_dict['Ls']):         # iterate over sys. dim.
            if L > 16:
                ax[Nnu//5, Nnu%5].scatter((data_dict['Ps'] - Pc) * (L ** (1/nu)), data_dict['mutual_inf'][nL], marker = ".", s =15, label = f"L = {L}")
            # ax[Nnu//5, Nnu%5].plot(Ps, datafile[nL], label = f"L = {L}")
            
        ax[0,0].legend(fontsize = fontsize)
    # ax[-1].set_xlabel("\n$p$\n", fontsize = headsize+3)
        # ax[Nnu//5, Nnu%5].xaxis.set_minor_locator(AutoMinorLocator(10))
        ax[Nnu//5, Nnu%5].text(0.15, 0.90, f"$ν= {nu:.3f}$",
                horizontalalignment='center',
                verticalalignment='center',
                transform = ax[Nnu//5, Nnu%5].transAxes, 
                fontsize=18)
        ax[Nnu//5, Nnu%5].set_yticks(np.arange(0, 0.041, 0.01))
        # ax[Nnu//5, Nnu%5].set_xlim(-3, 3)
        ax[Nnu//5, Nnu%5].grid(True, which='major', linewidth = 0.3, linestyle = "--")
        ax[Nnu//5, Nnu%5].tick_params(axis='x', labelsize=headsize, which="both", size = 4, tickdir = "in")
        ax[Nnu//5, Nnu%5].tick_params(axis='y', labelsize=headsize, which="both", size = 4, tickdir = "in")
    # ax[nqdim].axvline(Ps[np.argmax(datafile[nL])], linestyle=':', linewidth=3, color = "black")
    # fig.savefig(f"avg_mi_varydL_Nc{Ncirc}_T{T}.png")
    fig.savefig(f"temp_LCFD{data_dict['qdim']}_MICritExp")
    plt.show()

    # fig, ax = plt.subplots(1,1, tight_layout = True, figsize = (7,5))
    # for Nnu, nu in enumerate(nus):
    #     if nu == 4/3:
    #         for nL, L in enumerate(Ls):
                
    #             ax.scatter((Ps - Pc) * (L ** (1/nu)), datafile[nL], marker = ".", s =15, label = f"L = {L}")
    #             # ax[Nnu//5, Nnu%5].plot(Ps, datafile[nL], label = f"L = {L}")
                
    #         ax.legend(fontsize = fontsize)
    #     #     ax[-1].set_xlabel("\n$p$\n", fontsize = headsize+3)
    #         # ax[Nnu//5, Nnu%5].xaxis.set_minor_locator(AutoMinorLocator(10))q
    #         ax.text(0.15, 0.90, f"$ν= {nu:.3f}$",
    #                 horizontalalignment='center',
    #                 verticalalignment='center',
    #                 transform = ax.transAxes, 
    #                 fontsize=18)
    #         ax.set_yticks(np.arange(0, 0.041, 0.01))
    #         ax.grid(True, which='major', linewidth = 0.3, linestyle = "--")
    #         ax.tick_params(axis='x', labelsize=headsize, which="both", size = 4, tickdir = "in")
    #         ax.tick_params(axis='y', labelsize=headsize, which="both", size = 4, tickdir = "in")
    # # ax[nqdim].axvline(Ps[np.argmax(datafile[nL])], linestyle=':', linewidth=3, color = "black")
    # # fig.savefig(f"avg_mi_varydL_Nc{Ncirc}_T{T}.png")
    # # fig.savefig(f"Temp_LCFD{qdim}_7b_MICritExp")
    # plt.show()

def S_collapse(data_dict, Pc = 0.16):
    nus = np.linspace(1, 1.4, 25)
    headsize = 16
    fontsize = 14
    nPc = np.where(np.isclose(data_dict['Ps'],Pc))[0][0]
    fig, ax = plt.subplots(5, 5, figsize = (27, 18), tight_layout = True)
    Sa_steady_avg = np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)

    for Nnu, nu in enumerate(nus):
        for nL, L in enumerate(data_dict["Ls"]):
            ax[Nnu//5, Nnu%5].scatter((data_dict["Ps"] - Pc) * (L ** (1/nu)), np.abs(Sa_steady_avg[nL] - Sa_steady_avg[nL, nPc]), label = f"L = {L}", s = 15)
        ax[Nnu//5, Nnu%5].set_title(f"{nu:.3f}", fontsize = headsize)
        ax[Nnu//5, Nnu%5].set_yscale('log')
        ax[Nnu//5, Nnu%5].set_xlim(-5,5)
        ax[Nnu//5, Nnu%5].tick_params(labelsize = headsize)
    ax[0,0].legend(fontsize = fontsize)
    fig.savefig(f"temp_LCFD{data_dict['qdim']}_SCritExp")
    plt.show()

if __name__ == "__main__":
    qdims = np.array([2, 3, 5, 7, 11, 13])

    data2 = load_cliff_data_v2(2)
    data3 = load_cliff_data_v2(3)
    data5 = load_cliff_data_v2(5)
    data7 = load_cliff_data_v2(7)
    data11 = load_cliff_data_v2(11)
    data13 = load_cliff_data_v2(13)
    
    # MI_collapse(data2, 0.16)
    # MI_collapse(data3, 0.28)
    # MI_collapse(data5, 0.38)
    # MI_collapse(data7, 0.41)
    # MI_collapse(data11, 0.44)
    # MI_collapse(data13, 0.45)

    S_collapse(data2, 0.16)
    S_collapse(data3, 0.28)
    S_collapse(data5, 0.38)
    S_collapse(data7, 0.41)
    S_collapse(data11, 0.44)
    S_collapse(data13, 0.45)