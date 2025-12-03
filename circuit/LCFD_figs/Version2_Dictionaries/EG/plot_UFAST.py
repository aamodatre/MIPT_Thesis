import itertools as it
import os, pickle, bz2
from pprint import pprint
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)
from matplotlib.legend_handler import HandlerLine2D


# for optimizing nu
from scipy.interpolate import interp1d
from scipy.optimize import minimize, Bounds



def load_cliff_data_v2(qdim:int, test = 0):
    data_dir = "/home/t30/all/ge85cip/Documents/CMT_Thesis/circuit/data/circuit/LCFD_data/data_dicts/"
    # data_dir = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/circuit/LCFD_data/discarded/"
    if test:
        # filename = f"cliff_dyn_d{qdim}_test.pbz2"
        filename = f"cliff_dyn_d{qdim}_maxL256_layer_avg_set21.pbz2"

    else:
        # filename = f"cliff_dyn_d{qdim}_layer_avg.pbz2"
        filename = f"cliff_dyn_d{qdim}_layer_avg_test.pbz2"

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

def load_cliff_SLD_data_v2(qdim:int, test = 0):
    data_dir = "/home/t30/all/ge85cip/Documents/CMT_Thesis/circuit/data/circuit/LCFD_data/data_dicts/"
    # data_dir = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/circuit/LCFD_data/discarded/"
    if test:
        # filename = f"cliff_dyn_d{qdim}_test.pbz2"
        filename = f"cliff_dyn_d{qdim}_maxL256_layer_avg_set21.pbz2"

    else:
        # filename = f"cliff_dyn_d{qdim}_layer_avg.pbz2"
        filename = f"cliff_dyn_d{qdim}_maxL256_layer_avg_set1_SLD.pbz2"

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
    print(f"Stabilizer Len Dist size  = ({len(data_dict['stab_len_dist'])}, L-1)")

    print("\n")

    return data_dict

def plot_EG(data_dict):

    # extract probabilities
    Ps = data_dict['Ps']

    # For the largest L, plot probabilities with time
    Sa = data_dict['renyi'][-1]

    # Time
    T = range(data_dict['T'])

    for nP, p in enumerate(Ps):
        plt.plot(T, Sa[nP], label = f"{P}")
    plt.show()

def plot_four_obs(data_dict, Pc = 0.16,  PCutoff_EPT = 1):
    fontsize = 14
    headsize = 16

    fig, ax = plt.subplots(3,2, figsize = (20, 35))

    # EG
    Ps = data_dict['Ps']
    Sa = data_dict['renyi'][-1]
    T = range(data_dict['T'])

    for nP, P in enumerate(Ps):
        ax[0].plot(T, Sa[nP], label = f"{P}")
    ax[0].set_yscale('log')
    
    # EPT
    Ps = np.fromiter(it.filterfalse(lambda x: x > PCutoff_EPT, data_dict['Ps']), dtype = np.float32)

    Ls = data_dict['Ls']
    Sa_steady_avg = np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)
    for nP, P in enumerate(Ps):
        ax[0,1].set_xscale("log")
        ax[0,1].set_yscale("log")
        ax[0,1].plot(Ls, Sa_steady_avg[:, nP], label = f"p = {P:.2f}")
        ax[0,1].scatter(Ls, Sa_steady_avg[:, nP])    
        # ax[0,1].legend(fontsize = fontsize)
        ax[0,1].set_xlabel("L", fontsize = headsize)
        ax[0,1].set_ylabel(f"$S_A\;(p; |A| = L/2)$ | $d = {data_dict['qdim']}$", fontsize = headsize)
        # ax[0,1].set_title(f"EPT", fontsize = headsize)
        ax[0,1].set_xticks(Ls, Ls)
        ax[0,1].set_yticks([1,5,10,50,100], [1,5,10,50,100])
        ax[0,1].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4)
        ax[0,1].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True)
    
    # MI 
    L_init = np.where(data2['Ls']> 16)[0][0]
    Ls = data_dict['Ls'][L_init:]
    Mi = data_dict['mutual_inf'][L_init:, :]
    Ps = data_dict['Ps']
    for nL, L in enumerate(Ls):
        # ax[1,0].set_xlabel("\n$p$\n", fontsize = headsize+3)
        ax[1,0].set_ylabel("\n$I_{AB}\;|\;$" + f"d = {data_dict['qdim']}\n", fontsize = headsize+3)
        ax[1,0].set_xlim(0,0.8)
        ax[1,0].set_ylim(-0.003,0.045)
        ax[1,0].set_yticks(np.arange(0, 0.041, 0.01))
        ax[1,0].grid(True, which='major', linewidth = 0.3, linestyle = "--")

        ax[1,0].xaxis.set_minor_locator(AutoMinorLocator(10))
        ax[1,0].tick_params(axis='x', labelsize=headsize, which="both", size = 4, tickdir = "in")
        ax[1,0].tick_params(axis='y', labelsize=headsize, which="both", size = 4, tickdir = "in")
        ax[1,0].tick_params(which='major', width = 2)
        # ax.tick_params(which='minor', length=4, color='r')
        ax[1,0].set_ylim(-0.002, 0.047)

        ax[1,0].plot(Ps, Mi[nL], label = f"L = {L}")
        ax[1,0].scatter(Ps, Mi[nL], marker='o', s = 15)
        ax[1,0].legend(fontsize = fontsize)
    ax[1,0].axvline(Ps[np.argmax(Mi[nL])], linestyle=':', linewidth=2.5, color = "black")


    # LOG Scaling
    index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
    Sa_Pc = data_dict['renyi'][:, index_Pc]
    Ls = data_dict['Ls']
    Ts = range(data_dict['T'])
    print(f"{index_Pc = }, {data_dict['Ps'][index_Pc] = }")
    
    ax[1,1].set_xscale("log")
    # ax[1,1].set_yscale("log")
    ax[1,1].plot(Ts, np.log2(Ts), ":k")
    for nL, L in enumerate(Ls):
        ax[1,1].scatter(Ts, Sa_Pc[nL], s = 1)

    # renyi profile
    Ls = data_dict['Ls']
    Ps = data_dict['Ps']
    renyi_prof = data_dict['renyi_prof']

    gs = ax[2, 1].get_gridspec()
    for axs in ax[2,:]:
        axs.remove()
    ax_prof = fig.add_subplot(gs[2, :])

    for nP, P in enumerate(Ps):
        ax_prof.plot(range(Ls[-1] - 1), renyi_prof[-1][nP])
        # ax_prof.scatter(range(Ls[-1] - 1), renyi_prof[-1][nP])
    ax_prof.set_yscale('log')
    # plt.savefig(f'qdim{data_dict["qdim"]}_obs.png')
    plt.show()

def final_EG():
    fontsize = 14
    headsize = 16
    linewidth = 2

    qdims = np.array([2, 3, 5, 7, 11, 13]) # , 3, 5, 7, 11, 13
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    nplots = 1

    fig, ax = plt.subplots(nplots,1, figsize = (8, 4 * nplots), sharex = True, gridspec_kw = {'wspace':1, 'hspace':0.02}, constrained_layout = True)
    for i, qdim in enumerate(qdims[:nplots]):
        
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[i]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls']
        Ps = data_dict['Ps']
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        Tmax = 200 #data_dict['T']
        T = range(Tmax)
        Sa = data_dict['renyi'][-1]
        Sa = Sa[:, :Tmax]
        
        Ps_low = Ps[:index_Pc]
        Ps_high = Ps[index_Pc + 1:index_Ps_max]
        if qdim == 2:
            Ps_high = Ps[index_Pc + 1:index_Ps_max][:10]
        print(Ps_high)
        cmap_low = plt.get_cmap('Blues')
        cmap_high = plt.get_cmap('Reds')
        colors_low_shape = np.sum([1 for P in Ps_low if np.isclose(np.round(P/0.04,0), (P/0.04))])
        colors_high_shape = np.sum([1 for P in Ps_high if np.isclose(np.round(P/0.04,0), (P/0.04))])
        colors_low = cmap_low(np.linspace(0.2,0.9,colors_low_shape))
        colors_high = cmap_high(np.linspace(0.2,0.9,colors_high_shape)[::-1])
        
        [x.set_linewidth(linewidth) for x in ax.spines.values()]
        ax.set_prop_cycle(color=colors_low)
        for nP, P in enumerate(Ps_low):
            P_filter = P / 0.04
            if np.isclose(np.round(P_filter,0), P_filter):
                ax.plot(T, Sa[nP], linewidth = linewidth, label = f"{P:0.2f}")
            # ax[0].scatter(T, Sa[nP])    

        ax.set_prop_cycle(color=colors_high)
        for nP, P in enumerate(Ps_high):
            P_filter = P / 0.04
            if np.isclose(np.round(P_filter,0), P_filter):
                ax.plot(T, Sa[nP + 1 + Ps_low.shape[0]], linewidth = linewidth, label = f"{P:0.2f}")
            # ax.scatter(Ts, avg_renyi[nP+ 1 + Ps_low.shape[0]])    

        ax.plot(T, Sa[Ps_low.shape[0]], "k", linewidth = linewidth + 1, label = r"$p_c \approx $ "+ f"{Pc}")
        
        ax.legend(fontsize = fontsize , ncol = 1 if qdim == 2 else 2, bbox_to_anchor=(1.04, 1), loc="upper left",
                handlelength=1,  # shorten line length in legend
                handleheight=0.8,)
        # ax.set_ylabel(f"$q = {qdim}$\n", fontsize = headsize, labelpad = 5)
        ax.text(0, 120, f"q = {qdim}", fontsize = fontsize, weight = 550)
        # ax.set_xticks(Ls, Ls)
        # ax.set_yticks([1,5,10,50,100], [1,5,10,50,100])
        ax.tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
        ax.tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
        ax.tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
        ax.tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

        ax.xaxis.set_minor_locator(AutoMinorLocator(10))
        ax.yaxis.set_minor_locator(AutoMinorLocator(10))
        # ax.set_yscale('log')
        # ax.set_xscale('log')
    # ax[0].set_title(f"$S_A\;(p; |A| = L/2, L = {Ls[-1]})$\n", fontsize = headsize, pad = 5)
    fig.supylabel(f"$S_A\;(p; |A| = L/2, L = {Ls[-1]})$\n", fontsize = headsize, x = -0.05, y = 0.6)
    ax.set_xlabel("\nt", fontsize = headsize, labelpad = 5)
    # fig.savefig("Final_LCFD_EG_d235.png", dpi = 300, bbox_inches = "tight")
    fig.savefig("Final_LCFD_EG_d2.pdf", bbox_inches = "tight")
    plt.show()

def final_EG_collapse(gamma, zeta = 1):
    fontsize = 14
    headsize = 16
    linewidth = 2
    
    qdims = np.array([2, 3, 5, 7, 11, 13]) # , 3, 5, 7, 11, 13
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    nplots = 2

    fig, ax = plt.subplots(nplots,1, figsize = (10, 4 * nplots), sharex = True, gridspec_kw = {'wspace':1, 'hspace':0.02}, constrained_layout = True)
    for i, qdim in enumerate(qdims[:nplots]):
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[i]
        qdim = data_dict['qdim']
        Ps = data_dict['Ps']
        Ls = data_dict['Ls']
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        
        Tmax = 200 #data_dict['T']
        T = range(Tmax)
        
        Ps_low = Ps[:index_Pc]
        Ps_high = Ps[index_Pc + 1:index_Ps_max]
        
        cmap_low = plt.get_cmap('Blues')
        cmap_high = plt.get_cmap('Reds')
        colors_low_shape = np.sum([1 for P in Ps_low if np.isclose(np.round(P/0.04,0), (P/0.04))])
        colors_high_shape = np.sum([1 for P in Ps_high if np.isclose(np.round(P/0.04,0), (P/0.04))])
        colors_low = cmap_low(np.linspace(0.2,0.9,colors_low_shape))
        colors_high = cmap_high(np.linspace(0.2,0.9,colors_high_shape)[::-1])
        
        [x.set_linewidth(linewidth) for x in ax[i].spines.values()]

        
        for nL, L in enumerate(Ls):

            Sa = data_dict['renyi'][nL]
            Sa = Sa[:, :Tmax]

            ax[i].set_prop_cycle(color=colors_low)
            for nP, P in enumerate(Ps_low):
                P_filter = P / 0.04
                if np.isclose(np.round(P_filter,0), P_filter):
                    ax[i].plot(T/(L**zeta), Sa[nP]/(L**gamma), linewidth = linewidth, label = f"{P:0.2f}")
                # ax[0].scatter(T, Sa[nP])    

            ax[i].set_prop_cycle(color=colors_high)
            for nP, P in enumerate(Ps_high):
                P_filter = P / 0.04
                if np.isclose(np.round(P_filter,0), P_filter):
                    ax[i].plot(T/(L**zeta), Sa[nP + 1 + Ps_low.shape[0]]/(L**gamma), linewidth = linewidth, label = f"{P:0.2f}")
                # ax.scatter(Ts, avg_renyi[nP+ 1 + Ps_low.shape[0]])    

            ax[i].plot(T/(L**zeta), Sa[Ps_low.shape[0]]/(L**gamma), "k", linewidth = linewidth + 1, label = r"$p_c \approx $ "+ f"{Pc}")
        
        # ax[i].legend(fontsize = fontsize , ncol = 2, bbox_to_anchor=(1.04, 1), loc="upper left")
        # # ax[i].set_ylabel(f"$q = {qdim}$\n", fontsize = headsize, labelpad = 5)
        # ax[i].text(0, 120, f"q = {qdim}", fontsize = fontsize, weight = 550)
        # ax[i].set_xticks(Ls, Ls)
        # ax[i].set_yticks([1,5,10,50,100], [1,5,10,50,100])
        ax[i].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
        ax[i].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
        ax[i].tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
        ax[i].tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

        ax[i].xaxis.set_minor_locator(AutoMinorLocator(10))
        ax[i].yaxis.set_minor_locator(AutoMinorLocator(10))
        # ax[i].set_yscale('log')
        # ax[i].set_xscale('log')
    # ax[0].set_title(f"$S_A\;(p; |A| = L/2, L = {Ls[-1]})$\n", fontsize = headsize, pad = 5)
    fig.supylabel(f"$S_A\;(p; |A| = L/2, L = {Ls[-1]})$\n", fontsize = headsize, x = -0.05)
    ax[-1].set_xlabel("\nt", fontsize = headsize, labelpad = 5)
    # fig.savefig("Final_LCFD_EG_d235.png", dpi = 300, bbox_inches = "tight")
    plt.show()

def final_EPT(PCutoff_EPT = 1):
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 20
    
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    log_shift_const = np.array([-0.5, 0, -1.65, -2.20, -2.20, -2.5])

    nplots = 2

    fig, ax = plt.subplots(nplots,1, figsize = (10, 4 * nplots), sharex = True, gridspec_kw = {'wspace':1, 'hspace':0.02}, constrained_layout = True)
    for nqdim, qdim in enumerate(qdims[:nplots]):
        
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[nqdim]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls']
        Ps = data_dict['Ps']
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        avg_renyi= np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)
        print(avg_renyi.shape)

        # Ps_low = Ps[:index_Pc]
        # Ps_high = Ps[index_Pc + 1:]
        # cmap_low = plt.get_cmap('Blues')
        # cmap_high = plt.get_cmap('Reds')
        # colors_low = cmap_low(np.linspace(0.2,0.9,Ps_low.shape[0]))
        # colors_high = cmap_high(np.linspace(0.2,0.9,Ps_high.shape[0])[::-1])

        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        Ps_low = Ps[:index_Pc]
        Ps_high = Ps[index_Pc + 1:index_Ps_max]
        
        cmap_low = plt.get_cmap('Blues')
        cmap_high = plt.get_cmap('Reds')
        colors_low_shape = np.sum([1 for P in Ps_low if np.isclose(np.round(P/0.04,0), (P/0.04))])
        colors_high_shape = np.sum([1 for P in Ps_high if np.isclose(np.round(P/0.04,0), (P/0.04))])
        colors_low = cmap_low(np.linspace(0.2,0.9,colors_low_shape))
        colors_high = cmap_high(np.linspace(0.2,0.9,colors_high_shape)[::-1])


    # Ps = np.fromiter(it.filterfalse(lambda x: x > PCutoff_EPT, data_dict['Ps']), dtype = np.float32)

    # Ls = data_dict['Ls']
    # for nP, P in enumerate(Ps):
    #     ax[0,1].set_xscale("log")
    #     ax[0,1].set_yscale("log")
    #     ax[0,1].plot(Ls, Sa_steady_avg[:, nP], label = f"p = {P:.2f}")
    #     ax[0,1].scatter(Ls, Sa_steady_avg[:, nP])    
    #     # ax[0,1].legend(fontsize = fontsize)
    #     ax[0,1].set_xlabel("L", fontsize = headsize)
    #     ax[0,1].set_ylabel(f"$S_A\;(p; |A| = L/2)$ | $d = {data_dict['qdim']}$", fontsize = headsize)
    #     # ax[0,1].set_title(f"EPT", fontsize = headsize)
    #     ax[0,1].set_xticks(Ls, Ls)
    #     ax[0,1].set_yticks([1,5,10,50,100], [1,5,10,50,100])
    #     ax[0,1].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4)
    #     ax[0,1].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True)
    

        [x.set_linewidth(linewidth) for x in ax[nqdim].spines.values()]
        ax[nqdim].set_prop_cycle(color=colors_low)
        for nP, P in enumerate(Ps_low):
            P_filter = P / 0.04
            if np.isclose(np.round(P_filter,0), P_filter):
                ax[nqdim].plot(Ls, avg_renyi[:, nP], linewidth = linewidth, label = f"{P:0.2f}")
                ax[nqdim].scatter(Ls, avg_renyi[:, nP], s = scatter_s)    

        ax[nqdim].set_prop_cycle(color=colors_high)
        for nP, P in enumerate(Ps_high):
            P_filter = P / 0.04
            if np.isclose(np.round(P_filter,0), P_filter):
                ax[nqdim].plot(Ls, avg_renyi[:, nP + 1 + Ps_low.shape[0]], linewidth = linewidth, label = f"{P:0.2f}")
                ax[nqdim].scatter(Ls, avg_renyi[:, nP+ 1 + Ps_low.shape[0]],  s = scatter_s)    

        
        ax[nqdim].plot(Ls, avg_renyi[:, Ps_low.shape[0]], "k", linewidth = linewidth, label = r"$p_c \approx $" + f"{Pc}")
        ax[nqdim].scatter(Ls, avg_renyi[:, Ps_low.shape[0]], color = "black",  s = scatter_s)    

        # plotting constants
        const_index = 4
        ax[nqdim].plot(Ls[const_index:], Ls[const_index:] * np.exp(-0.5), 'dimgrey', linestyle = "--", linewidth = linewidth, label = f"$\propto$L")
        ax[nqdim].plot(Ls[const_index:], np.log(Ls[const_index:]) + log_shift_const[nqdim], 'silver', linestyle = "--", linewidth = linewidth, label = "log(L)")
        
        ax[nqdim].set_xscale("log")
        ax[nqdim].set_yscale("log")
        ax[nqdim].legend(fontsize = fontsize , ncol = 2, bbox_to_anchor=(1.04, 1), loc="upper left")
        ax[-1].set_xlabel("\nL", fontsize = headsize, labelpad = 5)
        # ax[nqdim].set_ylabel(f"$q = {qdim}$", fontsize = headsize, labelpad = 5)
        ax[nqdim].text(4, 100, f"q = {qdim}", fontsize = fontsize)
        ax[nqdim].set_xticks(Ls,[f'$2^{i}$' for i in range(int(np.log2(Ls[0])), int(np.log2(Ls[-1])) + 1)] )
        
        # plt.xticks(ticks, [f'$2^{i}$' for i in range(Ls)])
        # ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax[nqdim].set_yticks([1,5,10,50,100], [1,5,10,50,100])
        ax[nqdim].tick_params(axis='x', which = "both", labelsize=fontsize, direction= "in", size = 4)
        ax[nqdim].tick_params(axis='y', which = "both", labelsize=fontsize, direction= "in", size = 4, right = True)
        ax[nqdim].xaxis.set_minor_locator(AutoMinorLocator(10))
        ax[nqdim].tick_params(which='major', axis = "both", width = 2, length =  5, pad = 5)
        ax[nqdim].tick_params(which='minor', axis = "both", width = 0.5, length =  5)

        # qdim label 
    # ax[0].set_title(f"$S_A\;(p; |A| = L/2)$", fontsize = headsize, pad = 15)
    fig.text(-0.05, 0.5, r"$S_A\;(p;\ |A| = L/2)$", fontsize=headsize, va='center', rotation='vertical')

    # fig.savefig("LCFD_EPT.pdf")
    fig.savefig("Final_EPT_d23_type1.pdf", bbox_inches='tight')
    # fig.savefig("Final_EPT_d23_type2.png", dpi = 300, bbox_inches='tight')
    # plt.show()

def final_EProfile():
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 20
    
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])

    nplots = 1

    fig, ax = plt.subplots(nplots,1, figsize = (10, 4 * nplots), sharex = True, gridspec_kw = {'wspace':1, 'hspace':0.02}, constrained_layout = True)
    for nqdim, qdim in enumerate(qdims[:nplots]):
        
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[nqdim]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls']
        Ps = data_dict['Ps']
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        avg_renyi= np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)
        renyi_prof = data_dict['renyi_prof']

        # Ps_low = Ps[:index_Pc]
        # Ps_high = Ps[index_Pc + 1:]
        # cmap_low = plt.get_cmap('Blues')
        # cmap_high = plt.get_cmap('Reds')
        # colors_low = cmap_low(np.linspace(0.2,0.9,Ps_low.shape[0]))
        # colors_high = cmap_high(np.linspace(0.2,0.9,Ps_high.shape[0])[::-1])

        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        Ps_low = Ps[:index_Pc]
        Ps_high = Ps[index_Pc + 1:index_Ps_max]
        
        cmap_low = plt.get_cmap('Blues')
        cmap_high = plt.get_cmap('Reds')
        colors_low_shape = np.sum([1 for P in Ps_low if np.isclose(np.round(P/0.04,0), (P/0.04))])
        colors_high_shape = np.sum([1 for P in Ps_high if np.isclose(np.round(P/0.04,0), (P/0.04))])
        colors_low = cmap_low(np.linspace(0.2,0.9,colors_low_shape))
        colors_high = cmap_high(np.linspace(0.2,0.9,colors_high_shape)[::-1])

    # index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
    # Sa_Pc = data_dict['renyi'][:, index_Pc]
    # Ls = data_dict['Ls']
    # Ts = range(data_dict['T'])
    # print(f"{index_Pc = }, {data_dict['Ps'][index_Pc] = }")
    
    # ax[1,1].set_xscale("log")
    # # ax[1,1].set_yscale("log")
    # ax[1,1].plot(Ts, np.log2(Ts), ":k")
    # for nL, L in enumerate(Ls):
    #     ax[1,1].scatter(Ts, Sa_Pc[nL], s = 1)

    # # renyi profile
    # Ls = data_dict['Ls']
    # Ps = data_dict['Ps']
    # renyi_prof = data_dict['renyi_prof']

    # gs = ax[2, 1].get_gridspec()
    # for axs in ax[2,:]:
    #     axs.remove()
    # ax_prof = fig.add_subplot(gs[2, :])

    # for nP, P in enumerate(Ps):
    #     ax_prof.plot(range(Ls[-1] - 1), renyi_prof[-1][nP])
    #     # ax_prof.scatter(range(Ls[-1] - 1), renyi_prof[-1][nP])
    # ax_prof.set_yscale('log')
    # # plt.savefig(f'qdim{data_dict["qdim"]}_obs.png')
    # plt.show()


    # Ps = np.fromiter(it.filterfalse(lambda x: x > PCutoff_EPT, data_dict['Ps']), dtype = np.float32)

    # Ls = data_dict['Ls']
    # for nP, P in enumerate(Ps):
    #     ax[0,1].set_xscale("log")
    #     ax[0,1].set_yscale("log")
    #     ax[0,1].plot(Ls, Sa_steady_avg[:, nP], label = f"p = {P:.2f}")
    #     ax[0,1].scatter(Ls, Sa_steady_avg[:, nP])    
    #     # ax[0,1].legend(fontsize = fontsize)
    #     ax[0,1].set_xlabel("L", fontsize = headsize)
    #     ax[0,1].set_ylabel(f"$S_A\;(p; |A| = L/2)$ | $d = {data_dict['qdim']}$", fontsize = headsize)
    #     # ax[0,1].set_title(f"EPT", fontsize = headsize)
    #     ax[0,1].set_xticks(Ls, Ls)
    #     ax[0,1].set_yticks([1,5,10,50,100], [1,5,10,50,100])
    #     ax[0,1].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4)
    #     ax[0,1].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True)
    

        [x.set_linewidth(linewidth) for x in ax.spines.values()]
        ax.set_prop_cycle(color=colors_low)
        for nP, P in enumerate(Ps_low):
            P_filter = P / 0.04
            if np.isclose(np.round(P_filter,0), P_filter):
                ax.plot(range(Ls[-1] - 1), renyi_prof[-1][nP], linewidth = linewidth, label = f"{P:0.2f}")
                # ax.scatter(range(Ls[-1] - 1), renyi_prof[-1][nP], s = scatter_s)    

        ax.set_prop_cycle(color=colors_high)
        for nP, P in enumerate(Ps_high):
            P_filter = P / 0.04
            if np.isclose(np.round(P_filter,0), P_filter):
                ax.plot(range(Ls[-1] - 1), renyi_prof[-1][nP + 1 + Ps_low.shape[0]], linewidth = linewidth, label = f"{P:0.2f}")
                # ax.scatter(range(Ls[-1] - 1), renyi_prof[-1][nP+ 1 + Ps_low.shape[0]],  s = scatter_s)    

        
        ax.plot(range(Ls[-1] - 1), renyi_prof[-1][Ps_low.shape[0]], "k", linewidth = linewidth, label = r"$p_c \approx $" + f"{Pc}")
        # ax.scatter(range(Ls[-1] - 1), renyi_prof[-1][Ps_low.shape[0]], color = "black",  s = scatter_s)    
        
        # ax.set_xscale("log")
        ax.set_yscale("log")
        ax.legend(fontsize = fontsize , ncol = 2, bbox_to_anchor=(1.04, 1), loc="upper left")
        ax.set_xlabel(r"$\ell$", fontsize = headsize, labelpad = 5)
        # ax.set_ylabel(f"$q = {qdim}$", fontsize = headsize, labelpad = 5)
        ax.text(4, 100, f"q = {qdim}", fontsize = fontsize)
        
        # plt.xticks(ticks, [f'$2^{i}$' for i in range(Ls)])
        # ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        # ax.set_xticks(Ls,[f'$2^{i}$' for i in range(int(np.log2(Ls[0])), int(np.log2(Ls[-1])) + 1)] )
        ax.set_yticks([1,5,10,50,100], [1,5,10,50,100])
        ax.tick_params(axis='x', which = "both", labelsize=fontsize, direction= "in", size = 4)
        ax.tick_params(axis='y', which = "both", labelsize=fontsize, direction= "in", size = 4, right = True)
        ax.xaxis.set_minor_locator(AutoMinorLocator(10))
        ax.tick_params(which='major', axis = "both", width = 2, length =  5, pad = 5)
        ax.tick_params(which='minor', axis = "both", width = 0.5, length =  5)

        # qdim label 
    # ax[0].set_title(f"$S_A\;(p; |A| = L/2)$", fontsize = headsize, pad = 15)
    fig.text(-0.05, 0.6, r"$S_A\;(p;\ |A| = L/2)$", fontsize=headsize, va='center', rotation='vertical')

    # fig.savefig("LCFD_EPT.pdf")
    # fig.savefig("Final_EPT_d23_type1.pdf", bbox_inches='tight')
    fig.savefig("PPT_EProfile_d2_type2.png", dpi = 300, bbox_inches='tight')
    # plt.show()
    
def final_MI():
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 20

    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])

    nplots = 6
    fig, ax = plt.subplots(nplots, 1, figsize = (8, 2 * nplots), sharex = True, sharey = True, gridspec_kw = {'wspace':0, 'hspace':0.01}, constrained_layout = True)
    
    for i, qdim in enumerate(qdims[:nplots]):

        nr = i%nplots
        nc = i//nplots
        # qdim = qdims[i]
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[i]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls']
        Ps = data_dict['Ps']
        L32 = np.where(Ls == 32)[0][-1]
        mutual_inf = data_dict["mutual_inf"][L32:]
        
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        cmap = plt.get_cmap(cmaps[i])
        colors = cmap(np.linspace(0.2,0.9,8))

        # [x.set_linewidth(linewidth) for x in ax[nr, nc].spines.values()]
        # ax[nr, nc].set_prop_cycle(color=colors)

        # for nL, L in enumerate(Ls[L32:]):
        #     ax[nr, nc].plot(Ps, mutual_inf[nL], label = f"L = {L}", linewidth = linewidth)
        #     ax[nr, nc].scatter(Ps, mutual_inf[nL] , marker='o', s = scatter_s)
        #     ax[nr, nc].legend(fontsize = fontsize)

        #     # ax[nr, nc].set_ylabel("\n$I_{AB}\;|\;$" + f"d = {qdim}\n", fontsize = headsize+3)
        #     ax[nr, nc].set_xlim(0,0.8)
        #     ax[nr, nc].set_ylim(-0.003,0.045)
        #     ax[nr, nc].set_yticks(np.arange(0, 0.041, 0.02))
        #     ax[nr, nc].grid(True, which='major', linewidth = linewidth/10, linestyle = "--")

        #     ax[nr, nc].tick_params(axis='x', labelsize=headsize, which="both", size = 4, tickdir = "in")
        #     ax[nr, nc].tick_params(axis='y', labelsize=headsize, which="both", size = 4, tickdir = "in")
        #     ax[nr, nc].tick_params(which='major', width = 2, length =  5, pad = 5)
        #     ax[nr, nc].tick_params(which='minor', axis = "both", width = 0.5, length =  5)

        #     ax[nr, nc].text(0.025, 0.0455 , f"q = {qdim}", fontsize = fontsize)

        #     # ax.tick_params(which='minor', length=4, color='r')
        #     ax[nr, nc].xaxis.set_minor_locator(AutoMinorLocator(10))
        #     ax[nr, nc].yaxis.set_minor_locator(AutoMinorLocator(10))
        #     ax[nr, nc].set_ylim(-0.002, 0.05)
        # ax[nr, nc].axvline(Ps[np.argmax(mutual_inf[nL])], linestyle=':', linewidth=linewidth, color = "black")
        # # ax[-1,0].set_xlabel("\n$p$\n", fontsize = headsize)

        [x.set_linewidth(linewidth) for x in ax[i].spines.values()]
        ax[i].set_prop_cycle(color=colors)

        for nL, L in enumerate(Ls[L32:]):
            ax[i].plot(Ps, mutual_inf[nL], label = f"L = {L}", linewidth = linewidth)
            ax[i].scatter(Ps, mutual_inf[nL] , marker='o', s = scatter_s)
            ax[i].legend(fontsize = fontsize)

            ax[i].set_xlim(0,0.8)
            ax[i].set_ylim(-0.003,0.045)
            ax[i].set_yticks(np.arange(0, 0.041, 0.02))
            ax[i].grid(True, which='major', linewidth = linewidth/10, linestyle = "--")

            ax[i].tick_params(axis='x', labelsize=headsize, which="both", size = 4, tickdir = "in")
            ax[i].tick_params(axis='y', labelsize=headsize, which="both", size = 4, tickdir = "in")
            ax[i].tick_params(which='major', width = 2, length =  5, pad = 5)
            ax[i].tick_params(which='minor', axis = "both", width = 0.5, length =  5)

            ax[i].text(0.025, 0.04 , f"q = {qdim}", fontsize = fontsize)
            # ax[i].set_ylabel(f"q = {qdim}", fontsize = headsize, labelpad = 25)

            # ax[i].tick_params(which='minor', length=4, color='r')
            ax[i].xaxis.set_minor_locator(AutoMinorLocator(10))
            ax[i].yaxis.set_minor_locator(AutoMinorLocator(10))
            ax[i].set_ylim(-0.002, 0.05)
        ax[i].axvline(Ps[np.argmax(mutual_inf[nL])], linestyle=':', linewidth=linewidth, color = "black")
        pc_offset = 0.015 if qdim != 2 else 0.035
        ax[i].text(Ps[np.argmax(mutual_inf[nL])] + pc_offset, 0.04 , r"$p_c \approx$"+f"${Pc}$", fontsize = fontsize)
        
    # ax[0].set_title("\n$I_{AB}$\n", fontsize = headsize)
    # fig.text(-0.05, 0.5, r"$I_{AB}$", fontsize=headsize, va='center', rotation='vertical')
    fig.supylabel(r"$I_{AB}$", fontsize=headsize, x = -0.05, y = 0.6)

    ax[-1].set_xlabel("\n$p$\n", fontsize = headsize)
    # fig.savefig("Final_LCFD_MI.png", dpi = 300, bbox_inches = 'tight')
    # fig.savefig("Final_MI_d23.png", dpi = 300, bbox_inches='tight')
    fig.savefig("Final_LCFD_MI.pdf", bbox_inches='tight')
    # plt.show()

def final_Slog():
    fontsize = 14
    headsize = 16
    linewidth = 2

    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    slopes = np.array([1.25, 0.93, 0.73, 0.79, 0.8, 0.8])
    intercept = np.array([0.5,0.5,0.5,0.4,0.4,0.4])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 6

    fig, ax = plt.subplots(nplots,1, figsize = (10, 4 * nplots), sharex = True, gridspec_kw = {'wspace':1, 'hspace':0.02}, constrained_layout = True)
    for i, qdim in enumerate(qdims[:nplots]):
        
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[i]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls']
        Ps = data_dict['Ps']
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        Tmax = data_dict['T'] # 200
        T = range(Tmax)
        Sa = data_dict['renyi']
        Sa = Sa[:, :, :Tmax]
        
        Ps_low = Ps[:index_Pc]
        Ps_high = Ps[index_Pc + 1:index_Ps_max]

        cmap = plt.get_cmap(cmaps[i])
        colors = cmap(np.linspace(0.2,0.9,8))
        
        [x.set_linewidth(linewidth) for x in ax[i].spines.values()]
        # ax[i].set_prop_cycle(color=colors_low)
        # for nP, P in enumerate(Ps_low):
        #     P_filter = P / 0.04
        #     if np.isclose(np.round(P_filter,0), P_filter):
        #         ax[i].plot(T, Sa[nP], linewidth = linewidth, label = f"{P:0.2f}")
        #     # ax[0].scatter(T, Sa[nP])    

        # ax[i].set_prop_cycle(color=colors_high)
        # for nP, P in enumerate(Ps_high):
        #     P_filter = P / 0.04
        #     if np.isclose(np.round(P_filter,0), P_filter):
        #         ax[i].plot(T, Sa[nP + 1 + Ps_low.shape[0]], linewidth = linewidth, label = f"{P:0.2f}")
        #     # ax[i].scatter(Ts, avg_renyi[nP+ 1 + Ps_low.shape[0]])    
        ax[i].set_prop_cycle(color=colors)
        for nL, L in enumerate(Ls):
            ax[i].plot(T, Sa[nL, Ps_low.shape[0]], linewidth = linewidth, label = f"L = {L}")
        ax[i].plot(T, slopes[i]*np.log(T) + intercept[i], linewidth = linewidth, label = "$a_{p_c}\:\mathrm{log(T)} + b_{p_c}$", linestyle = ":")

        ax[i].text(22, 8, r"$p_c \approx $ "+ f"{Pc}", fontsize = headsize)

        ax[i].legend(fontsize = fontsize , ncol = 2, loc="upper left") # bbox_to_anchor=(1.04, 1),
        ax[i].set_ylabel(f"$q = {qdim}$\n", fontsize = headsize, labelpad = 5)
        # ax[i].set_xticks(Ls, Ls)
        # ax[i].set_yticks([1,5,10,50,100], [1,5,10,50,100])
        ax[i].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
        ax[i].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
        ax[i].tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
        ax[i].tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

        ax[i].xaxis.set_minor_locator(AutoMinorLocator(10))
        ax[i].yaxis.set_minor_locator(AutoMinorLocator(10))
        # ax[i].set_yscale('log')
        ax[i].set_ylim(0,9)
        # ax[i].set_xlim(0,10e3)
        ax[i].set_xscale('log')
    # ax[0].set_title(f"$S_A\;(p_c; |A| = L/2)$\n", fontsize = headsize, pad = 5)
    ax[-1].set_xlabel("\nt", fontsize = headsize, labelpad = 5)
    fig.supylabel(f"$S_A\;(p_c; |A| = L/2)$\n", fontsize = headsize, x = -0.05, y = 0.52)
    # fig.savefig("Final_LCFD_Slog_d2.png", dpi = 300, bbox_inches = 'tight')
    fig.savefig("Final_LCFD_Slog.pdf", bbox_inches = 'tight')
    # plt.show()

def final_SLP():
    
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 5
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    slopes = np.array([1.25, 0.93, 0.73, 0.79, 0.8, 0.8])
    intercept = np.array([0.5,0.5,0.5,0.4,0.4,0.4])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 1

    fig, ax = plt.subplots(nplots,1, figsize = (8, 3.5 * nplots), sharex = True, gridspec_kw = {'wspace':1, 'hspace':0.02}, constrained_layout = True)
    for i, qdim in enumerate(qdims[:nplots]):
        
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[i]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls']
        Ps = data_dict['Ps']
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        avg_renyi= np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)
        cmap = plt.get_cmap(cmaps[i])
        colors = cmap(np.linspace(0.2,0.9,8))
        
        [x.set_linewidth(linewidth) for x in ax[i].spines.values()]
        ax[i].grid(which='major', color='black', linestyle=':', alpha = 0.2)  # Major grid
        ax[i].grid(which='minor', color='gray', linestyle=':', alpha = 0.2)  # Minor grid


        ax[i].set_prop_cycle(color=colors)
        for nL, L in enumerate(Ls):
            ax[i].plot(Ps, avg_renyi[nL, :]/L, linewidth = linewidth, label = f"L = {L}")
            ax[i].scatter(Ps, avg_renyi[nL, :]/L, s = scatter_s)
        ax[i].axvline(Pcs[i], linestyle=':', linewidth=linewidth, color = "black")
        ax[i].text(Pcs[i] - 0.025, 0.3, r"$p_c \approx $ "+ f"{Pc}", fontsize = fontsize, rotation = "vertical")

        ax[i].legend(fontsize = fontsize , ncol = 2, loc="upper right")#bbox_to_anchor=(1.04, 1))
        # ax[i].set_ylabel(f"$q = {qdim}$\n", fontsize = headsize, labelpad = 5)
        ax[i].text(0, 0.04, f"q = {qdim}", fontsize = fontsize, weight = 550)

        # ax[i].set_xticks(Ls, Ls)
        # ax[i].set_yticks([1,5,10,50,100], [1,5,10,50,100])
        # ax[i].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
        # ax[i].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
        # ax[i].tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
        # ax[i].tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

        ax[i].tick_params(axis='x', labelsize=headsize, which="both", size = 4, tickdir = "in")
        ax[i].tick_params(axis='y', labelsize=headsize, which="both", size = 4, tickdir = "in")
        ax[i].tick_params(which='major', width = 2, length =  5, pad = 5)
        ax[i].tick_params(which='minor', axis = "both", width = 0.5, length =  5)

        ax[i].xaxis.set_minor_locator(AutoMinorLocator(10))
        ax[i].yaxis.set_minor_locator(AutoMinorLocator(10))
        # ax[i].set_xscale('log')
        # ax[i].set_yscale('log')
        # ax[i].set_ylim(0,9)
        # ax[i].set_xlim(0,10e3)
    # ax[0].set_title(f"$S_A/L\;(p; |A| = L/2)$\n", fontsize = headsize, pad = 5)
    ax[-1].set_xlabel("\np", fontsize = headsize, labelpad = 5)
    fig.supylabel(f"$S_A\;(p; |A| = L/2)\;/\;L$", fontsize=headsize, x = -0.05, y = 0.6)
    # fig.savefig("Final_LCFD_SLP_d23.png", dpi = 300, bbox_inches='tight')
    fig.savefig("Final_LCFD_SLP_d2.pdf", bbox_inches='tight')
    # plt.show()

def final_SLP_collapse(nu, gamma):
    
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 5
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    slopes = np.array([1.25, 0.93, 0.73, 0.79, 0.8, 0.8])
    intercept = np.array([0.5,0.5,0.5,0.4,0.4,0.4])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 1
    fig, ax = plt.subplots(nplots,1, figsize = (20, 12 * nplots), sharex = True, gridspec_kw = {'wspace':1, 'hspace':0.02}, constrained_layout = True)
    for i, qdim in enumerate(qdims[:nplots]):
        
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[i]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls'][2:]
        Ps = data_dict['Ps']
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        avg_renyi= np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)
        cmap = plt.get_cmap(cmaps[i])
        colors = cmap(np.linspace(0.2,0.9,8))
        
        [x.set_linewidth(linewidth) for x in ax.spines.values()]
        ax.grid(which='major', color='black', linestyle=':', alpha = 0.2)  # Major grid
        ax.grid(which='minor', color='gray', linestyle=':', alpha = 0.2)  # Minor grid


        ax.set_prop_cycle(color=colors)
        for nL, L in enumerate(Ls):
            ax.plot((Ps - Pc)*(L**(1/nu)), avg_renyi[nL, :]/(L**gamma), linewidth = linewidth, label = f"L = {L}")
            ax.scatter((Ps - Pc)*(L**(1/nu)), avg_renyi[nL, :]/(L**gamma), s = scatter_s*10)
        ax.axvline(0, linestyle=':', linewidth=linewidth, color = "black")

        ax.legend(fontsize = fontsize , ncol = 2, loc="upper right")#bbox_to_anchor=(1.04, 1))
        # ax.set_ylabel(f"$q = {qdim}$\n", fontsize = headsize, labelpad = 5)
        ax.text(0, 0.05, f"{nu}", fontsize = fontsize, weight = 550)

        # ax.set_xticks(Ls, Ls)
        # ax.set_yticks([1,5,10,50,100], [1,5,10,50,100])
        ax.tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
        ax.tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
        ax.tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
        ax.tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

        ax.xaxis.set_minor_locator(AutoMinorLocator(10))
        ax.yaxis.set_minor_locator(AutoMinorLocator(10))
        # ax.set_xscale('log')
        # ax.set_ylim(0,9)
        ax.set_yscale('log')
        # ax.set_xlim(Pc - 5, Pc + 5)
    # ax.set_xlabel(f"{nu:.02f} {gamma:.02f}\n", fontsize = headsize)
    ax.set_xlabel("\np", fontsize = headsize, labelpad = 5)
    # fig.supylabel(f"$S_A/L\;(p; |A| = L/2)$", fontsize=headsize, x = -0.05)
    # fig.savefig("Final_LCFD_SLP_d23.png", dpi = 300, bbox_inches='tight')
    plt.show()

def final_Pc():
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 10
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    slopes = np.array([1.25, 0.93, 0.73, 0.79, 0.8, 0.8])
    intercept = np.array([0.5,0.5,0.5,0.4,0.4,0.4])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 6

    fig, ax = plt.subplots(1, 1, figsize = (8, 6), constrained_layout = True)
    ax.scatter(qdims, Pcs, s = scatter_s, color = "k")
    ax.set_ylim(0,0.8)

    [x.set_linewidth(linewidth) for x in ax.spines.values()]

    ax.grid(which='major', color='black', linestyle=':', alpha = 0.2)  # Major grid
    ax.grid(which='minor', color='gray', linestyle=':', alpha = 0.2)  # Minor grid

    ax.tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
    ax.tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
    ax.tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
    ax.tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

    ax.xaxis.set_minor_locator(AutoMinorLocator(10))
    ax.yaxis.set_minor_locator(AutoMinorLocator(10))
    ax.set_ylabel(f"$p_c$\n", fontsize = headsize, labelpad = 5)
    ax.set_xlabel("\nq", fontsize = headsize, labelpad = 5)
    ax.set_xticks(qdims, qdims)

    ax.axhline(0.5, linestyle=':', linewidth=linewidth, color = "black")
    fig.savefig("Final_LCFD_PcQ.pdf")
    plt.show()

def final_MI_collapse():
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 20
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 6

    nu = 4/3
    # nu = 1.13
    nplots = 3

    fig, ax = plt.subplots(nplots,2, figsize = (10, 3 * nplots), sharex = True, sharey=True, gridspec_kw = {'wspace':0.02, 'hspace':0.02}, constrained_layout = True)

    for nqdim, qdim in enumerate(qdims):
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[nqdim]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls'][data_dict['Ls']>16]
        Ps = data_dict['Ps']
        mutual_inf = data_dict["mutual_inf"][-Ls.shape[0]:]
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        
        cmap = plt.get_cmap(cmaps[nqdim])
        colors = cmap(np.linspace(0.2,0.9,Ls.shape[0]))
        
        [x.set_linewidth(linewidth) for x in ax[nqdim%nplots, nqdim//nplots].spines.values()]
        ax[nqdim%nplots, nqdim//nplots].grid(which='major', color='black', linestyle=':', alpha = 0.2)  # Major grid
        ax[nqdim%nplots, nqdim//nplots].grid(which='minor', color='gray', linestyle=':', alpha = 0.2)  # Minor grid
        ax[nqdim%nplots, nqdim//nplots].set_prop_cycle(color=colors)

        P_offset = 10
        Ps = Ps[index_Pc-P_offset:index_Pc+P_offset + 1]
        for nL, L in enumerate(Ls):         # iterate over sys. dim.
            ax[nqdim%nplots, nqdim//nplots].scatter((Ps - Pc) * (L ** (1/nu)), mutual_inf[nL, index_Pc-P_offset:index_Pc+P_offset + 1], marker = ".", s = scatter_s, label = f"L = {L}")
            # ax[nqdim%nplots, nqdim//nplots].scatter((Ps - Pc) * (L ** (1/nu)), mutual_inf[nL], marker = ".", s = scatter_s, label = f"L = {L}")
        # ax[Nnu//5, Nnu%5].plot(Ps, datafile[nL], label = f"L = {L}")
        ax[nqdim%nplots, nqdim//nplots].legend()
        
        # ax[-1].set_xlabel("\n$p$\n", fontsize = headsize+3)
        # ax[Nnu//5, Nnu%5].xaxis.set_minor_locator(AutoMinorLocator(10))
        # ax[Nnu//5, Nnu%5].text(0.15, 0.90, f"$ν= {nu:.3f}$",
        #         horizontalalignment='center',
        #         verticalalignment='center',
        #         transform = ax[Nnu//5, Nnu%5].transAxes, 
        #         fontsize=18)
        # ax[Nnu//5, Nnu%5].set_yticks(np.arange(0, 0.041, 0.01))
        # # ax[Nnu//5, Nnu%5].set_xlim(-3, 3)
        # ax[Nnu//5, Nnu%5].grid(True, which='major', linewidth = 0.3, linestyle = "--")
        # ax[nqdim%nplots, nqdim//nplots].tick_params(axis='x', labelsize=headsize, which="both", size = 4, tickdir = "in")
        # ax[nqdim%nplots, nqdim//nplots].tick_params(axis='y', labelsize=headsize, which="both", size = 4, tickdir = "in")

        ax[nqdim%nplots, nqdim//nplots].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
        ax[nqdim%nplots, nqdim//nplots].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
        ax[nqdim%nplots, nqdim//nplots].tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
        ax[nqdim%nplots, nqdim//nplots].tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

        ax[nqdim%nplots, nqdim//nplots].xaxis.set_minor_locator(AutoMinorLocator(10))
        ax[nqdim%nplots, nqdim//nplots].yaxis.set_minor_locator(AutoMinorLocator(10))

        ax[nqdim%nplots, nqdim//nplots].legend(fontsize = fontsize , ncol = 1, loc="upper right")#bbox_to_anchor=(1.04, 1))
        ax[nqdim%nplots, nqdim//nplots].text(-9.5, 0.04 , f"q = {qdim}", fontsize = fontsize)

    # fig.suptitle(r"$I_AB\;(p; |A| = L/2)$", fontsize = headsize)
    fig.supxlabel(f"\n\t\t"+r'$(p - p_c) L ^{1/\nu}$', ha='center', fontsize = headsize)
    fig.supylabel(f"\t\t"+r'$I_{AB}$' + f"\n", va='center', fontsize = headsize)
    # fig.savefig(f"LCFD_MICritExp.pdf")
    # fig.savefig(f"Final_LCFD_MICritExp.png")
    fig.savefig(f"Final_LCFD_MICritExp.pdf")
    # plt.show()

def final_S_collapse():
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 20
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 6

    nu = 4/3
    # nu = 1.13 #4/3
    nplots = 3

    fig, ax = plt.subplots(nplots,2, figsize = (10, 3.5 * nplots), sharex = True, sharey=True, gridspec_kw = {'wspace':0.02, 'hspace':0.02}, constrained_layout = True)

    for nqdim, qdim in enumerate(qdims):
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[nqdim]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls'][data_dict['Ls']>=16]
        Ps = data_dict['Ps']
        avg_renyi= np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)[-Ls.shape[0]:]
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        
        cmap = plt.get_cmap(cmaps[nqdim])
        colors = cmap(np.linspace(0.2,0.9,Ls.shape[0]))
        
        [x.set_linewidth(linewidth) for x in ax[nqdim%nplots, nqdim//nplots].spines.values()]
        ax[nqdim%nplots, nqdim//nplots].grid(which='major', color='black', linestyle=':', alpha = 0.2)  # Major grid
        ax[nqdim%nplots, nqdim//nplots].grid(which='minor', color='gray', linestyle=':', alpha = 0.2)  # Minor grid
        ax[nqdim%nplots, nqdim//nplots].set_prop_cycle(color=colors)

        P_offset = 10
        Ps = Ps[index_Pc-P_offset:index_Pc+P_offset + 1]
        for nL, L in enumerate(Ls):         # iterate over sys. dim.
            ax[nqdim%nplots, nqdim//nplots].scatter((Ps - Pc) * (L ** (1/nu)), np.abs(avg_renyi[nL, index_Pc-P_offset:index_Pc+P_offset + 1] - avg_renyi[nL,index_Pc]), marker = ".", s = scatter_s, label = f"L = {L}")
            ax[nqdim%nplots, nqdim//nplots].scatter((Ps - Pc) * (L ** (1/nu)), mutual_inf[nL, index_Pc-P_offset:index_Pc+P_offset + 1], marker = ".", s = scatter_s, label = f"L = {L}")

            # ax[nqdim%nplots, nqdim//nplots].scatter((Ps - Pc) * (L ** (1/nu)), np.abs(avg_renyi[nL] - avg_renyi[nL,index_Pc]), marker = ".", s = scatter_s, label = f"L = {L}")

        ax[nqdim%nplots, nqdim//nplots].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
        ax[nqdim%nplots, nqdim//nplots].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
        ax[nqdim%nplots, nqdim//nplots].tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
        ax[nqdim%nplots, nqdim//nplots].tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

        ax[nqdim%nplots, nqdim//nplots].xaxis.set_minor_locator(AutoMinorLocator(10))
        ax[nqdim%nplots, nqdim//nplots].yaxis.set_minor_locator(AutoMinorLocator(10))

        ax[nqdim%nplots, nqdim//nplots].legend(fontsize = fontsize , ncol = 1, loc="lower left")#bbox_to_anchor=(1.04, 1))
        ax[nqdim%nplots, nqdim//nplots].text(7.5, 55 , f"q = {qdim}", fontsize = fontsize)
        ax[nqdim%nplots, nqdim//nplots].set_yscale("log")

    # fig.suptitle(r"$I_AB\;(p; |A| = L/2)$", fontsize = headsize)
    fig.supxlabel(f"\n\t\t"+r'$(p - p_c) L ^{1/\nu}$', ha='center', fontsize = headsize)
    fig.supylabel(f"\t\t"+r'$|S_A (p; |A| = L/2, L) - S_A (p_c; |A| = L/2, L)|$' + f"\n", va='center', fontsize = headsize)
    # fig.savefig(f"LCFD_SCritExp.pdf")
    # fig.savefig(f"Final_LCFD_SCritExp.png")
    fig.savefig(f"Final_LCFD_SCritExp.pdf")
    # plt.show()

def final_SLD():

    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 20
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Ps = np.array([0])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 3

    fig, ax = plt.subplots(1, nplots, figsize = (9, 3.5), constrained_layout = True, sharey = True, gridspec_kw = {'wspace':0.01, 'hspace':0.02})
    Ls = np.array([128, 256])

    data2 = load_cliff_SLD_data_v2(2)
    data3 = load_cliff_SLD_data_v2(3)
    data5 = load_cliff_SLD_data_v2(5)

    handles, labels = [], []

    for nax, q, data, color in zip(range(nplots), [2, 3, 5, 2, 3, 5], [data2, data3, data5, data2, data3, data5], ['C0','C1','C2','C0','C1','C2']):
        [x.set_linewidth(linewidth) for x in ax[nax].spines.values()]
        ax[nax].grid(which='major', color='black', linestyle=':', alpha = 0.7)
        ax[nax].grid(which='minor', color='gray', linestyle=':', alpha = 0.4)

        ax[nax].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
        ax[nax].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
        ax[nax].tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
        ax[nax].tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

        ax[nax].xaxis.set_minor_locator(AutoMinorLocator(10))
        ax[nax].yaxis.set_minor_locator(AutoMinorLocator(10))

        # nL = 0 if nax <= 2 else 1
        # L = 128 if nax <= 2 else 256

        nL = 1
        L = 256
        dist = data['stab_len_dist'][nL]
        ln, = ax[nax].plot(range(L+1), dist, label=f"q = {q}", linewidth=linewidth + 1, color=color)
        
        # ax[nax].text(0.3, 0.5 , f"L = {L}", fontsize = headsize, weight= 'bold')

        # Only add each q once
        if f"q = {q}" not in labels:
            handles.append(ln)
            labels.append(f"q = {q}")

    # Shared x and y labels
    fig.supxlabel(r"$\ell$", ha='center', fontsize = headsize + 6, y = -0.13, x = 0.55)
    fig.supylabel(r"$D_{\mathcal{G}}(\ell)$", va='center', fontsize = headsize + 6, x = -0.06)

    # Shared legend

    fig.legend(handles, labels, fontsize=headsize, loc='upper right', bbox_to_anchor=(1, 1.15), ncol=3, frameon=True)

    # Save
    # fig.savefig("Final_SLD_d235_L256.pdf", bbox_inches='tight')
    fig.savefig("PPT_SLD_d235_L256.png", bbox_inches='tight')

def final_d23_compare():

    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 5
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    slopes = np.array([1.25, 0.93, 0.73, 0.79, 0.8, 0.8])
    intercept = np.array([0.5,0.5,0.5,0.4,0.4,0.4])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])

    # fig, ax = plt.subplots(nplots, 1, figsize = (8, 4 * nplots), sharex = True, sharey = True, gridspec_kw = {'wspace':0, 'hspace':0.01}, constrained_layout = True)
    fig, ax = plt.subplots(1, 2, figsize = (8, 4.75), sharey = True, gridspec_kw = {'wspace':0.01, 'hspace':0.1}, constrained_layout = True)
    plot_type = "EG"
    # plot_type = "EPT"
    # plot_type = "SLP"
    for ni in range(ax.shape[0]):

        [x.set_linewidth(linewidth) for x in ax[ni].spines.values()]

        if plot_type == "EG":
        # plots 1 and 2 are EG
            ni_prime = 3 if ni == 0 else 5
            data_dict = load_cliff_data_v2(ni_prime)
            Pc = Pcs[ni+1]

            qdim = data_dict['qdim']
            Ls = data_dict['Ls']
            Ps = data_dict['Ps']
            Tmax = 200 #data_dict['T']
            T = range(Tmax)
            Sa = data_dict['renyi'][-1]
            Sa = Sa[:, :Tmax]

            if qdim == 5:
                duplicate_prob = 22
                assert np.isclose(Ps[duplicate_prob], 0.4)
                Ps = np.delete(Ps, duplicate_prob, axis = 0)
                Sa = np.delete(Sa, duplicate_prob, axis = 0)

            index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
            index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included

            Ps_low = Ps[:index_Pc]
            Ps_high = Ps[index_Pc + 1:index_Ps_max]
            
            cmap_low = plt.get_cmap('Blues')
            cmap_high = plt.get_cmap('Reds')
            colors_low_shape = np.sum([1 for P in Ps_low if np.isclose(np.round(P/0.04,0), (P/0.04))])
            colors_high_shape = np.sum([1 for P in Ps_high if np.isclose(np.round(P/0.04,0), (P/0.04))])
            colors_low = cmap_low(np.linspace(0.2,0.9,colors_low_shape))
            colors_high = cmap_high(np.linspace(0.2,0.9,colors_high_shape)[::-1])
            
            [x.set_linewidth(linewidth) for x in ax[ni].spines.values()]
            ax[ni].set_prop_cycle(color=colors_low)
            for nP, P in enumerate(Ps_low):
                P_filter = P / 0.04
                if np.isclose(np.round(P_filter,0), P_filter):
                    ax[ni].plot(T, Sa[nP], linewidth = linewidth, label = f"{P:0.2f}")
                # ax[0].scatter(T, Sa[nP])    

            ax[ni].set_prop_cycle(color=colors_high)
            for nP, P in enumerate(Ps_high):
                P_filter = P / 0.04
                if np.isclose(np.round(P_filter,0), P_filter):
                    ax[ni].plot(T, Sa[nP + 1 + Ps_low.shape[0]], linewidth = linewidth, label = f"{P:0.2f}")
                # ax.scatter(Ts, avg_renyi[nP+ 1 + Ps_low.shape[0]])    

            ax[ni].plot(T, Sa[Ps_low.shape[0]], "k", linewidth = linewidth + 1, label = r"$p_c \approx $ "+ f"{Pc}")
            
            ax[ni].legend(
                fontsize=fontsize - 4,
                ncol= 4, #legend_ncol,
                loc='upper center',
                bbox_to_anchor=(0.5, 1.3),
                borderaxespad=0.,
                frameon=True,
                handlelength=0.65,  # shorten line length in legend
                handleheight=0.8,  # optional: adjust height
                # handler_map={plt.Line2D: HandlerLine2D(numpoints=1)}  # reduce points
            )

            # ax[ni].set_ylabel(f"$q = {qdim}$\n", fontsize = headsize, labelpad = 5)
            ax[ni].text(0, 120, f"q = {qdim}", fontsize = fontsize, weight = 550)
            # ax[ni].set_xticks(Ls, Ls)
            # ax[ni].set_yticks([1,5,10,50,100], [1,5,10,50,100])
            ax[ni].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
            ax[ni].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
            ax[ni].tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
            ax[ni].tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

            ax[ni].xaxis.set_minor_locator(AutoMinorLocator(10))
            ax[ni].yaxis.set_minor_locator(AutoMinorLocator(10))
            # ax[ni].set_yscale('log')
            # ax[ni].set_xscale('log')
            ax[ni].set_xlabel("t", fontsize = headsize, labelpad = 15)
            # fig.supylabel(r"$S_A\;(p;\ |A| = L/2)$", fontsize=headsize, x = -0.08, y = 0.48)
            fig.supylabel(f"$S_A\;(p; |A| = L/2, L = {Ls[-1]})$\n", fontsize = headsize, x = -0.08, y = 0.48)


        elif plot_type == "EPT":

        # plots 3 and 4 are EPT
            log_shift_const = np.array([-0.5, 0, -1.65, -2.40, -2.20, -2.5])

            ni_prime = 3 if ni == 0 else 5
            data_dict = load_cliff_data_v2(ni_prime)
            Pc = Pcs[ni+1]

            qdim = data_dict['qdim']
            Ls = data_dict['Ls']
            Ps = data_dict['Ps']
            avg_renyi= np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)

            if qdim == 5:
                duplicate_prob = 22
                assert np.isclose(Ps[duplicate_prob], 0.4)
                Ps = np.delete(Ps, duplicate_prob, axis = 0)
                avg_renyi = np.delete(avg_renyi, duplicate_prob, axis = 1)

            # Ps_low = Ps[:index_Pc]
            # Ps_high = Ps[index_Pc + 1:]
            # cmap_low = plt.get_cmap('Blues')
            # cmap_high = plt.get_cmap('Reds')
            # colors_low = cmap_low(np.linspace(0.2,0.9,Ps_low.shape[0]))
            # colors_high = cmap_high(np.linspace(0.2,0.9,Ps_high.shape[0])[::-1])

            index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
            index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
            Ps_low = Ps[:index_Pc]
            Ps_high = Ps[index_Pc + 1:index_Ps_max]
            
            cmap_low = plt.get_cmap('Blues')
            cmap_high = plt.get_cmap('Reds')
            colors_low_shape = np.sum([1 for P in Ps_low if np.isclose(np.round(P/0.04,0), (P/0.04))])
            colors_high_shape = np.sum([1 for P in Ps_high if np.isclose(np.round(P/0.04,0), (P/0.04))])
            colors_low = cmap_low(np.linspace(0.2,0.9,colors_low_shape))
            colors_high = cmap_high(np.linspace(0.2,0.9,colors_high_shape)[::-1])

            [x.set_linewidth(linewidth) for x in ax[ni].spines.values()]
            ax[ni].set_prop_cycle(color=colors_low)
            for nP, P in enumerate(Ps_low):
                P_filter = P / 0.04
                if np.isclose(np.round(P_filter,0), P_filter):
                    ax[ni].plot(Ls, avg_renyi[:, nP], linewidth = linewidth, label = f"{P:0.2f}")
                    ax[ni].scatter(Ls, avg_renyi[:, nP], s = scatter_s)    

            ax[ni].set_prop_cycle(color=colors_high)
            for nP, P in enumerate(Ps_high):
                P_filter = P / 0.04
                if np.isclose(np.round(P_filter,0), P_filter):
                    ax[ni].plot(Ls, avg_renyi[:, nP + 1 + Ps_low.shape[0]], linewidth = linewidth, label = f"{P:0.2f}")
                    ax[ni].scatter(Ls, avg_renyi[:, nP+ 1 + Ps_low.shape[0]],  s = scatter_s)    

            
            ax[ni].plot(Ls, avg_renyi[:, Ps_low.shape[0]], "k", linewidth = linewidth, label = r"$p_c \approx $" + f"{Pc}")
            ax[ni].scatter(Ls, avg_renyi[:, Ps_low.shape[0]], color = "black",  s = scatter_s)    

            # plotting constants
            const_index = 4
            ax[ni].plot(Ls[const_index:], Ls[const_index:] * np.exp(-0.5), 'dimgrey', linestyle = "--", linewidth = linewidth, label = f"$\propto$L")
            ax[ni].plot(Ls[const_index:], np.log(Ls[const_index:]) + log_shift_const[ni+1], 'silver', linestyle = "--", linewidth = linewidth, label = "log(L)")
            
            ax[ni].set_xscale("log")
            ax[ni].set_yscale("log")
            # ax[ni].legend(fontsize = fontsize , ncol = 3, bbox_to_anchor=(0.5, 1.15), loc="upper center")

            ax[ni].legend(
                fontsize=fontsize - 4,
                ncol= 4, #legend_ncol,
                loc='upper center',
                bbox_to_anchor=(0.5, 1.375),
                borderaxespad=0.,
                frameon=True,
                handlelength=0.65,  # shorten line length in legend
                handleheight=0.8,  # optional: adjust height
                # handler_map={plt.Line2D: HandlerLine2D(numpoints=1)}  # reduce points
            )

            # ax[-1].set_xlabel("\nL", fontsize = headsize, labelpad = 5)
            # ax[ni].set_ylabel(f"$q = {qdim}$", fontsize = headsize, labelpad = 5)
            ax[ni].text(4, 100, f"q = {qdim}", fontsize = fontsize, weight = 550)

            ax[ni].set_xticks(Ls,[f'$2^{i}$' for i in range(int(np.log2(Ls[0])), int(np.log2(Ls[-1])) + 1)] )
            
            # plt.xticks(ticks, [f'$2^{i}$' for i in range(Ls)])
            # ax.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
            # ax[ni].set_yticks([1,5,10,50,100], [1,5,10,50,100])
            ax[ni].tick_params(axis='x', which = "both", labelsize=fontsize, direction= "in", size = 4)
            ax[ni].tick_params(axis='y', which = "both", labelsize=fontsize, direction= "in", size = 4, right = True)
            ax[ni].xaxis.set_minor_locator(AutoMinorLocator(10))
            ax[ni].tick_params(which='major', axis = "both", width = 2, length =  5, pad = 5)
            ax[ni].tick_params(which='minor', axis = "both", width = 0.5, length =  5)
            ax[ni].set_xlabel("L", fontsize = headsize, labelpad = 15)
            fig.supylabel(r"$S_A\;(p;\ |A| = L/2)$", fontsize=headsize, x = -0.08, y = 0.48)

        elif plot_type == "SLP":

        # plots 5 and 6 are SLP order parameter

            # setup
            slopes = np.array([1.25, 0.93, 0.73, 0.79, 0.8, 0.8])
            intercept = np.array([0.5,0.5,0.5,0.4,0.4,0.4])
            cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
            cmap = plt.get_cmap(cmaps[ni+1])
            colors = cmap(np.linspace(0.2,0.9,8))

            # data_prep
            ni_prime = 3 if ni == 0 else 5
            data_dict = load_cliff_data_v2(ni_prime)
            qdim = data_dict['qdim']
            Ls = data_dict['Ls']
            Ps = data_dict['Ps']
            Pc = Pcs[ni+1]
            index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
            index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
            avg_renyi= np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)

            ax[ni].grid(which='major', color='black', linestyle=':', alpha = 0.2)  # Major grid
            ax[ni].grid(which='minor', color='gray', linestyle=':', alpha = 0.2)  # Minor grid
            ax[ni].plot()

            ax[ni].set_prop_cycle(color=colors)
            for nL, L in enumerate(Ls):
                ax[ni].plot(Ps, avg_renyi[nL, :]/L, linewidth = linewidth, label = f"L = {L}")
                ax[ni].scatter(Ps, avg_renyi[nL, :]/L, s = scatter_s)
            ax[ni].axvline(Pc, linestyle=':', linewidth=linewidth, color = "black")
            ax[ni].text(Pc - 0.055, 0.3, r"$p_c \approx $ "+ f"{Pc}", fontsize = fontsize, rotation = "vertical")

            ax[ni].legend(fontsize = fontsize , ncol = 1, loc="upper right")#bbox_to_anchor=(1.04, 1))
            # ax[i].set_ylabel(f"$q = {qdim}$\n", fontsize = headsize, labelpad = 5)
            ax[ni].text(0, 0.005, f"q = {qdim}", fontsize = fontsize, weight = 550)

            ax[ni].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
            ax[ni].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
            ax[ni].tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
            ax[ni].tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)
            ax[ni].xaxis.set_minor_locator(AutoMinorLocator(10))
            ax[ni].yaxis.set_minor_locator(AutoMinorLocator(10))
            ax[ni].set_xlabel("p", fontsize = headsize, labelpad = 15)
            fig.supylabel(f"$S_A(p; |A| = L/2)\;/\;L$", fontsize=headsize, x = -0.08, y = 0.6)

    fig.savefig(f"Final_d35compare_{plot_type}.pdf", bbox_inches='tight')
    
def final_vE():
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 10
    qdims = np.array([2, 3, 5, 7, 11, 13])
    qdims = np.array([2])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    Pcs = np.array([0.16])
    slopes = np.array([1.25, 0.93, 0.73, 0.79, 0.8, 0.8])
    intercept = np.array([0.5,0.5,0.5,0.4,0.4,0.4])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 6

    fig, ax = plt.subplots(1, 1, figsize = (8, 4.5), constrained_layout = True)
    [x.set_linewidth(linewidth) for x in ax.spines.values()]
    ax.grid(which='major', color='black', linestyle=':', alpha = 0.2)  # Major grid
    ax.grid(which='minor', color='gray', linestyle=':', alpha = 0.2)  # Minor grid
    
    ax.tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
    ax.tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
    ax.tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
    ax.tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

    Tmax = 110 #data_dict['T']
    # S_clipped = np.load("Clipped_Unitary_L256_T200_pbc.npy")
    # ax.plot(range(Tmax), S_clipped[:Tmax], "--k", linewidth = linewidth + 1, label = r"$q \rightarrow \infty$")

    for nqdim, qdim in enumerate(sorted(qdims, reverse = True)):
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[::-1][nqdim]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls']
        Ps = data_dict['Ps']
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        T = range(Tmax)
        Sa = data_dict['renyi'][-1]
        Sa = Sa[:, :Tmax]
        ax.plot(T, Sa[0], linewidth = linewidth + 1, label = f"q = {qdim}")
    
    # reordering the labels
    handles, labels = plt.gca().get_legend_handles_labels()

    # specify order
    # legend_order = np.arange(qdims.shape[0]+1)[::-1]
    legend_order = np.arange(qdims.shape[0])[::-1]
    ax.legend([handles[i] for i in legend_order], [labels[i] for i in legend_order], fontsize = headsize, loc = 'lower right')

    ax.xaxis.set_minor_locator(AutoMinorLocator(10))
    ax.yaxis.set_minor_locator(AutoMinorLocator(10))
    ax.set_ylabel(f"$S_A\;(p = 0, |A| = L/2, L = {Ls[-1]})$\n", fontsize = headsize, labelpad = 5)
    ax.set_xlabel("t", fontsize = headsize, labelpad = 15)
    # ax.axhline(0.5, linestyle=':', linewidth=linewidth, color = "black")
    fig.savefig("PPT_LCFD_vE.png")
    # plt.show()

def final_vE_slopes():
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 10

    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    T_th = np.array([92, 62, 47, 42, 37, 35])       # for L = 256
    # T_th = np.full(6, 35)
    slopes = np.array([1.25, 0.93, 0.73, 0.79, 0.8, 0.8])
    intercept = np.array([0.5,0.5,0.5,0.4,0.4,0.4])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 6

    As = []
    Bs = []
    A_errs = []
    B_errs = []
    for nqdim, qdim in enumerate(qdims):
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[nqdim]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls']
        Ps = data_dict['Ps']
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        # Tmax = 110 #data_dict['T']
        T_init = 10
        T = np.arange(T_init, T_th[nqdim])
        Sa = data_dict['renyi'][-1]
        Sa = Sa[:, T_init:T_th[nqdim]]        # F(X) obtained
        
        # # F(X) analytical -  Construct the design matrix for f = A*x + B*x^(1/3)

        # DM = np.vstack([T, T**(1/3)]).T
        # # Use least squares to solve for A and B
        # A_B, residuals, rank, s = np.linalg.lstsq(DM, Sa[0], rcond=None)
        # A, B = A_B

        model_func = lambda x, A, B : A * x + B * (x ** (1/3))
        params, covariance = curve_fit(model_func, T, Sa[0], p0 = [0.1, 0.66])
        errors = np.sqrt(np.diag(covariance))
        A,  B = params[0], params[1]
        A_err, B_err = errors
        As.append(A)
        Bs.append(B)
        A_errs.append(A_err)
        B_errs.append(B_err)

    print(As) # [1.3136020008216391, 1.9157224876401953, 2.468852605872664, 2.8087537798290483, 3.003000970864706, 3.095647241664324]
    print(Bs) # [0.1254899308935736, -0.045447196371383274, -0.16666253657586172, -0.6262282011918376, -0.20956384534019173, -0.3467858550492043]
    print(A_errs) # [0.000896354240166563, 0.000971862817948598, 0.0012898998470482542, 0.003962421916598797, 0.00303535819844272, 0.0029299278851657663]
    print(B_errs) # [0.01371656831407926, 0.011524284509794674, 0.012842013725564401, 0.03679770828628351, 0.02609514038233844, 0.024362473323561153]

def final_Slog_slopes():
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 10

    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    # T_th = np.array([92, 62, 47, 42, 37, 35])       # for L = 256
    T_th = np.full(6, 35)
    slopes = np.array([1.25, 0.93, 0.73, 0.79, 0.8, 0.8])
    intercept = np.array([0.5,0.5,0.5,0.4,0.4,0.4])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 6

    As = []
    Bs = []
    A_errs = []
    B_errs = []
    for nqdim, qdim in enumerate(qdims):
        data_dict = load_cliff_data_v2(qdim)
        Pc = Pcs[nqdim]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls']
        Ps = data_dict['Ps']
        nPc = np.where(np.isclose(Ps, Pc))[0][0]
        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        # Tmax = 110 #data_dict['T']
        T_init = 5
        T = np.arange(T_init, T_th[nqdim])
        Sa = data_dict['renyi'][-1]
        Sa = Sa[:, T_init:T_th[nqdim]]        # F(X) obtained
        
        # # F(X) analytical -  Construct the design matrix for f = A*x + B*x^(1/3)

        # DM = np.vstack([T, T**(1/3)]).T
        # # Use least squares to solve for A and B
        # A_B, residuals, rank, s = np.linalg.lstsq(DM, Sa[0], rcond=None)
        # A, B = A_B

        model_func = lambda x, A, B: B + A*np.log(x)
        params, covariance = curve_fit(model_func, T, Sa[nPc])
        errors = np.sqrt(np.diag(covariance))
        A,  B = params[0], params[1]
        A_err, B_err = errors
        As.append(A)
        Bs.append(B)
        A_errs.append(A_err)
        B_errs.append(B_err)
        print(As)
        print(A_errs)

        print(Bs)
        print(B_errs)

def final_MIS_collapse():
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 20
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 6

    # nu = 4/3
    # nu = 1.3 #4/3
    nus = np.array([1.29794, 1.38700, 1.39755, 1.29043, 1.32263, 1.34343,])


    nplots = 3

    fig, ax = plt.subplots(nplots,2, figsize = (10, 3.5 * nplots), sharex = True, gridspec_kw = {'wspace':0.02, 'hspace':0.02}, constrained_layout = True)

    for nplot in range(nplots):

        data_dict = load_cliff_data_v2(qdims[nplot])
        Pc = Pcs[nplot]
        nu = nus[nplot]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls'][data_dict['Ls']>=16]
        Ps = data_dict['Ps']
        avg_renyi= np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)[-Ls.shape[0]:]
        mutual_inf = data_dict["mutual_inf"][-Ls.shape[0]:]

        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        
        cmap = plt.get_cmap(cmaps[nplot])
        colors = cmap(np.linspace(0.2,0.9,Ls.shape[0]))
        
        for nax in range(2):
            [x.set_linewidth(linewidth) for x in ax[nplot, nax].spines.values()]
            ax[nplot, nax].grid(which='major', color='black', linestyle=':', alpha = 0.2)  # Major grid
            ax[nplot, nax].grid(which='minor', color='gray', linestyle=':', alpha = 0.2)  # Minor grid
            ax[nplot, nax].set_prop_cycle(color=colors)
            ax[nplot, nax].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
            ax[nplot, nax].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
            ax[nplot, nax].tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
            ax[nplot, nax].tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)
            ax[nplot, nax].xaxis.set_minor_locator(AutoMinorLocator(10))
            ax[nplot, nax].yaxis.set_minor_locator(AutoMinorLocator(10))
        ax[nplot, 1].tick_params(labelleft=False, left=False)
        ax[nplot, 1].tick_params(labelright=True, right=True)

        P_offset = 10
        Ps = Ps[index_Pc-P_offset:index_Pc+P_offset + 1]
        for nL, L in enumerate(Ls):         # iterate over sys. dim.
            ax[nplot, 0].scatter((Ps - Pc) * (L ** (1/nu)), np.abs(avg_renyi[nL, index_Pc-P_offset:index_Pc+P_offset + 1] - avg_renyi[nL,index_Pc]), marker = ".", s = scatter_s, label = f"L = {L}")

            if L > 16:
                ax[nplot, 1].scatter((Ps - Pc) * (L ** (1/nu)), mutual_inf[nL, index_Pc-P_offset:index_Pc+P_offset + 1], marker = ".", s = scatter_s, label = f"L = {L}")

            # ax[nqdim%nplots, nqdim//nplots].scatter((Ps - Pc) * (L ** (1/nu)), np.abs(avg_renyi[nL] - avg_renyi[nL,index_Pc]), marker = ".", s = scatter_s, label = f"L = {L}")


        ax[nplot, 0].legend(fontsize = fontsize - 2, ncol = 1, loc="lower left")#bbox_to_anchor=(1.04, 1))
        ax[nplot, 1].legend(fontsize = fontsize - 2, ncol = 1, loc="upper right")#bbox_to_anchor=(1.04, 1))

        ax[nplot, 0].text(7, 45 , f"q = {qdim}", fontsize = fontsize, weight = 550)
        ax[nplot, 0].set_yscale("log")
        ax[nplot, 0].set_ylim(-0.01, 110)
        ax[nplot, 1].set_ylim(-0.0025, 0.048)

    fig.supylabel(f"\t\t"+r'$|S_A (p; |A| = L/2) - S_A (p_c; |A| = L/2)|$' + f"\n", va='center', fontsize = headsize)
    fig.supxlabel(f"\n\t\t"+r'$(p - p_c) L ^{1/\nu}$', ha='center', fontsize = headsize)
    
    # Left column ylabel (for ΔS)
    # fig.text(-0.02, 0.5, r'$|S_A(p) - S_A(p_c)|$', va='center', ha='center', rotation=90, fontsize=headsize)

    # Right column ylabel (for I_AB)
    fig.text(1.05, 0.55, r'$I_{AB}(p, L)$', va='center', ha='center', rotation=270, fontsize=headsize)

    # fig.tight_layout()
    # fig.savefig(f"Final_LCFD_MISCritExp_Nu1.3_optim.pdf", bbox_inches = "tight")
    plt.show()


def compute_objective_pc_nu(params, renyi, L_vals, P_vals, pc_init, pc_window=0.005):
    pc, nu = params

    # Penalize if pc is outside the allowed window
    if not (pc_init - pc_window <= pc <= pc_init + pc_window):
        return np.inf  # Huge penalty

    x_data = []
    y_data_by_L = {}

    for i, L in enumerate(L_vals):
        Ss = renyi[i]

        f = interp1d(P_vals, Ss, fill_value="extrapolate")
        Spc = f(pc)

        xL = (P_vals - pc) * L ** (1 / nu)
        yL = Ss - Spc

        y_data_by_L[L] = interp1d(xL, yL, bounds_error=False, fill_value=np.nan)
        x_data.extend(xL)

    x_data = np.array(sorted(set(x_data)))

    R = 0.0
    for xi in x_data:
        y_values = []
        for L in L_vals:
            y_func = y_data_by_L[L]
            y_i = y_func(xi)
            if not np.isnan(y_i):
                y_values.append(y_i)
        if len(y_values) > 1:
            y_values = np.array(y_values)
            y_mean = np.mean(y_values)
            R += np.sum((y_values - y_mean) ** 2)

    return R

def compute_objective(params, renyi, L_vals, P_vals):
    pc, nu = params

    x_data = []
    y_data_by_L = {}

    for i, L in enumerate(L_vals):
        Ss = renyi[i]
        f = interp1d(P_vals, Ss, fill_value="extrapolate")
        Spc = f(pc)

        xL = (P_vals - pc) * L ** (1/nu)
        yL = Ss - Spc

        y_data_by_L[L] = interp1d(xL, yL, bounds_error=False, fill_value=np.nan)
        x_data.extend(xL)

    x_data = np.array(sorted(set(x_data)))

    R = 0.0
    for xi in x_data:
        y_values = []
        for L in L_vals:
            y_func = y_data_by_L[L]
            y_i = y_func(xi)
            if not np.isnan(y_i):
                y_values.append(y_i)
        if len(y_values) > 1:
            y_values = np.array(y_values)
            y_mean = np.mean(y_values)
            R += np.sum((y_values - y_mean) ** 2)

    return R

def plot_scaling_collapse(qdim, renyi, L_vals, P_vals, pc, nu):
    plt.figure(figsize=(8, 6))
    
    for i, L in enumerate(L_vals):
        Ss = renyi[i]
        
        f = interp1d(P_vals, Ss, fill_value="extrapolate")
        Spc = f(pc)

        x = (P_vals - pc) * L ** (1 / nu)
        y = np.abs(Ss - Spc)
        
        plt.plot(x, y, marker='o', label=f'L = {L}')
        plt.yscale("log")
        plt.xlim(-20,20)

    plt.xlabel(r'$(p - p_c) L^{1/\nu}$', fontsize=14)
    plt.ylabel(r'$S(p, L) - S(p_c, L)$', fontsize=14)
    plt.title('Scaling Collapse of Entropy Curves', fontsize=16)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"test_{qdim}.png")
    # plt.show()
# Plot the result

def final_horiz_MIS_collapse():
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 20
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    cmaps = np.array(["Reds", "Greens", "Blues", "Purples", "Oranges", "Greys"])
    nplots = 6

    # nu = 4/3
    # nu = 1.3 #4/3
    nus = np.array([1.29794, 1.38700, 1.39755, 1.29043, 1.32263, 1.34343,])


    nplots = 3

    fig, ax = plt.subplots(2, nplots, figsize = (15, 3 * nplots), sharey = 'row', sharex = True, gridspec_kw = {'wspace':0.02, 'hspace':0.02}, constrained_layout = True)

    for nplot in range(nplots):

        data_dict = load_cliff_data_v2(qdims[nplot])
        Pc = Pcs[nplot]
        nu = nus[nplot]

        qdim = data_dict['qdim']
        Ls = data_dict['Ls'][data_dict['Ls']>=16]
        Ps = data_dict['Ps']
        avg_renyi= np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)[-Ls.shape[0]:]
        mutual_inf = data_dict["mutual_inf"][-Ls.shape[0]:]

        index_Pc = np.where(np.isclose(data_dict['Ps'] - Pc, 0))[0][0]
        index_Ps_max = np.where(data_dict['Ps'] < 0.5)[0][-1] + 1   # +1 to ensure that the index is included
        
        cmap = plt.get_cmap(cmaps[nplot])
        colors = cmap(np.linspace(0.2,0.9,Ls.shape[0]))
        
        for nax in range(2):
            [x.set_linewidth(linewidth) for x in ax[nax, nplot].spines.values()]
            ax[nax, nplot].grid(which='major', color='black', linestyle=':', alpha = 0.2)  # Major grid
            ax[nax, nplot].grid(which='minor', color='gray', linestyle=':', alpha = 0.2)  # Minor grid
            ax[nax, nplot].set_prop_cycle(color=colors)
            ax[nax, nplot].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
            ax[nax, nplot].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
            ax[nax, nplot].tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
            ax[nax, nplot].tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)
            ax[nax, nplot].xaxis.set_minor_locator(AutoMinorLocator(10))
            ax[nax, nplot].yaxis.set_minor_locator(AutoMinorLocator(10))
        
        if nplot == 2:    
            ax[0, nplot].tick_params(labelleft=False, left=False)
            ax[1, nplot].tick_params(labelleft=False, left=False)
            ax[0, nplot].tick_params(labelright=True, right=True)
            ax[1, nplot].tick_params(labelright=True, right=True)

        P_offset = 10
        Ps = Ps[index_Pc-P_offset:index_Pc+P_offset + 1]
        for nL, L in enumerate(Ls):         # iterate over sys. dim.
            ax[0, nplot].scatter((Ps - Pc) * (L ** (1/nu)), np.abs(avg_renyi[nL, index_Pc-P_offset:index_Pc+P_offset + 1] - avg_renyi[nL,index_Pc]), marker = ".", s = scatter_s, label = f"L = {L}")

            if L > 16:
                ax[1, nplot].scatter((Ps - Pc) * (L ** (1/nu)), mutual_inf[nL, index_Pc-P_offset:index_Pc+P_offset + 1], marker = ".", s = scatter_s, label = f"L = {L}")

            # ax[nqdim%nplots, nqdim//nplots].scatter((Ps - Pc) * (L ** (1/nu)), np.abs(avg_renyi[nL] - avg_renyi[nL,index_Pc]), marker = ".", s = scatter_s, label = f"L = {L}")

        ax[0, nplot].legend(fontsize = fontsize , ncol = 1, loc="lower left")#bbox_to_anchor=(1.04, 1))
        ax[1, nplot].legend(fontsize = fontsize , ncol = 1, loc="upper right")#bbox_to_anchor=(1.04, 1))

        ax[0, nplot].text(7, 45 , f"q = {qdim}", fontsize = fontsize, weight = 550)
        ax[0, nplot].set_yscale("log")
        # ax[0, nplot].set_ylim(-0.01, 110)
        ax[1, nplot].set_ylim(-0.0025, 0.048)

    ax[0, 0].set_ylabel(r'$|S_A (p) - S_A (p_c)|;\;|A| = L/2$' + f"\n", va='center', fontsize = headsize, labelpad = 10)
    ax[1, 0].set_ylabel(r'$I_{AB}(p, L)$' + f"\n", va='center', fontsize = headsize, labelpad = 10)
    fig.supxlabel(f"\n\t\t"+r'$(p - p_c) L ^{1/\nu}$', ha='center', fontsize = headsize)
    
    # Left column ylabel (for ΔS)
    # fig.text(-0.02, 0.5, r'$|S_A(p) - S_A(p_c)|$', va='center', ha='center', rotation=90, fontsize=headsize)

    # Right column ylabel (for I_AB)
    # fig.text(1.05, 0.55, r'$I_{AB}(p, L)$', va='center', ha='center', rotation=270, fontsize=headsize)

    # fig.tight_layout()
    # fig.savefig(f"PPT_LCFD_horiz_MISCritExp_Nu1.3_optim.pdf", bbox_inches = "tight")
    # fig.savefig(f"PPT_LCFD_horiz_MISCritExp_Nu1.3_optim.png", bbox_inches = "tight")
    plt.show()


if __name__ == "__main__":

    # data2 = load_cliff_data_v2(2)
    # data3 = load_cliff_data_v2(3)
    # data5 = load_cliff_data_v2(5)
    # data7 = load_cliff_data_v2(7)
    # data11 = load_cliff_data_v2(11)
    # data13 = load_cliff_data_v2(13)
    
    final_SLD()
    # final_EG()

    # for g in np.arange(0.1, 4, 0.3):
    #     final_EG_collapse(g, 1e-4)

    # final_EPT()
    # final_MI()
    # final_vE()
    # final_EProfile()
    # final_vE_slopes()
    # final_Slog_slopes()
    # final_SLP()
    # nu = 1.75, gamma = 0.66
    # for g in np.arange(0.3, 0.85, 0.01):
    # for g in np.arange(1.5, 5.5, 0.05):
    #     final_SLP_collapse(nu = g, gamma = 1/3)
    # final_Slog()
    # final_Pc()
    # final_MI_collapse()
    # final_S_collapse()
    # final_MIS_collapse()
    # final_horiz_MIS_collapse()
    # plot_four_obs(data3, 0.28)
    # plot_four_obs(data5, 0.38)
    # plot_four_obs(data7, 0.41)
    # plot_four_obs(data11, 0.44)
    # plot_four_obs(data13, 0.45)

    # more thesis plots

    # final_d23_compare()

    ...




    # qdims = np.array([2, 3, 5, 7, 11, 13])
    # Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    # ni = 2
    
    # for ni, nqi in enumerate(qdims):
            
    #     data_dict = load_cliff_data_v2(qdims[ni])
    #     Pc = Pcs[ni]

    #     qdim = data_dict['qdim']
    #     Ls = data_dict['Ls']
    #     Ps = data_dict['Ps']
    #     nu_init = 4/3
    #     avg_renyi= np.average(data_dict['renyi'][:, :, data_dict['T_therm']:], axis = 2)

    #     # Assume `renyi` is a 2D NumPy array: shape (L, P)
    #     # Define system sizes (L) and p values (P)

    #     # Directly working with the 2D array `renyi`
    #     # renyi is assumed to be of shape (L, P)

    #     # Define your initial pc guess
    #     pc_init = Pc
    #     nu_init = 1.3

    #     # Initial guess for (pc, nu)
    #     initial_guess = [pc_init, nu_init]

    #     # Optimization
    #     result = minimize(
    #         compute_objective_pc_nu,
    #         initial_guess,
    #         args=(avg_renyi, Ls, Ps, pc_init, 0.005),
    #         method='Nelder-Mead'
    #     )

    #     pc_opt, nu_opt = result.x
    #     print(f"Optimized pc = {pc_opt:.5f}, Optimized nu = {nu_opt:.5f}")

    #     with open('univ.txt', 'a') as file:
    #         # Redirect print to the file
    #         print(f"{qdim}, {pc_opt:.5f}, {nu_opt:.5f}", file = file)

    #     plot_scaling_collapse(qdim, avg_renyi, Ls, Ps, pc_opt, nu_opt)

