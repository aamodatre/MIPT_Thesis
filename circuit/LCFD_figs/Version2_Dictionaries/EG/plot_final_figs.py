import itertools as it
import os, pickle, bz2
from pprint import pprint
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)

def load_cliff_data_v2(qdim:int, test = 0):
    data_dir = "/home/t30/all/ge85cip/Documents/CMT_Thesis/circuit/data/circuit/LCFD_data/data_dicts/"
    # data_dir = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/circuit/LCFD_data/discarded/"
    if test:
        # filename = f"cliff_dyn_d{qdim}_test.pbz2"
        filename = f"cliff_dyn_d{qdim}_maxL256_layer_avg_set21.pbz2"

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

    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    nplots = 3

    fig, ax = plt.subplots(nplots,1, figsize = (10, 4 * nplots), sharex = True, gridspec_kw = {'wspace':1, 'hspace':0.02}, constrained_layout = True)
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
        
        cmap_low = plt.get_cmap('Blues')
        cmap_high = plt.get_cmap('Reds')
        colors_low_shape = np.sum([1 for P in Ps_low if np.isclose(np.round(P/0.04,0), (P/0.04))])
        colors_high_shape = np.sum([1 for P in Ps_high if np.isclose(np.round(P/0.04,0), (P/0.04))])
        colors_low = cmap_low(np.linspace(0.2,0.9,colors_low_shape))
        colors_high = cmap_high(np.linspace(0.2,0.9,colors_high_shape)[::-1])
        
        [x.set_linewidth(linewidth) for x in ax[i].spines.values()]
        ax[i].set_prop_cycle(color=colors_low)
        for nP, P in enumerate(Ps_low):
            P_filter = P / 0.04
            if np.isclose(np.round(P_filter,0), P_filter):
                ax[i].plot(T, Sa[nP], linewidth = linewidth, label = f"{P:0.2f}")
            # ax[0].scatter(T, Sa[nP])    

        ax[i].set_prop_cycle(color=colors_high)
        for nP, P in enumerate(Ps_high):
            P_filter = P / 0.04
            if np.isclose(np.round(P_filter,0), P_filter):
                ax[i].plot(T, Sa[nP + 1 + Ps_low.shape[0]], linewidth = linewidth, label = f"{P:0.2f}")
            # ax.scatter(Ts, avg_renyi[nP+ 1 + Ps_low.shape[0]])    

        ax[i].plot(T, Sa[Ps_low.shape[0]], "k", linewidth = linewidth + 1, label = r"$p_c \approx $ "+ f"{Pc}")
        
        ax[i].legend(fontsize = fontsize , ncol = 2, bbox_to_anchor=(1.04, 1), loc="upper left")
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
        # ax[i].set_xscale('log')
    ax[0].set_title(f"$S_A\;(p; |A| = L/2, L = {Ls[-1]})$\n", fontsize = headsize, pad = 5)
    ax[-1].set_xlabel("\nt", fontsize = headsize, labelpad = 5)
    # fig.savefig("LCFD_EG.pdf")
    plt.show()

def final_EPT(PCutoff_EPT = 1):
    fontsize = 14
    headsize = 16
    linewidth = 2
    scatter_s = 20
    
    qdims = np.array([2, 3, 5, 7, 11, 13])
    Pcs = np.array([0.16, 0.28, 0.38, 0.41, 0.44, 0.45])
    log_shift_const = np.array([-0.5, 0, -1.65, -2.20, -2.20, -2.5])

    nplots = 3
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
        ax[nqdim].plot(Ls[5:], Ls[5:] * np.exp(-0.5), 'dimgrey', linestyle = "--", linewidth = linewidth, label = f"$\propto$L")
        ax[nqdim].plot(Ls[5:], np.log(Ls[5:]) + log_shift_const[nqdim], 'silver', linestyle = "--", linewidth = linewidth, label = "log(L)")
        
        ax[nqdim].set_xscale("log")
        ax[nqdim].set_yscale("log")
        ax[nqdim].legend(fontsize = fontsize , ncol = 2, bbox_to_anchor=(1.04, 1), loc="upper left")
        ax[-1].set_xlabel("\nL", fontsize = headsize, labelpad = 5)
        ax[nqdim].set_ylabel(f"$q = {qdim}$", fontsize = headsize, labelpad = 5)
        ax[nqdim].set_xticks(Ls,[f'$2^{i}$' for i in range(int(np.log2(Ls[0])), int(np.log2(Ls[-1])) + 1)] )
        
        # plt.xticks(ticks, [f'$2^{i}$' for i in range(Ls)])
        # ax[nqdim].xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax[nqdim].set_yticks([1,5,10,50,100], [1,5,10,50,100])
        ax[nqdim].tick_params(axis='x', which = "both", labelsize=fontsize, direction= "in", size = 4)
        ax[nqdim].tick_params(axis='y', which = "both", labelsize=fontsize, direction= "in", size = 4, right = True)
        ax[nqdim].xaxis.set_minor_locator(AutoMinorLocator(10))
        ax[nqdim].tick_params(which='major', axis = "both", width = 2, length =  5, pad = 5)
        ax[nqdim].tick_params(which='minor', axis = "both", width = 0.5, length =  5)
    
    ax[0].set_title(f"$S_A\;(p; |A| = L/2)$", fontsize = headsize, pad = 15)
    fig.savefig("LCFD_EPT.pdf")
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
    
    for i in range(6):

        nr = i%nplots
        nc = i//nplots
        qdim = qdims[i]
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

            # ax.tick_params(which='minor', length=4, color='r')
            ax[i].xaxis.set_minor_locator(AutoMinorLocator(10))
            ax[i].yaxis.set_minor_locator(AutoMinorLocator(10))
            ax[i].set_ylim(-0.002, 0.05)
        ax[i].axvline(Ps[np.argmax(mutual_inf[nL])], linestyle=':', linewidth=linewidth, color = "black")
    ax[0].set_title("\n$I_{AB}$\n", fontsize = headsize)
    ax[-1].set_xlabel("\n$p$\n", fontsize = headsize)

    fig.savefig("LCFD_MI.pdf")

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
        #     # ax.scatter(Ts, avg_renyi[nP+ 1 + Ps_low.shape[0]])    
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
    ax[0].set_title(f"$S_A\;(p_c; |A| = L/2)$\n", fontsize = headsize, pad = 5)
    ax[-1].set_xlabel("\nt", fontsize = headsize, labelpad = 5)
    fig.savefig("LCFD_Slog.pdf")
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
    nplots = 6

    fig, ax = plt.subplots(nplots,1, figsize = (10, 3 * nplots), sharex = True, gridspec_kw = {'wspace':1, 'hspace':0.02}, constrained_layout = True)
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
        ax[i].text(Pcs[i] - 0.022, 0.3, r"$p_c \approx $ "+ f"{Pc}", fontsize = fontsize, rotation = "vertical")
        


        ax[i].legend(fontsize = fontsize , ncol = 2, loc="upper right")#bbox_to_anchor=(1.04, 1))
        ax[i].set_ylabel(f"$q = {qdim}$\n", fontsize = headsize, labelpad = 5)
        # ax[i].set_xticks(Ls, Ls)
        # ax[i].set_yticks([1,5,10,50,100], [1,5,10,50,100])
        ax[i].tick_params(axis='x', which = "both", labelsize=headsize, direction= "in", size = 4, pad = 5)
        ax[i].tick_params(axis='y', which = "both", labelsize=headsize, direction= "in", size = 4, right = True, pad = 5)
        ax[i].tick_params(which='major', axis = "both", width = 2, length = 5, pad = 5)
        ax[i].tick_params(which='minor', axis = "both", width = 0.5, length = 5, pad = 5)

        ax[i].xaxis.set_minor_locator(AutoMinorLocator(10))
        ax[i].yaxis.set_minor_locator(AutoMinorLocator(10))
        # ax[i].set_xscale('log')
        # ax[i].set_yscale('log')
        # ax[i].set_ylim(0,9)
        # ax[i].set_xlim(0,10e3)
    ax[0].set_title(f"$S_A/L\;(p; |A| = L/2)$\n", fontsize = headsize, pad = 5)
    ax[-1].set_xlabel("\np", fontsize = headsize, labelpad = 5)
    fig.savefig("LCFD_SLP.pdf")
    # plt.show()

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
    ax.set_ylabel(f"$P_c$\n", fontsize = headsize, labelpad = 5)
    ax.set_xlabel("\nq", fontsize = headsize, labelpad = 5)
    ax.set_xticks(primes, primes)

    ax.axhline(0.5, linestyle=':', linewidth=linewidth, color = "black")
    fig.savefig("LCFD_PcQ.pdf")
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
    fig.savefig(f"LCFD_MICritExp.pdf")
    fig.savefig(f"LCFD_MICritExp.png")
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
    fig.savefig(f"LCFD_SCritExp.pdf")
    fig.savefig(f"LCFD_SCritExp.png")
    plt.show()

if __name__ == "__main__":
    
    # data2 = load_cliff_data_v2(2)
    # data3 = load_cliff_data_v2(3)
    # data5 = load_cliff_data_v2(5)
    # data7 = load_cliff_data_v2(7)
    # data11 = load_cliff_data_v2(11)
    # data13 = load_cliff_data_v2(13)
    
    final_EG()
    # final_EPT()
    # final_MI()
    # final_Slog()
    # final_SLP()
    # final_Pc()
    # final_MI_collapse()
    # final_S_collapse()
    # plot_four_obs(data3, 0.28)
    # plot_four_obs(data5, 0.38)
    # plot_four_obs(data7, 0.41)
    # plot_four_obs(data11, 0.44)
    # plot_four_obs(data13, 0.45)
    ...