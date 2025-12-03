import numpy as np, bz2, pickle
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

data_folder = "/home/t30/pol/ge85cip/Documents/CMT_Thesis/circuit/data/classical/inf_sim/data_dicts/"
# data_file = "TEMP_L64_cliff_dyn_dinf_layer_avg.pbz2"
# data_file = "TEMP_L128_cliff_dyn_dinf_layer_avg.pbz2"
# data_file = "TEMP_L64_cliff_dyn_dinf_connected_maximal_layer_avg.pbz2"
data_file = "TEMP_L128_cliff_dyn_dinf_connected_sub_maximal_layer_avg.pbz2"

# L4_measure_file = "cliff_dyn_dinf_maxL4_layer_avg_set0.pbz2"
# L4_simple_file = "cliff_dyn_dinf_simple_maxL4_layer_avg_set0.pbz2"

# L32_simple_file = "cliff_dyn_dinf_simple_maxL32_layer_avg_set0.pbz2"

# L32_maximal_file = "cliff_dyn_dinf_maximal_maxL32_layer_avg_set0.pbz2"
# L32_submax_file = "cliff_dyn_dinf_submax_maxL32_layer_avg_set0.pbz2"


# L32_connected_maximal_file = "cliff_dyn_dinf_connected_maximal_maxL32_layer_avg_set0.pbz2"
# L32_connected_submax_file = "cliff_dyn_dinf_connected_submax_maxL32_layer_avg_set0.pbz2"

plot_file = data_folder + data_file

with  bz2.open(plot_file,"rb") as f:
    data_dict = pickle.load(f)

renyi = data_dict['renyi']  # shape = [Ls, Ps, T]
T     = data_dict['T']
Ps    = data_dict['Ps']
Ls    = data_dict['Ls']
# renyi_therm = renyi[:, :, 50:].sum()/
renyi_therm = np.average(renyi[:, :, 50:], axis = 2)
sld = data_dict['stab_len_dist']

# plot EG for Ls[-1]
L_select = -2
fig, ax = plt.subplots(1, 1, figsize = (14, 10), tight_layout = True)
for nP, P in enumerate(Ps):
    ax.plot(range(T), renyi[L_select, nP], label = f"{P:.2f}")


# grid
ax.grid(True, which='major', linestyle='-', color='k', linewidth=0.1)
ax.grid(True, which='minor', linestyle='--', color='k', linewidth=0.05)

# ticks
ax.minorticks_on()
# ax.set_yticks(range(0, Ls[-1]//2+1, 1))
ax.xaxis.set_minor_locator(AutoMinorLocator(4))  # 4 minor ticks between each major tick
ax.yaxis.set_minor_locator(AutoMinorLocator(4))

ax.legend(fontsize = 14, ncol = 3, loc = 4)
# plt.savefig("test_eg_connected_submax.png")
# plt.savefig("test_eg.png")
plt.savefig("test_eg.png")

plt.show()


# plot EPT for avg entropies

fig, ax = plt.subplots(1, 1,tight_layout = True, figsize = (14, 14))
for nP, P in enumerate(Ps):

    if P == 0.5:
        ax.plot(Ls, renyi_therm[:, nP], label = f"{P:.2f}", color = "k")
    
    else:
        ax.plot(Ls, renyi_therm[:, nP], label = f"{P:.2f}")

    ax.plot(Ls, np.log(Ls), "k:")

ax.legend(fontsize = 14, ncol = 3, loc = 4)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xticks(Ls, Ls)
plt.savefig("test_ept.png")
plt.show()

# plot stabilizer distributions for Ls[-1]

fig, ax = plt.subplots(1, 1,tight_layout = True, figsize = (14, 14))
for nP, P in enumerate(Ps):

    if np.allclose(P, 0.50):
        ax.plot(range(Ls[-1]), sld[-1][nP], label = f"{P:.2f}", color = "k")
    
    else:
        ax.plot(range(Ls[-1]), sld[-1][nP], label = f"{P:.2f}")

ax.legend(fontsize = 14, ncol = 3, loc = 3)
# ax.set_xticks(range(0, Ls[-1], 2))
ax.set_xscale('log')
ax.set_yscale('log')
plt.savefig("test_sdl.png")
plt.show()
