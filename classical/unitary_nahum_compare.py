import numpy as np
from qinf_setup import *
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# compare clipped-unitary only dynamics with 
# Eq 13 of https://journals.aps.org/prx/pdf/10.1103/PhysRevX.7.031016


# Tasks

def nahum_unitary(N, T):

    # initial state
    S0 = np.zeros(N+1, dtype = np.int32)

    # periodic unitaries
    even_unitaries = np.arange(1, (N+1)-1, 2)
    print(even_unitaries)
    odd_unitaries = np.arange(2, (N+1)-1, 2)
    print(odd_unitaries)
    # unitary growth
    S0_mid = np.zeros(T + 1, dtype = np.int32)

    for t in range(T):

        for n_unit in even_unitaries:
            # print(n_unit, (n_unit - 1)%N, (n_unit + 1)%N)
            S0[n_unit] = np.min((S0[n_unit - 1], S0[n_unit + 1])) + 1
            # print(S0)    
        S0_mid[t+1] += 0.5 * S0[N//2]

        for n_unit in odd_unitaries:
            # print(n_unit, (n_unit - 1)%N, (n_unit + 1)%N)
            S0[n_unit] = np.min((S0[n_unit - 1], S0[n_unit + 1])) + 1
            # print(S0)
        S0_mid[t+1] += 0.5 * S0[N//2]

    return S0_mid

def aamod_unitary(N, T, obc = False):
    
    # initial state
    AM = init_AM(N)

    # periodic unitaries
    even_unitaries = np.arange(0, N-1, 2)
    # print(even_unitaries)

    N_odd = N - (1*obc)
    odd_unitaries = np.arange(1, N_odd, 2)
    # print(odd_unitaries)

    Sr = np.zeros(T+1, dtype = np.int32)

    for t in range(T):
        for n_unit in even_unitaries:
            (_,_,_), AM = unitary(AM, n_unit)
            # print(t, n_unit)
            # print(AM)
        Sr[t+1] += 0.5 * entropy(AM, 0 , L//2 - 1)
            # print(Sr[t+1])


        for n_unit in odd_unitaries:
            (_,_,_), AM = unitary(AM, n_unit)
            # print(t, n_unit)
            # print(AM)
        Sr[t+1] += 0.5 * entropy(AM, 0 , L//2 - 1)
            # print(Sr[t+1])
    return Sr

if __name__ == "__main__":
    labelsize = 14
    headsize = 16

    L = 256
    T = 130
    # print(f"{T = }")
    # S0_mid= nahum_unitary(L, T)
    Sr_mid_pbc = aamod_unitary(L, T, False)
    Sr_mid_obc = aamod_unitary(L, T, True)
    np.save(f"entropy_clipped_L{L}", Sr_mid_pbc)
    fig, ax = plt.subplots(1, 1, figsize = (14, 7), tight_layout = True)
    # ax.plot(range(T+1), S0_mid, label = "nahum")
    t_init = 10
    t_final = 30
    ax.plot(range(t_init, t_final), Sr_mid_pbc[t_init:t_final], label = "pbc")
    ax.plot(range(t_init, t_final), Sr_mid_obc[t_init:t_final], label = "obc")
    ax.set_xlabel("t", fontsize = labelsize)
    ax.set_ylabel(r"$S_0$",fontsize = labelsize)
    ax.set_title(f"{L = }", fontsize = headsize)
    ax.legend()
    plt.savefig('unitary_nahum_compare.png')
    plt.show()

    As = []
    Bs = []
    model_func = lambda x, A, B : A * x + B * (x ** (1/3))
    params, covariance = curve_fit(model_func, np.arange(t_init, t_final), Sr_mid_pbc[t_init:t_final], p0 = [5, 0.66])
    errors = np.sqrt(np.diag(covariance))
    A,  B = params[0], params[1]
    A_err, B_err = errors
    # As.append(A)
    # Bs.append(B)
    # A_errs.append(A_err)
    # B_errs.append(B_err)