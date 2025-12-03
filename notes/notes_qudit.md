## Documenting simulations


| (q, Nq, Nc, T, p)        | Runtimes / traj.| Entropy      |   
| ------------------------ | --------------- | ------------ |
| (3, 512, 6, 350, 0)      | ~ 1240 s        | ~ 250        |
| (3, 512, 6, 350, 0.03)   | ~ 1075 s        | ~ 150        |
| (3, 512, 6, 350, 0.06)   | ~ 964 s         | ~ 100        |
| (3, 512, 6, 350, 0.09)   | ~ 839 s         | ~ 50         |
| (3, 512, 6, 350, 0.15)   | ~ 609 s         | ~ 10         |
| (3, 512, 6, 350, 0.2)    | ~ 442 s         | ~ 0          |
| (5, 512, 6, 350, 0)      | ~ 1456 s        | ~ 250        |
| (5, 512, 6, 350, 0.03)   | ~ 1285 s        | ~ 150        |
| (5, 512, 6, 350, 0.06)   | ~ 1175 s        | ~ 100        |
| (5, 512, 6, 350, 0.09)   | ~ 1077 s        | ~ 50         |
| (5, 512, 6, 350, 0.15)   | ~ 984 s         | ~ 10         |
| (5, 512, 6, 350, 0.2)    | ~ 731 s         | ~ 0          |
---

## Probabilities computed so far:

#### Saturation dynamics avg renyi:

Goal: 
1. Select a set that shows the transition in saturation
2. Make the transition curve

1. d = 2
- [0, .03, .06, .09, .15, .20, 0.27]
- [0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33, 0.34]
- Transitions
    -  ~zero (1.5-2)  = 0.24-0.26
    - ~~zero (1)      = 0.30-0.34

1. d = 3
- [0, .03, .06, .09, .15, .20, 0.27]
- [0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33, 0.34]
- Transitions
    -  finite curve (12) 0.24
    -  finite curve (4-6) 0.25, 0.26
    - ~~zero (2)      = 0.32-0.34

1. d = 5
- [0, .03, .06, .09, .15, .20, 0.27]
- [0.24, 0.25, 0.26, 0.27, 0.28, 0.29, 0.30, 0.31, 0.32, 0.33, 0.34]
    - 0.24 - 41 - Linear
    - 0.25 - 35 - Linear
    - 0.26 - 33 - Linear
    - 0.27 - 27 - Linear
    - 0.28 - 24 - Linear
    - 0.29 - 20 - Linear 
    - 0.30 - 16 - Curve
    - 0.31 - 14 - Curve
    - 0.32 - 10 - Curve
    - 0.33 - 6 - Flat
    - 0.34 - 5 - Flat

#### Phase transition avg thermal renyi vs L:



### TODO

1. Consider parallelizing with multiprocessing 

2. Jobs to run
    - For (2,2) ad (3,2) rerun:
        a. EG
        b. EPT                          Running 
        b. S(L/2)/L vs p
        c. Mutual Info
        d. EG collapse
        e. MI collapse
        f. critical point log scaling       Ask Raul
        g. v_E & B plots

3. Task:
    2. Find functions which can easily use Jax/Jit
    3. Use Jax on those functions
    4. Good parallelization - again
    -   Entorpy simulations happen very fast => easily achieve the steady state
    -   Mutual info sims are slightly slower => start steady sims from these steady states
    -   entropy profile takes super long
    -           how can this be reduced


    1. TODO. If the next output is also around 11 hours, then save the state at the end of the entropy runs. 

    2. TODO. setup iterator based simulation to check unitary probabilities 