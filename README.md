# Measurement-induced entanglement transitions in random qudit circuits

This repository accompanies my MSc thesis, *Measurement-induced entanglement transitions in random qudit circuits*. It studies the competition between entangling two-qudit Clifford unitaries and local projective measurements in one-dimensional brickwork circuits. The local Hilbert space dimension is denoted by $q$. Increasing the measurement rate changes the steady-state entanglement from volume-law to area-law scaling. In the simulations available here, this transition persists across the prime dimensions studied, while the critical measurement rate increases with $q$.

The thesis comprises two related projects.

| Project | Investigation and methodology | Start here |
| --- | --- | --- |
| Random quantum circuits | I investigate how entanglement growth, steady-state entropies and mutual information characterize the effect of measurement rate and local Hilbert-space dimension in a one-dimensional system. Ensembles of stabilizer circuit trajectories are simulated with random Clifford gates and computational-basis measurements. | [Random quantum circuits guide](circuit/README.md) |
| Large-$q$ classical model | Starting from entanglement patterns in two-qudit Clifford circuits, I investigate how irreducible stabilizer structures characterize entanglement as $q → ∞$. A graph of clipped-gauge stabilizers evolves under local rules, allowing their entanglement structure to be studied classically. | [Classical limit guide](classical/README.md) |

The critical measurement rate rises from approximately $p_c=0.16$ for $q=2$ to $p_c=0.45$ for $q=13$. The classical graph model describes unitary dynamics in the large-$q$ limit. Incorporating local projective measurements into this representation has achieved partial success, although identified edge cases remain unresolved. The measurement routines in `classical/` explore this extension.

## Repository map

```text
circuit/      quantum stabilizer simulations, drivers and figures
classical/    large-q graph model, measurement variants and figures
reference/    reference Clifford implementations and a thesis logbook
scratch/      precursors to on-the-fly random Clifford generation
notes/        parameters, observations and TUM physics theory cluster runtimes
```

## Representative result

![Entanglement phase transition for qubits and qutrits](circuit/LCFD_figs/Version2_Dictionaries/EG/FINAL/D23/Final_d23compare_EPT.png)

*Half-chain entropy $S_A$ versus system size $L$ for qubits ($q=2$) and qutrits ($q=3$), at several measurement rates $p$. At low measurement rates, the entropy grows with system size. At higher rates, it saturates. The black curves mark the estimated critical measurement rates, where the entropy grows logarithmically with $L$. See the [circuit guide](circuit/README.md) for the simulation workflow.*

## Result reproduction

The [random quantum circuits guide](circuit/README.md) explains the gate inputs, simulation drivers, observables and plots. The [classical limit guide](classical/README.md) describes the graph model, measurement variants and classical results.

The Python code imports these scientific packages:

```python
import numpy
import matplotlib
import scipy
import numba  # reference implementation
import tqdm   # notebook and some Clifford generators
```

Most simulation data was removed after the HPC runs. The repository retains the final figures and a few numerical arrays. The [qubit replica arrays](circuit/LCF_replica_data/) allow their transition plot to be drawn again without rerunning the simulations. Many other figures depend on data dictionaries or generated Clifford tables that are no longer present. To reproduce those figures numerically, the required inputs must first be restored or generated and the simulations run again. Some drivers also contain paths specific to the former cluster. The two project guides identify these dependencies and paths.
