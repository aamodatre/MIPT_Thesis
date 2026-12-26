# Classical model in the large-$q$ limit

This project asks how entanglement structures evolve in the $q \rightarrow \infty$ limit of the qudit circuits. In the clipped gauge, the endpoints of stabilizer strings determine the entanglement structure. The model represents these endpoints as a graph stored in an adjacency matrix. Its local unitary rules update the graph without tracking the full stabilizer contents.

The thesis develops this graph model for unitary dynamics in Chapter 5. It also explains why measurements are difficult to include. A projective measurement creates a local stabilizer at the measured site and truncates another stabilizer. That post-measurement tableau can violate the clipped-gauge conditions. The tableau must then be reclipped while preserving valid, linearly independent stabilizers. At larger system sizes, finding the appropriate stabilizers is difficult because the graph records endpoint connections but omits the stabilizer contents. The measurement functions in this directory explore candidate rules for this step. They are not a single established measurement prescription.

For the derivation and full discussion, see Chapter 5 of the [MSc thesis](https://mediatum.ub.tum.de/node?id=1835077).

## How the code is organized

- [`runfile_classical.py`](runfile_classical.py) defines `clipped_circuit` and the parameter sweep. A trajectory starts from twice the identity matrix, representing local stabilizers. It applies even and odd layers of local unitary updates and then the selected measurement rule. It records half-chain entropy at time zero and after each layer pair.
- [`qinf_setup.py`](qinf_setup.py) contains the adjacency-matrix unitary update, entropy and stabilizer-length observables, validation, and measurement rules. These include `measure`, `simple_measure`, `maximal_measure`, `sub_maximal_measure`, and connected variants.
- [`unitary_cases.py`](unitary_cases.py) provides the local two-site cases used by the unitary update.
- [`runfile_classical_test.py`](runfile_classical_test.py) is another parameterized sweep. It is a simulation script, not a lightweight unit test.
- [`ent_stats_n*.py`](.) and [`meas_stats_n*.py`](.) investigate finite-size entropy and measurement statistics. Some load generated Clifford tables and X/Z maps also used by the dynamic quantum-circuit simulations.

## Run one trajectory

A single trajectory is a small calculation for inspecting the evolution and observables. It does not run the parameter sweep or save a result dictionary. From the `classical/` directory, run:

```sh
python3 -c 'import numpy as np; from runfile_classical import clipped_circuit, measure; np.random.seed(1); run = clipped_circuit(8, 4, 0.2, measure); print(run.renyi, run.stab_len_dist)'
```

The command constructs one eight-site trajectory with four time steps, $p=0.2$, and the `measure` rule. `run.renyi` contains the half-chain entropy after each time step, including the initial value. `run.stab_len_dist` contains the final stabilizer-length distribution.

## Run the parameter sweep

The batch sweep runs many trajectories over sizes and measurement probabilities, averages their observables, and writes a compressed result dictionary.

1. In `runfile_classical.py`, choose `Ls`, `T`, `Ncirc`, `Ps`, and the measurement function passed to `clipped_circuit`.
2. Set `save_dir` to an existing writable output directory. Its checked-in value points to the former HPC filesystem.
3. From `classical/`, run `python3 runfile_classical.py`. For an HPC job, [`submit_classical_test.sh`](submit_classical_test.sh) submits the driver through Slurm and passes the array-task ID.

The checked-in sweep settings use `Ls=[32]`, `T=500` and `Ncirc=4`, with a broad probability grid and multiprocessing. Review the settings and expected runtime before launching the full sweep.

## Results and figures

The sweep dictionary contains `Ls`, `Ps`, `Nc`, `T`, `renyi`, `renyi_sq` and `stab_len_dist`. The entropy arrays have axes `(size, probability, time)` and time length `T + 1`. Stabilizer-length distributions are stored separately for each size.

[`Figures/plot_classical.py`](Figures/plot_classical.py) loads a named dictionary to plot entropy growth, steady-state entropy versus size, or stabilizer-length distributions. The HPC dictionaries used for the archived figures are absent from this checkout. The figures in [`Figures/`](Figures/) show exploratory results from several measurement variants. Their original data files are needed to reproduce the curves.

The base [README](../README.md) summarizes the thesis, and the [circuit guide](../circuit/README.md) describes the separate finite-dimensional simulations.
