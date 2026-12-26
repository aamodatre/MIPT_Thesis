# Scratch calculations and gate generation

This directory contains exploratory implementations and programs for generating Clifford gate sets and X/Z maps used by the [`circuit` simulations](../circuit/README.md). The generated data files are absent because of their storage requirements. The scripts can regenerate them, but their output paths still point to the former HPC environment.
## Clifford gate generation

- [`cliff_group.py`](cliff_group.py) generates qubit Clifford gates and saves `cliff2.npy` when run as a script.
- [`cliff_Alg_Ali/qudit_clifford_main.py`](cliff_Alg_Ali/qudit_clifford_main.py) takes the local dimension and number of qudits as command-line arguments. It generates a Clifford set and writes an LZMA-compressed pickle named `cliff_d{q}_n{n}_Alg_Ali.xz`.
- [`cliff_Alg_Iter/qudit_cliff_group_LoopAlg.py`](cliff_Alg_Iter/qudit_cliff_group_LoopAlg.py) is an iterative alternative for constructing qudit Clifford gates on-the-fly. Its main block includes examples for saving generated tables.
- [`qudit_basic.py`](qudit_basic.py) contains lower-level qudit Pauli, Clifford, and clipping operations. `basic.py` and `basic-backup.py` are earlier qubit explorations.

## X/Z maps

[`XZ_maps/generate_cliff_maps.py`](XZ_maps/generate_cliff_maps.py) takes a prime local dimension as a command-line argument and generates the two-site X/Z maps used by the dynamic qudit simulator. It writes an LZMA-compressed pickle named `xzmaps_d{q}_n2.xz`. The output path is currently hard-coded to the former HPC filesystem. `random_speed_comparison_iter.py` and `random_speed_comparison_numpy.py` compare two map-generation approaches.

The dynamic simulation needs both a one-site Clifford file and a two-site X/Z map file. See [`circuit/README.md`](../circuit/README.md) for their required formats and the run sequence. Before generating them on another machine, update the output paths and check available storage. Clifford sets grow rapidly with dimension and can take substantial time and memory to generate.

Other files such as [`test_qudit.py`](test_qudit.py) and [`cliff_Alg_Iter/`](cliff_Alg_Iter/) are exploratory checks and algorithm variants. They are research artifacts, not a unified command-line package.
