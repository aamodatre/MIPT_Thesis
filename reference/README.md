# Reference Clifford simulations

This directory contains the qubit reference implementation and notebook used to develop and compare stabilizer-circuit calculations.

- [`Li_Chen_Fisher.ipynb`](Li_Chen_Fisher.ipynb) explores the qubit circuit and imports `clifford_main.py` for Clifford gates, stabilizer updates and entanglement observables.
- [`clifford_main.py`](clifford_main.py) contains the main implementation, including unitary application, measurement, entropy, mutual information and clipping routines. The Clifford-generation method follows work by Lavasani, Alavirad and Barkeshli ([arXiv:2004.07243](https://arxiv.org/abs/2004.07243)).
- The `debug_*.py` files contain debugging and qudit-generation variants. Read the notebook and the selected implementation together when tracing a calculation.
- [`Random_Clifford_Unitaries_data/`](Random_Clifford_Unitaries_data/) contains binary one- and two-qubit Clifford tables, `Unitaries1.npy` and `Unitaries2.npy`.

To reproduce the notebook calculation, use `reference/` as the working directory. The code loads gate tables from `./Random_Clifford_Unitaries_data/`. One alternative notebook cell refers to `../scratch/cliff2_new.npy`, which is not included in this checkout. The notebook checkpoint is an earlier copy.

See the [circuit guide](../circuit/README.md) for the thesis simulation workflows and the base [README](../README.md) for the thesis summary.