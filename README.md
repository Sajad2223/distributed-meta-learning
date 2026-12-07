# Distributed Meta-Learning

Python experiments studying communication topology, distributed meta-learning and spatial agricultural zoning. Synthetic benchmarks compare network mixing, learning trajectories and zone construction.

## Getting started

Python with the dependencies documented in code/README.md and code/requirements.txt when present. Numerical experiments use NumPy, SciPy and Matplotlib.

Run from the repository root:

```sh
python -m pip install -r requirements.txt
python code/neff_study.py --help
```

## Project structure

`code/neff_study.py` studies effective network size. `agri_benchmark.py`, `run_experiments.py` and `progress_experiments.py` implement the benchmarks. `make_figures.py` generates tables and plots.

## Configuration

The included benchmarks use synthetic agricultural data. Set topology, learning and zoning parameters in the study scripts, run the experiments, and use `make_figures.py` for plots and tables.
