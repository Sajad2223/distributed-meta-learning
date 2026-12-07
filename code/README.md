# Reproducing the zonal Per-PushPull project

Run these commands from the project root, which contains `code/`; output folders are created by the scripts. The Python scripts use fixed seeds. The reproduction environment used Python 3.13.5, NumPy 2.1.3, SciPy 1.15.3, scikit-learn 1.6.1, and Matplotlib 3.10.0. A TeX installation with `latexmk`, BibTeX, IEEEtran, TikZ, and the manuscript's packages is needed for the PDFs.

To generate results, install those four Python libraries in your environment and run the following commands. The agricultural experiments use up to 12 worker processes. Runtime and last-digit rounding depend on the machine and numerical libraries.

```sh
python3 code/neff_study.py families
python3 code/neff_study.py simulate
python3 code/neff_study.py sparse
python3 code/neff_study.py balance
python3 code/run_experiments.py all
python3 code/progress_experiments.py all
python3 code/make_figures.py
```

| Command | Output |
|---|---|
| `neff_study.py families` | Graph-family efficiencies in Figure 2 |
| `neff_study.py simulate` | Quadratic steady-state simulations in Table II. The effective stepsize is the mean drift stepsize over the measurement window. |
| `neff_study.py sparse` | Table III. The spectral norm and imbalances use maxima over all 500 generated graphs. The effective size uses the first 200 steps with a 300-step backward tail. |
| `neff_study.py balance` | Prints the dense-graph diagnostic values quoted in Section VI-A. |
| `run_experiments.py all` | Final agroclimatic experiments for Tables IV–V, Figures 3–6, and the field-scale soil comparison. An individual run accepts `main`, `roughsoil`, `sweep`, `floor`, `coldstart`, or `network`. |
| `progress_experiments.py all` | Earlier reports' pilot, pairwise gradient measurements, and zoning sweep on separate seeds. |
| `make_figures.py` | Reads `code/results/*.json`, writes plot PDFs under `paper/figs/` and table rows under `paper/tables/`, and prints summary statistics. The Figure 1 diagram is in `paper/figs/system_tikz.tex`. |

`agri_benchmark.py` implements the generative model, neural network, gradient calculations, network updates, and zoning. Table V assigns each new farm to the zone with the smallest mean covariate distance to training members. Distances use the training farms' covariate standard deviations. The hindsight comparison uses test errors for selection and serves as a reference.

This source snapshot does not include saved experiment JSON or manuscript files. Run the numerical experiments before make_figures.py. Figure and table output directories are created as needed.
