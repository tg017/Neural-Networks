# BTP Research: Zero-Cost NAS & Pareto-Aware Hardware Calibration

This repository contains foundational PyTorch exercises and experiments leading up to **Pareto-Aware Hardware Calibration** for multi-objective zero-cost Neural Architecture Search (NAS).

## Project Structure

```text
.
├── configs/            # Experiment configuration files (JSON/YAML)
├── notebooks/          # Interactive Jupyter notebooks for Colab / Kaggle
├── results/            # Saved CSV logs and diagnostic plots
├── src/                # Reusable Python modules (models, utils, proxies, metrics)
├── tests/              # Lightweight unit tests
├── .gitignore
├── requirements.txt
└── README.md
```

## Roadmap
1. **Exercise 1:** PyTorch neural network experimentation (MLPs, CNNs, parameter/shape/gradient inspection, weight initializations, CIFAR-10 GPU baseline).
2. **Exercise 2:** Zero-cost proxies (`GradNorm`, `SynFlow`, `NASWOT`) and sensitivity to depth, width, parameters, and initialization.
3. **Exercise 3:** Statistical analysis of proxy scores (Spearman/Kendall $\tau$, ECDFs, FLOPs correlation, conditional vs. global rankings).
4. **Exercise 4:** Small NAS experiment $\rightarrow$ `NAS-Bench-201` & `HW-NAS-Bench` integration.

## Running on Google Colab / Kaggle
1. Push this repository to GitHub (or upload as a `.zip`).
2. Open `notebooks/00_colab_kaggle_setup.ipynb` in Colab or Kaggle with a **GPU runtime** enabled.
3. Clone the repo and run the notebooks in `notebooks/`.
