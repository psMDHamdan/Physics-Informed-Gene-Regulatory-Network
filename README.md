# Physics-Informed Gene Regulatory Network (PINN-GRN)

> **Inference of Gene Regulatory Network Dynamics Using Physics-Informed Neural Networks**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/USER_NAME/REPO_NAME/actions/workflows/ci.yml/badge.svg)](https://github.com/USER_NAME/REPO_NAME/actions)

---

## Overview

This project implements a **Physics-Informed Neural Network (PINN)** for inferring Gene Regulatory Networks (GRNs) from time-series gene expression data. By embedding the governing ODE system directly into the neural network loss, the model:

- Learns continuous gene expression trajectories from sparse, noisy observations
- Simultaneously infers the interaction matrix **W** (the GRN)
- Leverages automatic differentiation — no numerical ODE discretisation
- Produces biologically interpretable results (activation/repression edges, degradation rates)

### Governing ODE

```
dx_i/dt = σ( Σ_j W_ij · x_j + b_i ) − γ_i · x_i
```

| Symbol | Meaning |
|--------|---------|
| `x_i` | Expression level of gene *i* |
| `W_ij` | Regulatory influence of gene *j* on gene *i* (+ = activation, − = repression) |
| `b_i` | Basal transcription rate |
| `γ_i` | Degradation rate (always positive) |
| `σ` | Sigmoid activation |

### Loss Function

```
L_total = L_data + λ · L_physics

L_data    = MSE( X̂(t_obs),  X_obs )
L_physics = MSE( dX̂/dt_autograd,  ODE_RHS(X̂, W, b, γ) )
```

---

## Project Structure

```
├── main.py                      # CLI entry point
├── setup.sh                     # Environment setup script
├── LICENSE                      # MIT License
├── README.md                    # This file
├── CONTRIBUTING.md              # Contribution guidelines
├── CODE_OF_CONDUCT.md           # Community standards
├── .gitignore                   # Files to ignore in Git
├── .github/
│   └── workflows/ci.yml         # GitHub Actions CI
├── configs/
│   └── default_config.yaml      # All hyperparameters
├── data/
│   ├── synthetic_grn_data.py    # Synthetic data generator
│   └── synthetic/               # Generated data files (ignored)
├── src/
│   ├── grn_model.py             # ODE system (NumPy + PyTorch)
│   ├── pinn.py                  # PINN neural network
│   ├── losses.py                # Data + physics loss
│   ├── train.py                 # Training loop
│   ├── inference.py             # Extract W → adjacency
│   ├── evaluate.py              # AUROC, AUPRC, F1
│   └── visualize.py             # All plots
├── notebooks/
│   └── demo.ipynb               # Step-by-step walkthrough
├── checkpoints/                 # Saved model weights (ignored)
└── results/                     # Output plots + metrics (ignored)
```

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Data

```bash
python main.py generate --n_genes 5 --n_timepoints 50 --noise 0.05
```

### 3. Train the PINN

```bash
python main.py train --epochs 3000 --lambda_physics 0.1
```

### 4. Evaluate Inferred Network

```bash
python main.py evaluate --threshold 0.1
```

### 5. Generate All Plots

```bash
python main.py visualize
```

---

## Output Files

| File | Description |
|------|-------------|
| `results/loss_curves.png` | Training data + physics loss over epochs |
| `results/expression_fit.png` | PINN continuous fit vs observed data |
| `results/network_graph.png` | Inferred GRN directed graph |
| `results/weight_heatmap.png` | Learned W vs ground truth W |
| `results/metrics.json` | AUROC, AUPRC, F1, Precision, Recall |
| `checkpoints/pinn_grn_best.pt` | Best model checkpoint |

---

## Key Hyperparameters

Edit `configs/default_config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_genes` | 5 | Number of genes |
| `hidden_layers` | [64,128,128,64] | PINN hidden architecture |
| `lambda_physics` | 0.1 | Physics residual weight |
| `epochs` | 3000 | Training epochs |
| `lr` | 1e-3 | Adam learning rate |
| `n_collocation` | 1000 | Dense physics residual points |
| `threshold` | 0.1 | Edge inference threshold on |W| |

---

## Architecture

```
t (scalar) ──► [Linear+Tanh] × N ──► [Linear+Softplus] ──► X̂(t) (N_genes)
                                                                │
                                          autograd dX̂/dt       │
                                               │               │
                              L_physics = MSE(dX̂/dt, ODE_RHS(X̂,W,b,γ))
                                                                │
                              L_data = MSE(X̂(t_obs), X_obs)   │
                                                                │
                              L_total = L_data + λ · L_physics ◄┘
                                                  (backprop to W, b, γ, NN weights)
```

---

## References

- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). *Physics-informed neural networks.* Journal of Computational Physics.
- Chen, R. T. Q. et al. (2018). *Neural Ordinary Differential Equations.* NeurIPS.
- Papili Gao, N. et al. (2018). *SINCERITIES: inferring gene regulatory networks.* Bioinformatics.
