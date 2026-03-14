"""
inference.py
------------
Post-training GRN inference: extract, threshold, and analyse
the learned interaction matrix W from a trained PINN.
"""

import numpy as np
import torch

from src.pinn import PINN


def infer_network(
    model: PINN,
    threshold: float = 0.1,
    top_k: int = None,
) -> np.ndarray:
    """
    Extract binary adjacency matrix from trained PINN.

    Parameters
    ----------
    model     : trained PINN
    threshold : |W_ij| > threshold → edge exists (used if top_k is None)
    top_k     : keep only top-k strongest edges (ignores threshold)

    Returns
    -------
    adj : (N, N) int array
    """
    model.eval()
    with torch.no_grad():
        W = model.W.detach().cpu().numpy()

    if top_k is not None:
        abs_w = np.abs(W)
        flat_sorted = np.sort(abs_w.flatten())[::-1]
        kth_val = flat_sorted[min(top_k, len(flat_sorted)) - 1]
        adj = (abs_w >= kth_val).astype(int)
    else:
        adj = (np.abs(W) > threshold).astype(int)

    np.fill_diagonal(adj, 0)
    return adj


def get_edge_weights(model: PINN) -> np.ndarray:
    """Return the raw (non-thresholded) W matrix."""
    model.eval()
    with torch.no_grad():
        return model.W.detach().cpu().numpy()


def get_degradation_rates(model: PINN) -> np.ndarray:
    """Return inferred degradation rates (softplus-transformed)."""
    model.eval()
    with torch.no_grad():
        return torch.nn.functional.softplus(model.log_gamma).detach().cpu().numpy()


def summarise_network(model: PINN, gene_names=None):
    """Print a human-readable summary of the inferred network."""
    N = model.n_genes
    W = get_edge_weights(model)
    gamma = get_degradation_rates(model)

    if gene_names is None:
        gene_names = [f"G{i+1}" for i in range(N)]

    print("\n=== Inferred GRN Summary ===")
    print(f"Genes        : {', '.join(gene_names)}")
    print(f"Degradation γ: {np.round(gamma, 4)}")
    print("\nInteraction matrix W (rows = targets, cols = regulators):")
    header = "        " + "  ".join(f"{g:>6}" for g in gene_names)
    print(header)
    for i, target in enumerate(gene_names):
        row = "  ".join(f"{W[i, j]:+6.3f}" for j in range(N))
        print(f"  {target:>4}  {row}")
    print()
