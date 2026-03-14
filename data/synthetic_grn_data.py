"""
synthetic_grn_data.py
---------------------
CLI script to generate synthetic GRN time-series data.

Usage
-----
    python data/synthetic_grn_data.py \
        --n_genes 5 --n_timepoints 50 --noise 0.05 \
        --out_dir data/synthetic/

Output files
------------
    data/synthetic/expression_data.csv    — (T x N+1) with 'time' column
    data/synthetic/ground_truth_W.npy     — (N, N) interaction matrix
    data/synthetic/ground_truth_adj.npy   — (N, N) binary adjacency
    data/synthetic/ground_truth_gamma.npy — (N,) degradation rates
    data/synthetic/time_points.npy        — (T,) time array
    data/synthetic/metadata.yaml          — generation parameters
"""

import sys
import os

# Ensure project root is on path when called as script
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import argparse
import yaml
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic GRN time-series data."
    )
    parser.add_argument("--n_genes",      type=int,   default=5,    help="Number of genes")
    parser.add_argument("--n_timepoints", type=int,   default=50,   help="Number of time points")
    parser.add_argument("--t_start",      type=float, default=0.0,  help="Start time")
    parser.add_argument("--t_end",        type=float, default=10.0, help="End time")
    parser.add_argument("--noise",        type=float, default=0.05, help="Gaussian noise std")
    parser.add_argument("--sparsity",     type=float, default=0.4,  help="Edge sparsity in [0,1]")
    parser.add_argument("--seed",         type=int,   default=42,   help="Random seed")
    parser.add_argument("--out_dir",      type=str,   default="data/synthetic/", help="Output directory")
    args = parser.parse_args()

    from src.grn_model import GRNGroundTruth

    print("Generating synthetic GRN data...")
    print(f"  Genes={args.n_genes}  T={args.n_timepoints}  noise={args.noise}  sparsity={args.sparsity}")

    grn = GRNGroundTruth(n_genes=args.n_genes, sparsity=args.sparsity, seed=args.seed)
    t_obs, X_obs, X_true = grn.simulate(
        t_span=(args.t_start, args.t_end),
        n_timepoints=args.n_timepoints,
        noise_std=args.noise,
    )

    os.makedirs(args.out_dir, exist_ok=True)

    # Expression CSV  (time + gene columns)
    gene_cols = [f"G{i+1}" for i in range(args.n_genes)]
    df = pd.DataFrame(X_obs, columns=gene_cols)
    df.insert(0, "time", t_obs)
    csv_path = os.path.join(args.out_dir, "expression_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"  Saved expression data → {csv_path}")

    # Ground truth arrays
    np.save(os.path.join(args.out_dir, "ground_truth_W.npy"),     grn.W)
    np.save(os.path.join(args.out_dir, "ground_truth_adj.npy"),   grn.adjacency)
    np.save(os.path.join(args.out_dir, "ground_truth_gamma.npy"), grn.gamma)
    np.save(os.path.join(args.out_dir, "time_points.npy"),        t_obs)

    # Metadata
    meta = {
        "n_genes":      args.n_genes,
        "n_timepoints": args.n_timepoints,
        "t_start":      args.t_start,
        "t_end":        args.t_end,
        "noise_std":    args.noise,
        "sparsity":     args.sparsity,
        "seed":         args.seed,
        "n_edges":      int(grn.adjacency.sum()),
    }
    with open(os.path.join(args.out_dir, "metadata.yaml"), "w") as f:
        yaml.dump(meta, f, default_flow_style=False)

    print(f"  Ground-truth edges: {grn.adjacency.sum()}")
    print(f"  Adjacency matrix:\n{grn.adjacency}")
    print("Done!")


if __name__ == "__main__":
    main()
