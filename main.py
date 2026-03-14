"""
main.py
-------
CLI entry point for the Physics-Informed GRN project.

Commands
--------
    generate    — Generate synthetic GRN time-series data
    train       — Train the PINN model
    evaluate    — Evaluate inferred network vs ground truth
    visualize   — Generate all visualisation plots

Examples
--------
    python main.py generate --n_genes 5 --n_timepoints 50 --noise 0.05
    python main.py train --config configs/default_config.yaml --epochs 2000
    python main.py evaluate --threshold 0.1
    python main.py visualize
"""

import argparse
import os
import sys
import yaml
import numpy as np
import torch


# ─── Helpers ────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/default_config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_device(prefer_gpu: bool = True) -> str:
    if prefer_gpu and torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ─── Subcommand: generate ────────────────────────────────────────────────────

def cmd_generate(args):
    """Generate synthetic GRN expression data."""
    from src.grn_model import GRNGroundTruth
    import pandas as pd

    print(f"\n{'='*50}")
    print(f"  Generating Synthetic GRN Data")
    print(f"{'='*50}")
    print(f"  Genes:       {args.n_genes}")
    print(f"  Time points: {args.n_timepoints}")
    print(f"  Noise std:   {args.noise}")
    print(f"  Sparsity:    {args.sparsity}")
    print(f"  Seed:        {args.seed}")
    print()

    grn = GRNGroundTruth(n_genes=args.n_genes, sparsity=args.sparsity, seed=args.seed)
    t_obs, X_obs, X_true = grn.simulate(
        t_span=(args.t_start, args.t_end),
        n_timepoints=args.n_timepoints,
        noise_std=args.noise,
    )

    out = args.out_dir
    os.makedirs(out, exist_ok=True)

    gene_cols = [f"G{i+1}" for i in range(args.n_genes)]
    df = pd.DataFrame(X_obs, columns=gene_cols)
    df.insert(0, "time", t_obs)
    df.to_csv(os.path.join(out, "expression_data.csv"), index=False)

    np.save(os.path.join(out, "ground_truth_W.npy"),     grn.W)
    np.save(os.path.join(out, "ground_truth_adj.npy"),   grn.adjacency)
    np.save(os.path.join(out, "ground_truth_gamma.npy"), grn.gamma)
    np.save(os.path.join(out, "time_points.npy"),        t_obs)

    meta = dict(n_genes=args.n_genes, n_timepoints=args.n_timepoints,
                t_start=args.t_start, t_end=args.t_end,
                noise_std=args.noise, sparsity=args.sparsity, seed=args.seed,
                n_edges=int(grn.adjacency.sum()))
    with open(os.path.join(out, "metadata.yaml"), "w") as f:
        yaml.dump(meta, f, default_flow_style=False)

    print(f"  ✓ expression_data.csv   ({X_obs.shape[0]} x {X_obs.shape[1]})")
    print(f"  ✓ ground_truth_W.npy")
    print(f"  ✓ ground_truth_adj.npy  ({int(grn.adjacency.sum())} edges)")
    print(f"  ✓ ground truth gamma.npy")
    print(f"\n  Output → {out}")
    print(f"\n  Ground-truth adjacency:\n{grn.adjacency}\n")


# ─── Subcommand: train ───────────────────────────────────────────────────────

def cmd_train(args):
    """Train the PINN model on gene expression data."""
    print(f"\n{'='*50}")
    print(f"  Training PINN-GRN")
    print(f"{'='*50}")

    cfg = load_config(args.config)

    # Override config with CLI args
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.lr:
        cfg["training"]["lr"] = args.lr
    if args.lambda_physics is not None:
        cfg["training"]["lambda_physics"] = args.lambda_physics

    data_dir = args.data_dir
    device = get_device()
    print(f"  Device: {device}")
    print(f"  Epochs: {cfg['training']['epochs']}  |  λ_phys: {cfg['training']['lambda_physics']}")

    # Load data
    import pandas as pd
    df = pd.read_csv(os.path.join(data_dir, "expression_data.csv"))
    t_obs = torch.tensor(df["time"].values, dtype=torch.float32)
    X_obs = torch.tensor(df.drop(columns=["time"]).values, dtype=torch.float32)
    n_genes = X_obs.shape[1]
    print(f"  Loaded data: {X_obs.shape[0]} timepoints, {n_genes} genes\n")

    # Build model
    from src.pinn import PINN
    model = PINN(
        n_genes=n_genes,
        hidden_layers=cfg["model"]["hidden_layers"],
        activation=cfg["model"]["activation"],
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {total_params:,}")

    # Train
    from src.train import train
    history = train(model, t_obs, X_obs, cfg, run_name="pinn_grn", device=device)

    print("\n  Training complete!")
    print(f"  Final data loss:    {history['loss_data'][-1]:.6f}")
    print(f"  Final physics loss: {history['loss_physics'][-1]:.6f}")

    # Quick network summary
    from src.inference import summarise_network
    gene_names = [c for c in df.columns if c != "time"]
    summarise_network(model, gene_names=gene_names)


# ─── Subcommand: evaluate ────────────────────────────────────────────────────

def cmd_evaluate(args):
    """Evaluate the inferred GRN against ground truth."""
    print(f"\n{'='*50}")
    print(f"  Evaluating Inferred GRN")
    print(f"{'='*50}")

    cfg = load_config(args.config)
    device = get_device()
    data_dir = args.data_dir

    # Load data and rebuild model
    import pandas as pd
    df = pd.read_csv(os.path.join(data_dir, "expression_data.csv"))
    n_genes = df.shape[1] - 1

    from src.pinn import PINN
    from src.train import load_best_model
    model = PINN(n_genes=n_genes,
                 hidden_layers=cfg["model"]["hidden_layers"],
                 activation=cfg["model"]["activation"])
    model = load_best_model(model, cfg, run_name="pinn_grn", device=device)

    # Inference
    from src.inference import infer_network, get_edge_weights
    adj_inferred = infer_network(model, threshold=args.threshold, top_k=args.top_k)
    W_learned = get_edge_weights(model)

    # Ground truth
    adj_true_path = os.path.join(data_dir, "ground_truth_adj.npy")
    if os.path.exists(adj_true_path):
        adj_true = np.load(adj_true_path)
        from src.evaluate import evaluate_network, print_metrics
        metrics = evaluate_network(W_learned, adj_true, threshold=args.threshold)
        print_metrics(metrics)
        # Save metrics
        os.makedirs(cfg["results"]["output_dir"], exist_ok=True)
        import json
        metrics_path = os.path.join(cfg["results"]["output_dir"], "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump({k: (float(v) if not np.isnan(v) else None) for k, v in metrics.items()}, f, indent=2)
        print(f"  Metrics saved → {metrics_path}")
    else:
        print("  [!] No ground truth found — printing inferred adjacency only.")
        print(adj_inferred)


# ─── Subcommand: visualize ───────────────────────────────────────────────────

def cmd_visualize(args):
    """Generate all visualisation plots."""
    print(f"\n{'='*50}")
    print(f"  Generating Visualisations")
    print(f"{'='*50}")

    cfg = load_config(args.config)
    device = get_device()
    data_dir = args.data_dir
    out_dir = cfg["results"]["output_dir"]
    dpi = cfg["results"]["dpi"]

    import pandas as pd
    df = pd.read_csv(os.path.join(data_dir, "expression_data.csv"))
    t_obs = df["time"].values.astype(np.float32)
    X_obs = df.drop(columns=["time"]).values.astype(np.float32)
    gene_names = [c for c in df.columns if c != "time"]
    n_genes = len(gene_names)

    from src.pinn import PINN
    from src.train import load_best_model
    model = PINN(n_genes=n_genes,
                 hidden_layers=cfg["model"]["hidden_layers"],
                 activation=cfg["model"]["activation"])
    model = load_best_model(model, cfg, run_name="pinn_grn", device=device)
    model.to(device)

    from src.inference import infer_network, get_edge_weights
    from src.visualize import (
        plot_loss_curves, plot_expression_fit,
        plot_network_graph, plot_weight_heatmap,
    )

    # 1 — Loss curves
    loss_path = os.path.join(cfg["results"]["output_dir"], "loss_history.npz")
    if os.path.exists(loss_path):
        history = dict(np.load(loss_path))
        plot_loss_curves(history, os.path.join(out_dir, "loss_curves.png"), dpi)
    else:
        print("  [!] Loss history not found, skipping loss curve plot.")

    # 2 — Expression fit
    plot_expression_fit(model, t_obs, X_obs, gene_names=gene_names,
                        output_path=os.path.join(out_dir, "expression_fit.png"),
                        dpi=dpi, device=device)

    # 3 — Network graph
    adj_inferred = infer_network(model, threshold=args.threshold, top_k=args.top_k)
    W_learned = get_edge_weights(model)
    adj_true_path = os.path.join(data_dir, "ground_truth_adj.npy")
    adj_true = np.load(adj_true_path) if os.path.exists(adj_true_path) else None
    plot_network_graph(adj_inferred, W_learned, adj_true=adj_true,
                       gene_names=gene_names,
                       output_path=os.path.join(out_dir, "network_graph.png"), dpi=dpi)

    # 4 — Weight heatmap
    W_true = np.load(os.path.join(data_dir, "ground_truth_W.npy")) \
        if os.path.exists(os.path.join(data_dir, "ground_truth_W.npy")) else None
    plot_weight_heatmap(W_learned, W_true=W_true, gene_names=gene_names,
                        output_path=os.path.join(out_dir, "weight_heatmap.png"), dpi=dpi)

    print(f"\n  All plots saved to {out_dir}")


# ─── Argument parsing ────────────────────────────────────────────────────────

def build_parser():
    parser = argparse.ArgumentParser(
        prog="pinn-grn",
        description="Physics-Informed Gene Regulatory Network Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- generate ----
    p_gen = sub.add_parser("generate", help="Generate synthetic GRN data")
    p_gen.add_argument("--n_genes",      type=int,   default=5)
    p_gen.add_argument("--n_timepoints", type=int,   default=50)
    p_gen.add_argument("--t_start",      type=float, default=0.0)
    p_gen.add_argument("--t_end",        type=float, default=10.0)
    p_gen.add_argument("--noise",        type=float, default=0.05)
    p_gen.add_argument("--sparsity",     type=float, default=0.4)
    p_gen.add_argument("--seed",         type=int,   default=42)
    p_gen.add_argument("--out_dir",      type=str,   default="data/synthetic/")

    # ---- train ----
    p_tr = sub.add_parser("train", help="Train the PINN model")
    p_tr.add_argument("--config",          type=str,   default="configs/default_config.yaml")
    p_tr.add_argument("--data_dir",        type=str,   default="data/synthetic/")
    p_tr.add_argument("--epochs",          type=int,   default=None)
    p_tr.add_argument("--lr",             type=float, default=None)
    p_tr.add_argument("--lambda_physics",  type=float, default=None)

    # ---- evaluate ----
    p_ev = sub.add_parser("evaluate", help="Evaluate inferred network")
    p_ev.add_argument("--config",    type=str,   default="configs/default_config.yaml")
    p_ev.add_argument("--data_dir",  type=str,   default="data/synthetic/")
    p_ev.add_argument("--threshold", type=float, default=0.1)
    p_ev.add_argument("--top_k",     type=int,   default=None)

    # ---- visualize ----
    p_vi = sub.add_parser("visualize", help="Generate all plots")
    p_vi.add_argument("--config",    type=str,   default="configs/default_config.yaml")
    p_vi.add_argument("--data_dir",  type=str,   default="data/synthetic/")
    p_vi.add_argument("--threshold", type=float, default=0.1)
    p_vi.add_argument("--top_k",     type=int,   default=None)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    cmd_map = {
        "generate": cmd_generate,
        "train":    cmd_train,
        "evaluate": cmd_evaluate,
        "visualize":cmd_visualize,
    }
    cmd_map[args.command](args)


if __name__ == "__main__":
    main()
