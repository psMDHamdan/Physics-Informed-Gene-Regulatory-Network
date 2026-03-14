"""
visualize.py
------------
Visualisation utilities for the Physics-Informed GRN project.

Generates and saves:
    results/loss_curves.png       — training loss breakdown
    results/expression_fit.png    — PINN fit vs observed data per gene
    results/network_graph.png     — inferred GRN as a directed graph
    results/weight_heatmap.png    — learned W vs ground-truth W side-by-side
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import networkx as nx
import torch

# ---- Shared aesthetics -------------------------------------------------
PALETTE = {
    "data":    "#4C9BE8",
    "physics": "#E8694C",
    "total":   "#6ECC6E",
    "obs":     "#555",
    "fit":     "#E8694C",
}
FONT = {"family": "DejaVu Sans", "size": 11}
plt.rcParams.update({
    "font.family": FONT["family"],
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save(fig, path, dpi=150):
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")


# -----------------------------------------------------------------------
def plot_loss_curves(history: dict, output_path: str = "results/loss_curves.png", dpi=150):
    """
    Plot total, data, and physics losses over training epochs.
    """
    epochs = np.arange(1, len(history["loss_total"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("PINN Training Loss Curves", fontsize=14, fontweight="bold", y=1.02)

    # Left: all curves on linear scale
    ax = axes[0]
    ax.plot(epochs, history["loss_total"],   color=PALETTE["total"],   lw=1.5, label="Total")
    ax.plot(epochs, history["loss_data"],    color=PALETTE["data"],    lw=1.5, label="Data (L_data)")
    ax.plot(epochs, history["loss_physics"], color=PALETTE["physics"],  lw=1.5, label=r"Physics (L$_{phys}$)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("Linear Scale"); ax.legend(frameon=False)

    # Right: log scale to expose convergence
    ax = axes[1]
    ax.semilogy(epochs, history["loss_total"],   color=PALETTE["total"],   lw=1.5, label="Total")
    ax.semilogy(epochs, history["loss_data"],    color=PALETTE["data"],    lw=1.5, label="Data")
    ax.semilogy(epochs, history["loss_physics"], color=PALETTE["physics"],  lw=1.5, label="Physics")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (log)")
    ax.set_title("Log Scale"); ax.legend(frameon=False)

    fig.tight_layout()
    save(fig, output_path, dpi)


# -----------------------------------------------------------------------
def plot_expression_fit(
    model,
    t_obs: np.ndarray,
    X_obs: np.ndarray,
    t_dense: np.ndarray = None,
    gene_names=None,
    output_path: str = "results/expression_fit.png",
    dpi=150,
    device="cpu",
):
    """
    Plot observed expression data vs PINN continuous fit for each gene.
    """
    model.eval()
    n_genes = X_obs.shape[1]
    if gene_names is None:
        gene_names = [f"Gene {i+1}" for i in range(n_genes)]
    if t_dense is None:
        t_dense = np.linspace(t_obs.min(), t_obs.max(), 300)

    t_tensor = torch.tensor(t_dense, dtype=torch.float32).to(device)
    with torch.no_grad():
        X_pred = model(t_tensor).cpu().numpy()               # (300, N)

    ncols = min(n_genes, 3)
    nrows = int(np.ceil(n_genes / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    fig.suptitle("PINN Fit vs Observed Expression", fontsize=14, fontweight="bold", y=1.01)

    colors = plt.cm.tab10.colors
    for i in range(n_genes):
        ax = axes[i // ncols][i % ncols]
        ax.scatter(t_obs, X_obs[:, i], s=20, color=colors[i % 10],
                   label="Observed", zorder=3, alpha=0.8)
        ax.plot(t_dense, X_pred[:, i], color=colors[i % 10], lw=2,
                label="PINN fit", alpha=0.9)
        ax.set_title(gene_names[i], fontsize=11)
        ax.set_xlabel("Time")
        ax.set_ylabel("Expression")
        ax.legend(frameon=False, fontsize=8)

    # Hide unused axes
    for idx in range(n_genes, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.tight_layout()
    save(fig, output_path, dpi)


# -----------------------------------------------------------------------
def plot_network_graph(
    adj_inferred: np.ndarray,
    W_learned: np.ndarray,
    adj_true: np.ndarray = None,
    gene_names=None,
    output_path: str = "results/network_graph.png",
    dpi=150,
):
    """
    Draw the inferred GRN as a directed graph.
    Edge colour: blue = activation (W>0), red = repression (W<0).
    Edge width ∝ |W_ij|.
    If adj_true is given, also plot the ground-truth network side-by-side.
    """
    n_genes = adj_inferred.shape[0]
    if gene_names is None:
        gene_names = [f"G{i+1}" for i in range(n_genes)]

    def build_graph(adj, W):
        G = nx.DiGraph()
        G.add_nodes_from(range(n_genes))
        for i in range(n_genes):
            for j in range(n_genes):
                if adj[i, j]:
                    G.add_edge(j, i, weight=W[i, j])   # j → i  (j regulates i)
        return G

    ncols = 2 if adj_true is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    layout = nx.circular_layout(nx.complete_graph(n_genes))
    node_labels = {i: gene_names[i] for i in range(n_genes)}

    def draw_grn(ax, adj, W, title):
        G = build_graph(adj, W)
        edges = list(G.edges(data=True))
        edge_colors = ["#4C9BE8" if e[2]["weight"] > 0 else "#E8694C" for e in edges]
        edge_widths = [min(abs(e[2]["weight"]) * 2 + 0.5, 5) for e in edges]

        nx.draw_networkx_nodes(G, layout, ax=ax, node_size=700,
                               node_color="#2B2B3B", alpha=0.9)
        nx.draw_networkx_labels(G, layout, labels=node_labels, ax=ax,
                                font_color="white", font_size=10, font_weight="bold")
        if edges:
            nx.draw_networkx_edges(G, layout, ax=ax,
                                   edge_color=edge_colors, width=edge_widths,
                                   arrows=True, arrowsize=20,
                                   connectionstyle="arc3,rad=0.1",
                                   alpha=0.85)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
        ax.set_facecolor("#F9F9F9")
        ax.axis("off")

    draw_grn(axes[0], adj_inferred, W_learned, "Inferred GRN (PINN)")
    if adj_true is not None:
        W_true_binary = adj_true.astype(float)
        draw_grn(axes[1], adj_true, W_true_binary, "Ground Truth GRN")

    # Legend
    from matplotlib.patches import Patch
    legend_el = [
        Patch(facecolor="#4C9BE8", label="Activation (+)"),
        Patch(facecolor="#E8694C", label="Repression (−)"),
    ]
    axes[0].legend(handles=legend_el, loc="upper right", frameon=False, fontsize=9)

    fig.tight_layout()
    save(fig, output_path, dpi)


# -----------------------------------------------------------------------
def plot_weight_heatmap(
    W_learned: np.ndarray,
    W_true: np.ndarray = None,
    gene_names=None,
    output_path: str = "results/weight_heatmap.png",
    dpi=150,
):
    """
    Heatmap of learned W (and optionally ground-truth W side-by-side).
    """
    n_genes = W_learned.shape[0]
    if gene_names is None:
        gene_names = [f"G{i+1}" for i in range(n_genes)]

    ncols = 2 if W_true is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols + 1, 4))
    if ncols == 1:
        axes = [axes]

    vmax = max(np.abs(W_learned).max(), np.abs(W_true).max() if W_true is not None else 0)
    cmap = "RdBu_r"

    def draw_hm(ax, W, title):
        sns.heatmap(
            W,
            ax=ax,
            cmap=cmap,
            center=0,
            vmin=-vmax, vmax=vmax,
            annot=True, fmt=".2f",
            annot_kws={"size": 9},
            xticklabels=gene_names,
            yticklabels=gene_names,
            linewidths=0.5,
            linecolor="#ddd",
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Regulator")
        ax.set_ylabel("Target")

    draw_hm(axes[0], W_learned, "Learned W (PINN)")
    if W_true is not None:
        draw_hm(axes[1], W_true, "Ground Truth W")

    fig.tight_layout()
    save(fig, output_path, dpi)
