"""
pinn.py
-------
Physics-Informed Neural Network for GRN inference.

Architecture
------------
  Input  : scalar time  t  →  (1,)
  Hidden : configurable MLP with tanh activations
  Output : gene expression X̂(t)  →  (N_genes,)

Learnable parameters (beyond NN weights):
  W     : (N, N)  interaction matrix
  b     : (N,)    bias
  gamma : (N,)    degradation rates  (softplus-transformed → positive)
"""

import torch
import torch.nn as nn
import numpy as np


class PINN(nn.Module):
    """
    Physics-Informed Neural Network for gene regulatory network inference.

    Parameters
    ----------
    n_genes       : int   — number of genes (output dimension)
    hidden_layers : list  — sizes of hidden layers, e.g. [64, 128, 128, 64]
    activation    : str   — 'tanh' | 'silu' | 'relu'
    """

    # ------------------------------------------------------------------
    def __init__(
        self,
        n_genes: int,
        hidden_layers: list = None,
        activation: str = "tanh",
    ):
        super().__init__()

        if hidden_layers is None:
            hidden_layers = [64, 128, 128, 64]

        self.n_genes = n_genes

        # ---- Activation factory -----------------------------------------
        _act_map = {"tanh": nn.Tanh, "silu": nn.SiLU, "relu": nn.ReLU}
        Act = _act_map.get(activation, nn.Tanh)

        # ---- MLP backbone -----------------------------------------------
        layers = []
        in_dim = 1
        for h in hidden_layers:
            layers += [nn.Linear(in_dim, h), Act()]
            in_dim = h
        layers += [nn.Linear(in_dim, n_genes), nn.Softplus()]   # X̂ ≥ 0
        self.net = nn.Sequential(*layers)

        # ---- Learnable GRN parameters -----------------------------------
        # W: interaction matrix (N x N)
        self.W = nn.Parameter(torch.zeros(n_genes, n_genes))
        nn.init.xavier_normal_(self.W.data, gain=0.5)

        # b: bias
        self.b = nn.Parameter(torch.zeros(n_genes))

        # gamma: degradation rates (will be passed through softplus in ODE)
        self.log_gamma = nn.Parameter(torch.zeros(n_genes))   # softplus(log_γ) > 0

        # Weight initialisation for the MLP
        self.apply(self._init_weights)

    # ------------------------------------------------------------------
    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight, gain=1.0)
            nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        t : (batch,) or (batch, 1)  — time values

        Returns
        -------
        X_hat : (batch, N_genes)  — predicted gene expression
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)                   # (batch, 1)
        return self.net(t)                        # (batch, N_genes)

    # ------------------------------------------------------------------
    def get_physics_params(self):
        """Return W, b, gamma (all positive) for ODE RHS computation."""
        W = self.W
        b = self.b
        gamma = torch.nn.functional.softplus(self.log_gamma)
        return W, b, gamma

    # ------------------------------------------------------------------
    def get_adjacency(self, threshold: float = 0.1, top_k: int = None):
        """
        Extract binary inferred GRN adjacency matrix.

        Parameters
        ----------
        threshold : float   — |W_ij| > threshold → edge exists
        top_k     : int     — if set, keep only top-k strongest edges

        Returns
        -------
        adj : (N, N) numpy int array
        """
        W_np = self.W.detach().cpu().numpy()

        if top_k is not None:
            abs_w = np.abs(W_np)
            flat = abs_w.flatten()
            kth = np.sort(flat)[-min(top_k, len(flat))]
            adj = (abs_w >= kth).astype(int)
        else:
            adj = (np.abs(W_np) > threshold).astype(int)

        np.fill_diagonal(adj, 0)
        return adj
