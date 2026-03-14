"""
grn_model.py
------------
Defines the Gene Regulatory Network (GRN) ODE system:

    dx_i/dt = sigma(sum_j W_ij * x_j + b_i) - gamma_i * x_i

where:
    W     : interaction matrix  (N x N), learnable
    b     : bias vector         (N,)    , learnable
    gamma : degradation rates   (N,)    , learnable (kept positive)
    sigma : sigmoid activation

This module is used both for synthetic data generation (via scipy)
and for computing the physics residual inside the PINN loss.
"""

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# NumPy / SciPy version  (used for synthetic data generation)
# ---------------------------------------------------------------------------

def grn_ode_numpy(t, x, W, b, gamma):
    """
    RHS of the GRN ODE for scipy.integrate.solve_ivp.

    Parameters
    ----------
    t     : float         (current time, not used explicitly — autonomous)
    x     : (N,) ndarray  current gene expression state
    W     : (N, N) ndarray interaction matrix
    b     : (N,)   ndarray bias
    gamma : (N,)   ndarray degradation rates (positive)

    Returns
    -------
    dxdt : (N,) ndarray
    """
    activation = 1.0 / (1.0 + np.exp(-(W @ x + b)))   # sigmoid
    dxdt = activation - gamma * x
    return dxdt


# ---------------------------------------------------------------------------
# PyTorch version  (used inside the PINN for the physics residual)
# ---------------------------------------------------------------------------

def grn_ode_torch(x, W, b, gamma):
    """
    RHS of the GRN ODE — differentiable PyTorch version.

    Parameters
    ----------
    x     : (batch, N) or (N,) tensor  gene expression at a set of times
    W     : (N, N) tensor
    b     : (N,)   tensor
    gamma : (N,)   tensor (will be softplus-transformed to stay positive)

    Returns
    -------
    dxdt : same shape as x
    """
    gamma_pos = torch.nn.functional.softplus(gamma)      # ensure > 0
    activation = torch.sigmoid(x @ W.T + b)             # (batch, N)
    dxdt = activation - gamma_pos * x
    return dxdt


# ---------------------------------------------------------------------------
# Ground-truth GRN generator
# ---------------------------------------------------------------------------

class GRNGroundTruth:
    """
    Generates a synthetic GRN and simulates expression time-series.

    Parameters
    ----------
    n_genes   : int
    sparsity  : float in (0,1)  — fraction of possible edges to include
    seed      : int             — random seed for reproducibility
    """

    def __init__(self, n_genes: int = 5, sparsity: float = 0.4, seed: int = 42):
        self.n_genes = n_genes
        self.sparsity = sparsity
        self.rng = np.random.RandomState(seed)
        self._build_parameters()

    def _build_parameters(self):
        N = self.n_genes
        rng = self.rng

        # Sparse adjacency mask
        mask = (rng.rand(N, N) < self.sparsity).astype(float)
        np.fill_diagonal(mask, 0)                        # no self-loops in W

        # Edge weights in [-2, 2] (positive = activation, negative = repression)
        W_raw = rng.uniform(-2.0, 2.0, size=(N, N))
        self.W = (W_raw * mask).astype(np.float32)
        self.b = rng.uniform(-0.5, 0.5, size=N).astype(np.float32)
        self.gamma = rng.uniform(0.5, 1.5, size=N).astype(np.float32)

        # Binary adjacency for evaluation
        self.adjacency = (np.abs(self.W) > 0).astype(int)

    def simulate(self, t_span, n_timepoints: int = 50, noise_std: float = 0.05):
        """
        Simulate gene expression via scipy solve_ivp.

        Returns
        -------
        t_obs : (T,)   time points
        X_obs : (T, N) noisy expression data
        X_true: (T, N) clean expression data
        """
        from scipy.integrate import solve_ivp

        T_start, T_end = t_span
        x0 = self.rng.rand(self.n_genes).astype(np.float32)
        t_eval = np.linspace(T_start, T_end, n_timepoints)

        sol = solve_ivp(
            fun=grn_ode_numpy,
            t_span=(T_start, T_end),
            y0=x0,
            method="RK45",
            t_eval=t_eval,
            args=(self.W, self.b, self.gamma),
            rtol=1e-6,
            atol=1e-8,
        )

        if not sol.success:
            raise RuntimeError(f"ODE integration failed: {sol.message}")

        X_true = sol.y.T.astype(np.float32)             # (T, N)
        noise = self.rng.normal(0, noise_std, X_true.shape).astype(np.float32)
        X_obs = np.clip(X_true + noise, 0.0, None)      # expression ≥ 0

        return t_eval.astype(np.float32), X_obs, X_true
