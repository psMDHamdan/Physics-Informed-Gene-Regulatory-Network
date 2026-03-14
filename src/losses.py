"""
losses.py
---------
Two-component PINN loss function:

    L_total = L_data + lambda_physics * L_physics

    L_data    = MSE( X̂(t_obs),  X_obs )
    L_physics = MSE( dX̂/dt_autograd,  f(X̂, W, b, γ) )

The physics residual uses automatic differentiation (torch.autograd.grad)
to compute dX̂/dt with respect to the input time t.
"""

import torch
import torch.nn as nn


def compute_data_loss(model, t_obs: torch.Tensor, X_obs: torch.Tensor) -> torch.Tensor:
    """
    Mean squared error between network prediction and observed data.

    Parameters
    ----------
    model  : PINN
    t_obs  : (T,)  observed time points
    X_obs  : (T, N_genes) observed expression values

    Returns
    -------
    loss : scalar tensor
    """
    X_pred = model(t_obs)                                   # (T, N)
    return nn.functional.mse_loss(X_pred, X_obs)


def compute_physics_loss(
    model,
    t_colloc: torch.Tensor,
) -> torch.Tensor:
    """
    Physics residual loss: penalises violation of the GRN ODE.

        residual_i = dX̂_i/dt  -  [sigma(W X̂ + b) - γ X̂]_i

    Derivatives are computed via torch.autograd — no numerical
    differentiation is involved.

    Parameters
    ----------
    model    : PINN
    t_colloc : (M,)  collocation time points (requires_grad must be True)

    Returns
    -------
    loss : scalar tensor
    """
    from src.grn_model import grn_ode_torch

    t_c = t_colloc.requires_grad_(True)
    X_hat = model(t_c)                                     # (M, N)

    # Compute dX̂/dt for each gene jointly
    # We need d(X_hat[:, i])/dt for all i — sum trick for scalar output
    dXdt = torch.zeros_like(X_hat)
    for i in range(X_hat.shape[1]):
        grad_out = torch.autograd.grad(
            outputs=X_hat[:, i].sum(),
            inputs=t_c,
            create_graph=True,
            retain_graph=True,
        )[0]                                               # (M, 1)
        dXdt[:, i] = grad_out.squeeze(-1)

    # ODE RHS with current learnable parameters
    W, b, gamma = model.get_physics_params()
    rhs = grn_ode_torch(X_hat, W, b, gamma)                # (M, N)

    residual = dXdt - rhs                                  # (M, N)
    return (residual ** 2).mean()


def total_loss(
    model,
    t_obs: torch.Tensor,
    X_obs: torch.Tensor,
    t_colloc: torch.Tensor,
    lambda_physics: float = 0.1,
):
    """
    Combined data + physics loss.

    Returns
    -------
    loss_total, loss_data, loss_physics  — all scalar tensors
    """
    l_data = compute_data_loss(model, t_obs, X_obs)
    l_phys = compute_physics_loss(model, t_colloc)
    l_total = l_data + lambda_physics * l_phys
    return l_total, l_data, l_phys
