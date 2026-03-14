"""
train.py
--------
Training loop for the Physics-Informed GRN model.

Saves:
    checkpoints/<run_name>_best.pt   — best model weights
    results/loss_history.npz         — loss curves for plotting
"""

import os
import time
import numpy as np
import torch
from tqdm import tqdm

from src.pinn import PINN
from src.losses import total_loss


def build_optimizer_and_scheduler(model: PINN, cfg: dict):
    """Create Adam optimizer and optional LR scheduler."""
    opt = torch.optim.Adam(model.parameters(), lr=cfg["training"]["lr"])

    sched_type = cfg["training"].get("lr_scheduler", "none")
    if sched_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=cfg["training"]["epochs"],
            eta_min=cfg["training"]["lr"] * 1e-3,
        )
    elif sched_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            opt,
            step_size=cfg["training"]["lr_step_size"],
            gamma=cfg["training"]["lr_gamma"],
        )
    else:
        scheduler = None

    return opt, scheduler


def train(
    model: PINN,
    t_obs: torch.Tensor,
    X_obs: torch.Tensor,
    cfg: dict,
    run_name: str = "pinn_grn",
    device: str = "cpu",
):
    """
    Full training loop.

    Parameters
    ----------
    model    : PINN instance
    t_obs    : (T,)    observed time points (tensor on device)
    X_obs    : (T, N)  observed expression data (tensor on device)
    cfg      : config dict loaded from default_config.yaml
    run_name : prefix for checkpoint filenames
    device   : 'cpu' | 'cuda'

    Returns
    -------
    history : dict with keys 'loss_total', 'loss_data', 'loss_physics'
    """
    model = model.to(device)
    t_obs = t_obs.to(device)
    X_obs = X_obs.to(device)

    tcfg = cfg["training"]
    epochs         = tcfg["epochs"]
    lambda_physics = tcfg["lambda_physics"]
    n_colloc       = tcfg["n_collocation"]
    clip_norm      = tcfg.get("clip_grad_norm", 1.0)
    ckpt_every     = tcfg.get("checkpoint_every", 500)
    ckpt_dir       = tcfg.get("checkpoint_dir", "checkpoints/")
    os.makedirs(ckpt_dir, exist_ok=True)

    t_min = float(t_obs.min())
    t_max = float(t_obs.max())

    opt, scheduler = build_optimizer_and_scheduler(model, cfg)

    history = {"loss_total": [], "loss_data": [], "loss_physics": []}
    best_loss = float("inf")
    best_ckpt = os.path.join(ckpt_dir, f"{run_name}_best.pt")

    start_time = time.time()

    pbar = tqdm(range(1, epochs + 1), desc="Training", unit="epoch")
    for epoch in pbar:
        model.train()
        opt.zero_grad()

        # Fresh collocation points sampled uniformly each epoch
        t_colloc = torch.rand(n_colloc, device=device) * (t_max - t_min) + t_min

        l_total, l_data, l_phys = total_loss(
            model, t_obs, X_obs, t_colloc, lambda_physics=lambda_physics
        )
        l_total.backward()

        if clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)

        opt.step()
        if scheduler is not None:
            scheduler.step()

        # Record
        history["loss_total"].append(l_total.item())
        history["loss_data"].append(l_data.item())
        history["loss_physics"].append(l_phys.item())

        # Save best checkpoint
        if l_total.item() < best_loss:
            best_loss = l_total.item()
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "loss": best_loss,
                    "cfg": cfg,
                },
                best_ckpt,
            )

        # Periodic checkpoints
        if epoch % ckpt_every == 0:
            ckpt_path = os.path.join(ckpt_dir, f"{run_name}_epoch{epoch}.pt")
            torch.save({"epoch": epoch, "model_state": model.state_dict()}, ckpt_path)

        # Progress bar update
        if epoch % 50 == 0 or epoch == 1:
            pbar.set_postfix(
                data=f"{l_data.item():.4f}",
                physics=f"{l_phys.item():.4f}",
                best=f"{best_loss:.4f}",
            )

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed:.1f}s  |  Best loss: {best_loss:.6f}")
    print(f"Best model saved → {best_ckpt}")

    # Convert to numpy for easy saving/plotting
    for k in history:
        history[k] = np.array(history[k])

    # Save loss history
    results_dir = cfg.get("results", {}).get("output_dir", "results/")
    os.makedirs(results_dir, exist_ok=True)
    np.savez(os.path.join(results_dir, "loss_history.npz"), **history)

    return history


def load_best_model(model: PINN, cfg: dict, run_name: str = "pinn_grn", device: str = "cpu"):
    """Load best checkpoint into model."""
    ckpt_dir = cfg["training"].get("checkpoint_dir", "checkpoints/")
    ckpt_path = os.path.join(ckpt_dir, f"{run_name}_best.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint from epoch {ckpt['epoch']}  (loss={ckpt['loss']:.6f})")
    return model
