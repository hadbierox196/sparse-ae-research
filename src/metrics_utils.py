"""
metrics_utils.py — Three metric functions for the sparsity sweep.

Metrics
-------
1. gabor_r2_stats    — Gabor-fit R² distribution across dictionary atoms
                       (wraps gabor_utils.batch_gabor_r2)
2. geometric_spread  — Mean pairwise cosine distance between dictionary atoms
3. efficiency_proxy  — (1 − MSE_norm) / mean_activation_density

All functions return dicts with 'value', 'mean', 'std' for consistent logging.
"""

from __future__ import annotations

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Metric 1: Gabor R² distribution (wrapper — full logic in gabor_utils.py)
# ---------------------------------------------------------------------------

def gabor_r2_stats(
    dictionary: np.ndarray,
    patch_size: int = 16,
    verbose: bool = False,
) -> dict:
    """
    Compute Gabor-fit R² for every atom in the dictionary.

    Parameters
    ----------
    dictionary : np.ndarray, shape (n_atoms, patch_size**2).

    Returns
    -------
    dict — 'mean', 'std', 'scores', 'failure_rate'
    """
    from gabor_utils import batch_gabor_r2
    return batch_gabor_r2(dictionary, patch_size=patch_size, verbose=verbose)


# ---------------------------------------------------------------------------
# Metric 2: Geometric spread
# ---------------------------------------------------------------------------

def geometric_spread(
    W: np.ndarray,
    n_pairs: int = 10_000,
    seed: int = 42,
) -> dict:
    """
    Mean pairwise cosine distance between dictionary atoms.

    Higher spread = more diverse coverage of feature space.
    Range: [0, 2]; random orthogonal bases cluster near 1.0.

    Parameters
    ----------
    W : np.ndarray, shape (n_atoms, input_dim).
    n_pairs : int — number of randomly sampled pairs (memory-efficient).
    seed : int — RNG seed for reproducibility.

    Returns
    -------
    dict — 'mean' (float), 'std' (float), 'n_pairs' (int)
    """
    rng = np.random.default_rng(seed)
    n_atoms = W.shape[0]

    # L2-normalise each atom
    norms = np.linalg.norm(W, axis=1, keepdims=True) + 1e-8
    W_norm = W / norms

    # Sample random pairs without replacement
    idx = rng.integers(0, n_atoms, size=(n_pairs, 2))
    # Avoid self-pairs
    mask = idx[:, 0] != idx[:, 1]
    idx = idx[mask]

    cos_sim = (W_norm[idx[:, 0]] * W_norm[idx[:, 1]]).sum(axis=1)
    cos_dist = 1.0 - cos_sim   # cosine distance ∈ [0, 2]

    return {
        "mean": float(cos_dist.mean()),
        "std": float(cos_dist.std()),
        "n_pairs": len(idx),
    }


def validate_geometric_spread() -> bool:
    """
    Ordering test: random weight matrix must have higher spread than identity.

    Returns True if test passes.
    """
    rng = np.random.default_rng(0)
    W_random = rng.standard_normal((256, 256))
    W_identity = np.eye(256)

    spread_random = geometric_spread(W_random)["mean"]
    spread_identity = geometric_spread(W_identity)["mean"]

    passed = spread_random > spread_identity
    print(f"[Geometric spread ordering test]")
    print(f"  Random: {spread_random:.4f}  |  Identity: {spread_identity:.4f}")
    print(f"  Result: {'PASS' if passed else 'FAIL'} (random must be > identity)")
    return passed


# ---------------------------------------------------------------------------
# Metric 3: Efficiency proxy
# ---------------------------------------------------------------------------

def efficiency_proxy(
    mse: float,
    mse_at_lambda_zero: float,
    mean_activation_density: float,
    activation_threshold: float = 0.01,
) -> dict:
    """
    Operational efficiency = (1 − MSE_norm) / activation_density.

    Definition
    ----------
    MSE_norm = mse(λ) / mse(λ=0)
    activation_density = mean fraction of encoder units with activation > threshold

    Note: this proxy treats each active unit as having equal cost.  It does not
    account for activation magnitude, nor is it equivalent to Shannon mutual
    information.  These limitations are discussed in Methods Section 2.4.

    Parameters
    ----------
    mse : float — reconstruction MSE at penalty λ.
    mse_at_lambda_zero : float — reconstruction MSE of dense baseline (λ=0).
        Must be measured on the same held-out patch set.
    mean_activation_density : float — fraction of units active per patch,
        computed as mean(activations > activation_threshold).
    activation_threshold : float — threshold for counting a unit as "active".

    Returns
    -------
    dict — 'value' (float), 'mse_norm' (float), 'density' (float)

    Raises
    ------
    ValueError if mse_at_lambda_zero <= 0 or mean_activation_density <= 0.
    """
    if mse_at_lambda_zero <= 0:
        raise ValueError(
            "mse_at_lambda_zero must be > 0.  "
            "Train the λ=0 baseline on the same held-out set."
        )
    if mean_activation_density <= 0:
        raise ValueError(
            "mean_activation_density must be > 0.  "
            f"Got {mean_activation_density}.  Check activation threshold."
        )

    mse_norm = mse / mse_at_lambda_zero
    value = (1.0 - mse_norm) / mean_activation_density

    return {
        "value": float(value),
        "mse_norm": float(mse_norm),
        "density": float(mean_activation_density),
    }


def validate_efficiency_proxy() -> bool:
    """
    Two ordering tests:
      A) Lower MSE at same sparsity → higher efficiency
      B) Same MSE at lower sparsity → higher efficiency

    Returns True if both pass.
    """
    baseline_mse = 0.10   # λ=0 baseline

    # Test A
    eff_low_mse  = efficiency_proxy(0.04, baseline_mse, 0.20)["value"]
    eff_high_mse = efficiency_proxy(0.08, baseline_mse, 0.20)["value"]
    pass_a = eff_low_mse > eff_high_mse

    # Test B
    eff_low_density  = efficiency_proxy(0.06, baseline_mse, 0.10)["value"]
    eff_high_density = efficiency_proxy(0.06, baseline_mse, 0.30)["value"]
    pass_b = eff_low_density > eff_high_density

    print("[Efficiency proxy ordering tests]")
    print(f"  Test A (lower MSE → higher eff): {eff_low_mse:.4f} > {eff_high_mse:.4f}  "
          f"{'PASS' if pass_a else 'FAIL'}")
    print(f"  Test B (lower density → higher eff): {eff_low_density:.4f} > {eff_high_density:.4f}  "
          f"{'PASS' if pass_b else 'FAIL'}")
    return pass_a and pass_b


# ---------------------------------------------------------------------------
# Convenience: compute all metrics for one trained model
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_all_metrics(
    model,
    test_loader,
    mse_at_lambda_zero: float,
    device: str = "cpu",
    patch_size: int = 16,
    activation_threshold: float = 0.01,
) -> dict:
    """
    Compute MSE, sparsity, Gabor R², geometric spread, and efficiency proxy
    for a trained SparseAutoencoder in a single pass.

    Parameters
    ----------
    model : SparseAutoencoder instance (from src/model.py).
    test_loader : DataLoader providing held-out patches.
    mse_at_lambda_zero : float — from λ=0 baseline model (same held-out set).
    device : str.
    patch_size : int.
    activation_threshold : float — threshold for counting a unit as active.

    Returns
    -------
    dict with keys: mse, sparsity_pct, gabor_r2_mean, gabor_r2_std,
                    geometric_spread_mean, geometric_spread_std, efficiency_value,
                    dead_units
    """
    model.eval()
    model.to(device)

    mse_list, active_list, dead_flags = [], [], None

    for batch in test_loader:
        if isinstance(batch, (list, tuple)):
            batch = batch[0]
        batch = batch.to(device)
        x_hat, h = model(batch)

        mse_list.append(((x_hat - batch) ** 2).mean(dim=1).detach().cpu())
        active = (h > activation_threshold).float().mean(dim=1)
        active_list.append(active.detach().cpu())

        if dead_flags is None:
            dead_flags = (h > 0).any(dim=0).detach().cpu()
        else:
            dead_flags |= (h > 0).any(dim=0).detach().cpu()

    mse_val = torch.cat(mse_list).mean().item()
    density = torch.cat(active_list).mean().item()
    dead = int((~dead_flags).sum().item())

    # Dictionary metrics
    W = model.dictionary().numpy()

    gabor = batch_gabor_r2_safe(W, patch_size)
    spread = geometric_spread(W)
    eff = efficiency_proxy(mse_val, mse_at_lambda_zero, max(density, 1e-6))

    return {
        "mse": mse_val,
        "sparsity_pct": density * 100.0,
        "gabor_r2_mean": gabor["mean"],
        "gabor_r2_std": gabor["std"],
        "geometric_spread_mean": spread["mean"],
        "geometric_spread_std": spread["std"],
        "efficiency_value": eff["value"],
        "dead_units": dead,
    }


def batch_gabor_r2_safe(W: np.ndarray, patch_size: int = 16) -> dict:
    """Wrapper that handles import gracefully."""
    try:
        from gabor_utils import batch_gabor_r2
        return batch_gabor_r2(W, patch_size=patch_size, verbose=False)
    except ImportError:
        n = W.shape[0]
        return {"mean": float("nan"), "std": float("nan"),
                "scores": [None] * n, "failure_rate": 1.0}


# ---------------------------------------------------------------------------
# Run validations as script
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running metrics_utils.py self-validation...\n")
    ok_spread = validate_geometric_spread()
    print()
    ok_eff = validate_efficiency_proxy()
    print()
    if ok_spread and ok_eff:
        print("ALL VALIDATION TESTS PASSED")
    else:
        print("SOME TESTS FAILED — fix before running the sweep")
