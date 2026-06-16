"""
reproduce.py — Full pipeline runner.

Runs the entire experiment from raw data → sweep_results.csv in a fresh
environment. Requires GPU for tractable runtime (~8–10 hours).

Usage
-----
    python reproduce.py --results_dir /path/to/output --data_dir /path/to/data

Expected runtime on T4 GPU: 8–10 hours for all 24 sweep models.
Expected runtime on CPU: 30–40 hours (not recommended for the sweep).
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

# Local imports
sys.path.insert(0, os.path.dirname(__file__))
from src.model import SparseAutoencoder
from src.gabor_utils import gabor_fit_r2
from src.metrics_utils import (
    geometric_spread,
    efficiency_proxy,
    validate_geometric_spread,
    validate_efficiency_proxy,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="./results",
                   help="Directory to save all outputs")
    p.add_argument("--data_dir", default="./data",
                   help="Directory containing patches_zca.npy")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--skip_existing", action="store_true", default=True,
                   help="Skip (λ, seed) pairs that already have checkpoints")
    return p.parse_args()


LAMBDAS = [0.0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
SEEDS   = [42, 123, 7]


def train_one(patches_train, patches_test, lam, seed, args):
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = args.device
    train_ds = TensorDataset(torch.tensor(patches_train, dtype=torch.float32))
    test_ds  = TensorDataset(torch.tensor(patches_test,  dtype=torch.float32))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    test_loader  = DataLoader(test_ds,  batch_size=512, shuffle=False)

    model = SparseAutoencoder(input_dim=256, hidden_dim=args.hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(args.epochs):
        model.train()
        for (batch,) in train_loader:
            batch = batch.to(device)
            loss, mse, l1 = model.sparse_loss(batch, lam=lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % 10 == 0:
            print(f"    λ={lam:.4f} seed={seed} epoch={epoch:>3}  loss={loss.item():.5f}")

    return model, test_loader


def compute_mse_baseline(patches_train, patches_test, args):
    """Train λ=0 baseline for 10 epochs; return MSE on test set."""
    patches_test_t = torch.tensor(patches_test, dtype=torch.float32).to(args.device)
    train_ds = TensorDataset(torch.tensor(patches_train, dtype=torch.float32))
    loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    model = SparseAutoencoder(256, args.hidden_dim).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(10):
        for (b,) in loader:
            b = b.to(args.device)
            x_hat, _ = model(b)
            loss = torch.nn.functional.mse_loss(x_hat, b)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x_hat, _ = model(patches_test_t)
        return torch.nn.functional.mse_loss(x_hat, patches_test_t).item()


def main():
    args = parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    print("=" * 60)
    print("REPRODUCE.PY — sparse-ae-research")
    print(f"Device: {args.device}")
    print(f"Results dir: {args.results_dir}")
    print("=" * 60)

    # ---- Load data --------------------------------------------------------
    patch_path = os.path.join(args.data_dir, "patches_zca.npy")
    assert os.path.exists(patch_path), (
        f"patches_zca.npy not found at {patch_path}.\n"
        "Run notebook 01_preprocessing.ipynb first."
    )
    patches = np.load(patch_path).astype(np.float32)
    print(f"Loaded patches: {patches.shape}")

    n = len(patches)
    n_test = 20_000
    patches_test  = patches[:n_test]
    patches_train = patches[n_test:]

    # ---- Validate metrics -------------------------------------------------
    print("\nValidating metrics...")
    assert validate_geometric_spread(), "Geometric spread ordering test FAILED"
    assert validate_efficiency_proxy(), "Efficiency proxy ordering test FAILED"
    print("Metrics validated.\n")

    # ---- λ=0 baseline -----------------------------------------------------
    baseline_path = os.path.join(args.results_dir, "mse_baseline.txt")
    if os.path.exists(baseline_path):
        with open(baseline_path) as f:
            mse_lambda_zero = float(f.read().strip())
        print(f"Loaded λ=0 MSE baseline: {mse_lambda_zero:.6f}")
    else:
        print("Training λ=0 baseline (10 epochs)...")
        mse_lambda_zero = compute_mse_baseline(patches_train, patches_test, args)
        with open(baseline_path, "w") as f:
            f.write(str(mse_lambda_zero))
        print(f"λ=0 MSE baseline: {mse_lambda_zero:.6f}")

    # ---- Sweep ------------------------------------------------------------
    results_path = os.path.join(args.results_dir, "sweep_results.csv")
    t0 = time.time()

    for lam in LAMBDAS:
        for seed in SEEDS:
            run_id = f"lam{lam:.4f}_seed{seed}"
            ckpt_path = os.path.join(args.results_dir, f"ckpt_{run_id}.pt")

            if args.skip_existing and os.path.exists(ckpt_path):
                print(f"  Skipping {run_id} — checkpoint found")
                continue

            print(f"\n  Training {run_id} ...")
            model, test_loader = train_one(patches_train, patches_test, lam, seed, args)

            # Compute metrics
            model.eval()
            device = args.device
            mse_list, active_list = [], []
            with torch.no_grad():
                for (batch,) in test_loader:
                    batch = batch.to(device)
                    x_hat, h = model(batch)
                    mse_list.append(((x_hat - batch)**2).mean(dim=1).cpu())
                    active_list.append((h > 0.01).float().mean(dim=1).cpu())
            mse_val = torch.cat(mse_list).mean().item()
            density = torch.cat(active_list).mean().item()

            W = model.dictionary().numpy()
            from src.gabor_utils import batch_gabor_r2
            gabor_result = batch_gabor_r2(W, verbose=False)
            spread = geometric_spread(W)
            eff = efficiency_proxy(mse_val, mse_lambda_zero, max(density, 1e-6))

            row = dict(
                lam=lam, seed=seed,
                mse=mse_val,
                sparsity_pct=density * 100,
                gabor_r2_mean=gabor_result["mean"],
                gabor_r2_std=gabor_result["std"],
                geometric_spread_mean=spread["mean"],
                geometric_spread_std=spread["std"],
                efficiency_value=eff["value"],
            )

            pd.DataFrame([row]).to_csv(
                results_path, mode="a",
                header=not os.path.exists(results_path), index=False
            )
            torch.save(model.state_dict(), ckpt_path)
            elapsed = (time.time() - t0) / 60
            print(f"  Saved {run_id}  |  elapsed: {elapsed:.1f} min")

    print("\n" + "=" * 60)
    df = pd.read_csv(results_path)
    print(f"Sweep complete. Rows in CSV: {len(df)} / 24 expected.")
    print(f"Results: {results_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
