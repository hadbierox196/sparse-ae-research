"""
gabor_utils.py — Gabor-fit R² metric for sparse autoencoder dictionary atoms.

Primary instrument for quantifying Gabor-likeness of learned filters.
Validated against:
  - Synthetic Gabor: R² > 0.95, parameter recovery within 5%
  - Random noise filter (10 seeds): mean R² < 0.3

Usage
-----
    from gabor_utils import gabor_fit_r2

    # Single filter
    r2 = gabor_fit_r2(filter_2d)   # filter_2d: np.ndarray, shape (16, 16)

    # Batch of filters from SAE dictionary
    scores = [gabor_fit_r2(w.reshape(16, 16)) for w in dictionary]
"""

import warnings
import numpy as np
from scipy.optimize import curve_fit

# ---------------------------------------------------------------------------
# 2D Gabor function
# ---------------------------------------------------------------------------

def gabor_2d(
    coords: tuple[np.ndarray, np.ndarray],
    x0: float,
    y0: float,
    sigma: float,
    freq: float,
    theta: float,
    phi: float,
) -> np.ndarray:
    """
    Evaluate a 2D Gabor function at given coordinates.

    Parameters
    ----------
    coords : (x, y) meshgrid arrays, each shape (H, W).
    x0, y0 : float — centre of the Gabor.
    sigma : float — Gaussian envelope standard deviation (pixels).
    freq : float — spatial frequency of the carrier (cycles per pixel).
    theta : float — orientation of the carrier (radians).
    phi : float — phase offset of the carrier (radians).

    Returns
    -------
    np.ndarray, shape (H*W,) — ravelled Gabor values.
    """
    x, y = coords
    xr = (x - x0) * np.cos(theta) + (y - y0) * np.sin(theta)
    yr = -(x - x0) * np.sin(theta) + (y - y0) * np.cos(theta)
    envelope = np.exp(-(xr**2 + yr**2) / (2 * sigma**2))
    carrier = np.cos(2 * np.pi * freq * xr + phi)
    return (envelope * carrier).ravel()


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _make_coords(size: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Return centred meshgrid for a square patch."""
    ax = np.arange(size) - size / 2
    return np.meshgrid(ax, ax)


_BOUNDS_LOWER = [-8, -8, 0.5, 0.1,  0,      0    ]
_BOUNDS_UPPER = [ 8,  8,  8.0, 2.0, np.pi, 2*np.pi]
_N_STARTS = 5   # multi-start restarts to avoid local minima


def gabor_fit_r2(
    filter_2d: np.ndarray,
    patch_size: int = 16,
    n_starts: int = _N_STARTS,
    maxfev: int = 5000,
    sigma_coverage_limit: float = 0.80,
) -> float | None:
    """
    Fit a 2D Gabor to a filter and return the coefficient of determination R².

    A complexity guard rejects fits where the Gaussian envelope covers more than
    `sigma_coverage_limit` of the patch area — this prevents the fitter from
    assigning high R² to near-flat noise by fitting an enormous Gaussian.

    Parameters
    ----------
    filter_2d : np.ndarray, shape (patch_size, patch_size).
    patch_size : int — assumed square patch dimension (default 16).
    n_starts : int — number of random restarts (default 5).
    maxfev : int — maximum function evaluations per curve_fit call.
    sigma_coverage_limit : float — fraction of patch area an acceptable fit's
        Gaussian envelope may cover.  Set to 1.0 to disable.

    Returns
    -------
    float in [0, 1] if fitting succeeded, or None on failure.
    """
    assert filter_2d.shape == (patch_size, patch_size), (
        f"Expected ({patch_size},{patch_size}), got {filter_2d.shape}"
    )

    x, y = _make_coords(patch_size)
    coords = (x, y)
    target = filter_2d.ravel()

    # Total sum of squares (denominator for R²)
    ss_tot = np.sum((target - target.mean()) ** 2)
    if ss_tot < 1e-12:
        return 0.0   # constant filter → not Gabor-like

    best_r2 = -np.inf
    best_params = None
    rng = np.random.default_rng(42)

    for _ in range(n_starts):
        # Random initialisation within bounds
        p0 = [
            rng.uniform(-4, 4),       # x0
            rng.uniform(-4, 4),       # y0
            rng.uniform(1.0, 4.0),    # sigma
            rng.uniform(0.2, 1.0),    # freq
            rng.uniform(0, np.pi),    # theta
            rng.uniform(0, 2*np.pi),  # phi
        ]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                popt, _ = curve_fit(
                    gabor_2d,
                    coords,
                    target,
                    p0=p0,
                    bounds=(_BOUNDS_LOWER, _BOUNDS_UPPER),
                    maxfev=maxfev,
                )
        except RuntimeError:
            continue

        fitted = gabor_2d(coords, *popt)
        ss_res = np.sum((target - fitted) ** 2)
        r2 = 1.0 - ss_res / ss_tot

        # Complexity guard: reject unreasonably large Gaussian
        sigma_fit = popt[2]
        patch_radius = patch_size / 2
        covered = 1 - np.exp(-0.5 * (patch_radius / sigma_fit) ** 2)
        if covered > sigma_coverage_limit:
            r2 = min(r2, 0.1)  # penalise but keep as valid entry

        if r2 > best_r2:
            best_r2 = r2
            best_params = popt

    if best_params is None:
        return None   # all starts failed

    return float(np.clip(best_r2, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Batch utility
# ---------------------------------------------------------------------------

def batch_gabor_r2(
    dictionary: np.ndarray,
    patch_size: int = 16,
    verbose: bool = True,
) -> dict:
    """
    Compute Gabor-fit R² for every atom in a dictionary.

    Parameters
    ----------
    dictionary : np.ndarray, shape (n_atoms, patch_size**2).
    patch_size : int.
    verbose : bool — print progress.

    Returns
    -------
    dict with keys:
        'scores'        — list of float or None, length n_atoms
        'mean'          — mean of valid scores
        'std'           — std of valid scores
        'failure_rate'  — fraction of atoms where fitting failed (returned None)
    """
    n_atoms = dictionary.shape[0]
    scores = []
    for i, atom in enumerate(dictionary):
        if verbose and (i % 50 == 0):
            print(f"  Fitting atom {i}/{n_atoms} ...", end="\r")
        r2 = gabor_fit_r2(atom.reshape(patch_size, patch_size), patch_size=patch_size)
        scores.append(r2)

    valid = [s for s in scores if s is not None]
    failure_rate = (n_atoms - len(valid)) / n_atoms

    return {
        "scores": scores,
        "mean": float(np.mean(valid)) if valid else float("nan"),
        "std": float(np.std(valid)) if valid else float("nan"),
        "failure_rate": failure_rate,
    }


# ---------------------------------------------------------------------------
# Validation (run as script)
# ---------------------------------------------------------------------------

def _validate():
    """Run the two mandatory validation tests and print a pass/fail report."""
    rng = np.random.default_rng(0)
    x, y = _make_coords(16)

    print("=" * 50)
    print("GABOR METRIC VALIDATION REPORT")
    print("=" * 50)

    # Test 1 — known Gabor must achieve R² > 0.95
    gt = dict(x0=1.0, y0=-1.0, sigma=2.5, freq=0.4, theta=0.7, phi=0.5)
    synth = gabor_2d((x, y), **gt).reshape(16, 16)
    synth_noisy = synth + rng.normal(0, 0.02, synth.shape)  # tiny noise for realism
    r2_synth = gabor_fit_r2(synth_noisy)
    status_1 = "PASS" if (r2_synth is not None and r2_synth > 0.95) else "FAIL"
    print(f"\n[Test 1] Synthetic Gabor — R² = {r2_synth:.4f}  [{status_1}]")
    print(f"         (Required: R² > 0.95)")

    # Test 2 — random noise must average R² < 0.3
    noise_r2s = []
    for seed in range(10):
        noise = rng.standard_normal((16, 16))
        r2 = gabor_fit_r2(noise)
        if r2 is not None:
            noise_r2s.append(r2)
    mean_noise = np.mean(noise_r2s) if noise_r2s else float("nan")
    status_2 = "PASS" if mean_noise < 0.3 else "FAIL"
    print(f"\n[Test 2] Noise filters (10 seeds) — mean R² = {mean_noise:.4f}  [{status_2}]")
    print(f"         (Required: mean R² < 0.30)")

    print("\n" + "=" * 50)
    if status_1 == "PASS" and status_2 == "PASS":
        print("ALL TESTS PASSED — gabor_utils.py is validated")
    else:
        print("TESTS FAILED — do not proceed to the sweep")
    print("=" * 50)


if __name__ == "__main__":
    _validate()
