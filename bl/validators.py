from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Shape / type validators called at pipeline stage boundaries
# ---------------------------------------------------------------------------

def validate_returns(returns: np.ndarray) -> None:
    """returns: (n_samples, n_assets)"""
    if returns.ndim != 2:
        raise ValueError(
            f"returns must be 2-D (n_samples, n_assets), got shape {returns.shape}"
        )
    if returns.shape[0] < 2:
        raise ValueError("returns must have at least 2 rows (samples).")


def validate_weights(weights: np.ndarray, name: str = "weights") -> None:
    """weights: (n_assets,)"""
    if weights.ndim != 1:
        raise ValueError(
            f"{name} must be 1-D (n_assets,), got shape {weights.shape}"
        )
    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError(
            f"{name} must sum to 1.0, got sum={weights.sum():.6f}"
        )


def validate_sigma(Sigma: np.ndarray, n_assets: int) -> None:
    """Sigma: (n_assets, n_assets)"""
    expected = (n_assets, n_assets)
    if Sigma.shape != expected:
        raise ValueError(f"Sigma must have shape {expected}, got {Sigma.shape}")
    if not np.allclose(Sigma, Sigma.T, atol=1e-8):
        raise ValueError("Sigma must be symmetric.")


def validate_pi(Pi: np.ndarray, n_assets: int) -> None:
    """Pi: (n_assets,)"""
    if Pi.shape != (n_assets,):
        raise ValueError(f"Pi must have shape ({n_assets},), got {Pi.shape}")


def validate_views(P: np.ndarray, q: np.ndarray, n_assets: int) -> None:
    """P: (n_views, n_assets), q: (n_views,)"""
    if P.ndim != 2 or P.shape[1] != n_assets:
        raise ValueError(
            f"P must have shape (n_views, {n_assets}), got {P.shape}"
        )
    n_views = P.shape[0]
    if q.shape != (n_views,):
        raise ValueError(
            f"q must have shape ({n_views},) to match P rows, got {q.shape}"
        )


def validate_omega(Omega: np.ndarray, n_views: int) -> None:
    """Omega: (n_views, n_views)"""
    expected = (n_views, n_views)
    if Omega.shape != expected:
        raise ValueError(f"Omega must have shape {expected}, got {Omega.shape}")
    if not np.allclose(Omega, Omega.T, atol=1e-8):
        raise ValueError("Omega must be symmetric.")


def validate_posterior(  # 전체 자산에 대한 mu가 나오는거임?
    mu_bl: np.ndarray,
    cov_bl: np.ndarray,
    n_assets: int,
) -> None:
    """mu_bl: (n_assets,), cov_bl: (n_assets, n_assets)"""
    if mu_bl.shape != (n_assets,):
        raise ValueError(
            f"mu_bl must have shape ({n_assets},), got {mu_bl.shape}"
        )
    validate_sigma(cov_bl, n_assets)


def validate_pipeline_input(returns: np.ndarray, market_weights: np.ndarray) -> None:
    validate_returns(returns)
    validate_weights(market_weights, name="market_weights")
    n_assets = returns.shape[1]
    if market_weights.shape[0] != n_assets:
        raise ValueError(
            f"market_weights length {market_weights.shape[0]} "
            f"!= n_assets {n_assets} from returns."
        )
