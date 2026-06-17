from __future__ import annotations

import numpy as np

from bl.config import PipelineConfig
from bl.registry import (
    resolve,
    COVARIANCE_REGISTRY,
    PRIOR_REGISTRY,
    VIEW_REGISTRY,
    OMEGA_REGISTRY,
    POSTERIOR_REGISTRY,
    OPTIMIZER_REGISTRY,
)
from bl.types import PipelineInput, PipelineOutput
from bl.validators import (
    validate_sigma,
    validate_pi,
    validate_views,
    validate_omega,
    validate_posterior,
    validate_weights,
)


def run_stages(
    cfg: PipelineConfig,
    returns: np.ndarray,
    market_weights: np.ndarray,
    asset_names: list[str],
) -> PipelineOutput:
    """
    파이프라인 Stage 1~6 실행.

    데이터는 외부에서 주입 — run.py(단일 실행)와 BacktestEngine(rolling) 모두 재사용.
    """
    out = PipelineOutput()
    out.asset_names = asset_names
    n_assets = returns.shape[1]
    inp = PipelineInput(returns=returns, market_weights=market_weights, asset_names=asset_names)

    # Stage 1 — Covariance
    out.Sigma = resolve(COVARIANCE_REGISTRY, cfg.covariance.method)(
        **cfg.covariance.params
    ).estimate(inp.returns)
    validate_sigma(out.Sigma, n_assets)

    # Stage 2 — Prior
    out.Pi = resolve(PRIOR_REGISTRY, cfg.prior.method)(
        **cfg.prior.params
    ).estimate(
        market_weights=inp.market_weights,
        Sigma=out.Sigma,
        returns=inp.returns,
        asset_names=inp.asset_names,
    )
    validate_pi(out.Pi, n_assets)

    # Stage 3 — Views
    out.P, out.q = resolve(VIEW_REGISTRY, cfg.views.method)(
        **cfg.views.params
    ).build(inp.returns, inp.asset_names)
    validate_views(out.P, out.q, n_assets)
    n_views = out.P.shape[0]

    # Stage 4 — Omega
    out.Omega = resolve(OMEGA_REGISTRY, cfg.omega.method)(
        **cfg.omega.params
    ).estimate(Sigma=out.Sigma, P=out.P, q=out.q)
    validate_omega(out.Omega, n_views)

    # Stage 5 — Posterior
    out.mu_bl, out.cov_bl = resolve(POSTERIOR_REGISTRY, cfg.posterior.method)(
        **cfg.posterior.params
    ).estimate(Pi=out.Pi, Sigma=out.Sigma, P=out.P, q=out.q, Omega=out.Omega)
    validate_posterior(out.mu_bl, out.cov_bl, n_assets)

    # Stage 6 — Optimizer
    out.weights = resolve(OPTIMIZER_REGISTRY, cfg.optimizer.method)(
        **cfg.optimizer.params
    ).optimize(mu_bl=out.mu_bl, cov_bl=out.cov_bl)
    validate_weights(out.weights, name="optimized weights")

    return out
