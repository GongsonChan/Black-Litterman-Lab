from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Type aliases  (annotate shapes in docstrings, not enforced at runtime)
# ---------------------------------------------------------------------------

# Returns matrix     : (n_samples, n_assets)
Returns = np.ndarray

# Asset weight vector: (n_assets,)
Weights = np.ndarray

# Covariance matrix  : (n_assets, n_assets)
Sigma = np.ndarray

# Equilibrium return vector : (n_assets,)
Pi = np.ndarray

# View pick matrix   : (n_views, n_assets)
P = np.ndarray

# View return vector : (n_views,)
Q = np.ndarray

# View uncertainty matrix : (n_views, n_views)
Omega = np.ndarray

# BL posterior return vector      : (n_assets,)
MuBL = np.ndarray

# BL posterior covariance matrix  : (n_assets, n_assets)
CovBL = np.ndarray


# ---------------------------------------------------------------------------
# Pipeline data containers
# ---------------------------------------------------------------------------

@dataclass
class PipelineInput:
    """
    Top-level input fed into the BL pipeline.

    Attributes
    ----------
    returns       : (n_samples, n_assets)
    market_weights: (n_assets,)  — market-cap weights
    asset_names   : optional list of ticker strings, length n_assets
    """
    returns: Returns
    market_weights: Weights
    asset_names: Optional[list[str]] = None


@dataclass
class PipelineOutput:
    """
    Intermediate and final outputs produced by each pipeline stage.
    Fields are populated step by step; unexecuted stages remain None.
    """
    Sigma: Optional[Sigma] = None             # covariance  : (n_assets, n_assets)
    Pi: Optional[Pi] = None                   # prior return : (n_assets,)
    P: Optional[P] = None                     # view pick    : (n_views, n_assets)
    q: Optional[Q] = None                     # view return  : (n_views,)
    Omega: Optional[Omega] = None             # uncertainty  : (n_views, n_views)
    mu_bl: Optional[MuBL] = None              # posterior mu : (n_assets,)
    cov_bl: Optional[CovBL] = None            # posterior cov: (n_assets, n_assets)
    weights: Optional[Weights] = None         # final weights: (n_assets,)
    asset_names: Optional[list[str]] = None   # ticker list  : length n_assets
    metadata: dict = field(default_factory=dict)
