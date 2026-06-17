import numpy as np
import cvxpy as cp

from bl.optimizer import BaseOptimizer
from bl.registry import OPTIMIZER_REGISTRY, register


@register(OPTIMIZER_REGISTRY, "risk_parity")
class RiskParityOptimizer(BaseOptimizer):
    """
    Equal Risk Contribution — CVXPY + ECOS 사용.

    원래 ERC 조건 (모든 RC_i = 1/n) 과 아래 log 최적화가 동치임을 이용:

        min  wᵀΣw - Σᵢ log(wᵢ)    (sum 제약 없음)
        s.t. w > 0

    KKT 조건:  2(Σw)_i = 1/w_i  →  w_i*(Σw)_i = 1/2 (모두 동일)
    → 모든 RC_i 균등. 이후 정규화하면 sum(w)=1 포트폴리오 완성.

    log 항이 있어 QP가 아닌 볼록 함수 → OSQP 불가, ECOS(내부점법) 사용.

    mu_bl을 사용하지 않음.

    Config 예시
    -----------
    optimizer:
      method: risk_parity
      params: {}
    """

    def optimize(
        self,
        mu_bl: np.ndarray,
        cov_bl: np.ndarray,
    ) -> np.ndarray:
        w = cp.Variable(len(mu_bl), pos=True)  # w > 0 (log 정의역)

        objective   = cp.Minimize(cp.quad_form(w, cov_bl) - cp.sum(cp.log(w)))
        constraints = []                        # sum 제약 없음 — 나중에 정규화

        prob = cp.Problem(objective, constraints)
        prob.solve(solver=cp.ECOS)

        if prob.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"risk_parity 최적화 실패: {prob.status}")

        result = np.array(w.value, dtype=float)
        return result / result.sum()