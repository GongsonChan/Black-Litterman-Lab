import numpy as np

from bl.omega import BaseOmegaEstimator
from bl.registry import OMEGA_REGISTRY, register


@register(OMEGA_REGISTRY, "idzorek")
class IdzorekOmegaEstimator(BaseOmegaEstimator):
    """
    Idzorek(2005) 방법: view별 confidence [0, 1] → Omega 역산.

    "이 view를 100% 확신하면 어떤 weights가 나올까"를 기준으로
    실제 confidence에 맞는 Omega를 역산.

    수식 (view i에 대해)
    --------------------
    confidence = 1  →  Omega_i → 0     (view가 posterior를 완전히 지배)
    confidence = 0  →  Omega_i → ∞    (view 무시, prior만 사용)

    근사 역산:
        Omega_i = (1 - c_i) / c_i * tau * (P_i @ Sigma @ P_i.T)

    Parameters
    ----------
    confidences : list[float]
        view별 신뢰도. 길이 = n_views, 각 원소 ∈ (0, 1].
        config에서 views 순서와 동일하게 작성.

    Config 예시
    -----------
    omega:
      method: idzorek
      params:
        confidences: [0.7, 0.5]   # view가 2개인 경우
    """

    def __init__(self, confidences: list, tau: float = 0.05):
        self.confidences = confidences
        self.tau = tau

    def estimate(
        self,
        Sigma: np.ndarray,
        P: np.ndarray,
        q: np.ndarray,
    ) -> np.ndarray:
        n_views = P.shape[0]

        if len(self.confidences) != n_views:
            raise ValueError(
                f"confidences 길이({len(self.confidences)})가 "
                f"view 수({n_views})와 다릅니다."
            )

        omega_diag = np.zeros(n_views)
        for i, c in enumerate(self.confidences):
            if not (0 < c <= 1):
                raise ValueError(
                    f"confidence[{i}]={c} — (0, 1] 범위여야 합니다."
                )
            p_i = P[i]
            view_var = p_i @ Sigma @ p_i
            omega_diag[i] = (1 - c) / c * self.tau * view_var

        return np.diag(omega_diag)