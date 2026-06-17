# Black-Litterman Lab

Black-Litterman 및 Quant Portfolio 방법론을 **공부하며 하나씩 직접 구현**할 수 있는 확장 가능한 학습용 framework.

> 이 레포는 완성된 구현이 아닙니다.
> 각 단계의 **interface만 고정**된 빈 skeleton입니다.
> 방법론을 공부하면서 직접 구현체를 채워 넣는 것이 목표입니다.

---

## 레포 구조

```
black_litterman_lab/
│
├── run.py                  # pipeline entry point (수정 불필요)
│
├── configs/
│   └── base.yaml           # method 이름과 파라미터 설정
│
├── bl/
│   ├── __init__.py
│   ├── registry.py         # 구현체 등록 딕셔너리
│   ├── config.py           # YAML 파싱
│   ├── validators.py       # shape 검증
│   ├── types.py            # 타입 aliases / dataclass
│   │
│   ├── covariance.py       # BaseCovarianceEstimator (interface only)
│   ├── prior.py            # BasePriorEstimator      (interface only)
│   ├── views.py            # BaseViewBuilder         (interface only)
│   ├── omega.py            # BaseOmegaEstimator      (interface only)
│   ├── posterior.py        # BasePosteriorEstimator  (interface only)
│   ├── optimizer.py        # BaseOptimizer           (interface only)
│   ├── data.py             # BaseDataLoader          (interface only)
│   ├── backtest.py         # BaseBacktester          (interface only)
│   └── metrics.py          # BaseMetricsCalculator   (interface only)
│
└── outputs/                # pipeline 결과 저장
```

---

## 새로운 방법론을 추가하는 방법

**run.py 수정 금지 / pipeline 수정 금지.**

아래 3단계만으로 자동 연결됩니다.

### Step 1 — 구현 파일 생성

```python
# bl/implementations/covariance_sample.py

import numpy as np
from bl.covariance import BaseCovarianceEstimator
from bl.registry import register, COVARIANCE_REGISTRY

@register(COVARIANCE_REGISTRY, "sample")
class SampleCovarianceEstimator(BaseCovarianceEstimator):

    def estimate(self, returns: np.ndarray) -> np.ndarray:
        # TODO: 공분산 행렬 계산 구현
        raise NotImplementedError
```

### Step 2 — run.py 상단에 import 추가

```python
# run.py 상단의 import 섹션에 추가
import implementations.covariance_sample  # noqa: F401
```

### Step 3 — config 수정

```yaml
# configs/base.yaml
covariance:
  method: sample
```

---

## BL Pipeline 단계

```
Data
  └─► [Stage 1] Covariance   returns → Sigma
        └─► [Stage 2] Prior   (market_weights, Sigma) → Pi
              └─► [Stage 3] Views   returns → (P, q)
                    └─► [Stage 4] Omega   (Sigma, P, q) → Omega
                          └─► [Stage 5] Posterior   (Pi, Sigma, P, q, Omega) → (mu_bl, cov_bl)
                                └─► [Stage 6] Optimizer   (mu_bl, cov_bl) → weights
```

---

## I/O Shape 요약

| Stage | Input | Output |
|---|---|---|
| Covariance | returns `(n_samples, n_assets)` | Sigma `(n_assets, n_assets)` |
| Prior | market_weights `(n_assets,)`, Sigma | Pi `(n_assets,)` |
| Views | returns `(n_samples, n_assets)` | P `(n_views, n_assets)`, q `(n_views,)` |
| Omega | Sigma, P, q | Omega `(n_views, n_views)` |
| Posterior | Pi, Sigma, P, q, Omega | mu_bl `(n_assets,)`, cov_bl `(n_assets, n_assets)` |
| Optimizer | mu_bl, cov_bl | weights `(n_assets,)` |

---

## 실행

```bash
python run.py --config configs/base.yaml
```

---

## 학습 순서 제안

1. **Covariance**: Sample covariance → Ledoit-Wolf shrinkage → EWMA
2. **Prior**: CAPM market-implied returns (Black-Litterman original)
3. **Views**: Absolute / relative views 이해 및 수동 입력
4. **Omega**: Proportional to prior → Idzorek 신뢰도 방법
5. **Posterior**: Black-Litterman 공식 유도 및 구현
6. **Optimizer**: Mean-Variance → Min-Variance → Risk Parity
