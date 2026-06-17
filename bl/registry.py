from __future__ import annotations

from typing import Callable, Type, TypeVar

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Global registries
# Key   : method name string used in config.yaml
# Value : concrete class that inherits the corresponding Base interface 
# ---------------------------------------------------------------------------

COVARIANCE_REGISTRY: dict[str, Type] = {}
PRIOR_REGISTRY:      dict[str, Type] = {}
VIEW_REGISTRY:       dict[str, Type] = {}
OMEGA_REGISTRY:      dict[str, Type] = {}
POSTERIOR_REGISTRY:  dict[str, Type] = {}
OPTIMIZER_REGISTRY:  dict[str, Type] = {}
DATA_REGISTRY:       dict[str, Type] = {}
BACKTEST_REGISTRY:   dict[str, Type] = {}
METRICS_REGISTRY:    dict[str, Type] = {}


# ---------------------------------------------------------------------------
# Registration helpers
# ---------------------------------------------------------------------------

def register(registry: dict[str, Type], name: str) -> Callable[[Type[T]], Type[T]]:
    """
    Decorator that registers a class under `name` in the given registry.

    Usage
    -----
    from bl.registry import register, COVARIANCE_REGISTRY

    @register(COVARIANCE_REGISTRY, "sample")
    class MyCovarianceEstimator(BaseCovarianceEstimator):
        ...
    """
    def decorator(cls: Type[T]) -> Type[T]:
        if name in registry:
            raise KeyError(f"'{name}' is already registered in {registry}.")
        registry[name] = cls
        return cls
    return decorator


def resolve(registry: dict[str, Type], name: str) -> Type:
    """
    Look up `name` in `registry`.  Raises a descriptive KeyError when
    the method has not been registered yet (i.e. not yet implemented).
    """
    if name not in registry:
        available = list(registry.keys()) or ["<none registered yet>"]
        raise KeyError(
            f"Method '{name}' not found in registry.\n"
            f"Available: {available}\n"
            f"Implement the class, then register it with @register(...)."
        )
    return registry[name]
