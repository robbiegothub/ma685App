"""Name -> model class. The API and training loop look models up here."""
from __future__ import annotations

from .base import RiskModel
from .ebm import EBMModel
from .forest import RandomForestModel
from .gbm import LightGBMModel
from .logreg import LogRegModel

MODELS: dict[str, type[RiskModel]] = {
    "logreg": LogRegModel,
    "rf": RandomForestModel,
    "lgbm": LightGBMModel,
    "ebm": EBMModel,
}


def make_model(name: str, **kwargs) -> RiskModel:
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    return MODELS[name](**kwargs)
