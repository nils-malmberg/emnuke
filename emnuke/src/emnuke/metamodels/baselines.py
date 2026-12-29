"""Baselines simples : ridge, forêts/arbres, régression linéaire.

Sont-elles suffisantes ? C'est la question du benchmark : si un ridge se
comporte aussi bien qu'un GP sur les champs d'intérêt, la complexité
supérieure n'est pas justifiée.
"""
from __future__ import annotations

import numpy as np

from .base import Metamodel


class _SklearnWrap(Metamodel):
    """Enveloppe sklearn commune : standardisation + estimateur `reg_`."""

    def _make(self):
        raise NotImplementedError

    def fit(self, X: np.ndarray, Y: np.ndarray) -> Metamodel:
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.xscaler = StandardScaler().fit(X)
        self.yscaler = StandardScaler().fit(Y)
        self.reg_ = self._make()
        Ys = self.yscaler.transform(Y)
        y = Ys[:, 0] if Y.shape[1] == 1 else Ys  # sklearn attend du 1D en sortie unique
        self.reg_.fit(self.xscaler.transform(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = np.asarray(
            self.reg_.predict(self.xscaler.transform(np.asarray(X, dtype=float)))
        )
        if pred.ndim == 1:  # sortie unique : sklearn renvoie du 1D
            pred = pred[:, None]
        return self.yscaler.inverse_transform(pred)

    def __init__(self, **kwargs):
        self.xscaler = None
        self.yscaler = None
        self.reg_ = None
        super().__init__(**kwargs)


class Ridge(_SklearnWrap):
    def __init__(self, alpha: float = 1.0, **kwargs):
        self.alpha = alpha
        super().__init__(**kwargs)

    def _make(self):
        from sklearn.linear_model import Ridge as _Ridge

        return _Ridge(alpha=self.alpha)


class LinearRegression(_SklearnWrap):
    def _make(self):
        from sklearn.linear_model import LinearRegression

        return LinearRegression()


class RandomForest(_SklearnWrap):
    def __init__(self, n_estimators: int = 200, max_features: float = 0.5, random_state: int = 0, **kwargs):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.random_state = random_state
        super().__init__(**kwargs)

    def _make(self):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=-1,
        )


class ExtraTrees(_SklearnWrap):
    def __init__(self, n_estimators: int = 200, max_features: float = 0.5, random_state: int = 0, **kwargs):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.random_state = random_state
        super().__init__(**kwargs)

    def _make(self):
        from sklearn.ensemble import ExtraTreesRegressor

        return ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=-1,
        )
