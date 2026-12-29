"""Réseaux de neurones (MLP) pour sorties multi-dimensionnelles.

MLP multi-sorties direct (une tête de sortie par colonne de Y) : adapté au
métamodèle multiphysique (θ → ~101 sorties). Entrées/sorties recentrées-réduites.
"""
from __future__ import annotations

import numpy as np

from .base import Metamodel


class MLP(Metamodel):
    """Perceptron multi-couches entraîné par Adam (scikit-learn)."""

    def __init__(
        self,
        hidden_layers: tuple[int, ...] = (64, 64),
        alpha: float = 1e-4,
        max_iter: int = 2000,
        random_state: int = 0,
        **kwargs,
    ):
        self.hidden_layers = hidden_layers
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state
        self.net = None
        self.xscaler = None
        self.yscaler = None
        super().__init__(**kwargs)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "MLP":
        from sklearn.neural_network import MLPRegressor
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.xscaler = StandardScaler().fit(X)
        self.yscaler = StandardScaler().fit(Y)
        self.net = MLPRegressor(
            hidden_layer_sizes=self.hidden_layers,
            alpha=self.alpha,
            max_iter=self.max_iter,
            random_state=self.random_state,
            early_stopping=False,
        )
        Ys = self.yscaler.transform(Y)
        y = Ys if Y.shape[1] > 1 else Ys[:, 0]  # sklearn attend du 1D en sortie unique
        self.net.fit(self.xscaler.transform(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = np.asarray(self.net.predict(self.xscaler.transform(np.asarray(X, dtype=float))))
        if pred.ndim == 1:  # sortie unique : sklearn renvoie du 1D
            pred = pred[:, None]
        return self.yscaler.inverse_transform(pred)
