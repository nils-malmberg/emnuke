"""Méta-modèle processus gaussien (kriging) pour une sortie scalaire.

Un GP par sortie (sorties indépendantes) : simple et robuste en dimension
d'entrée faible (ici 4 pour θ, 2 pour les solveurs mono-physiques). Pas de
réduction de dimension nécessaire pour les champs axiaux : on utilise plutôt
le GP multiphysique via ACP (cf. `multiphysics.py`).
"""
from __future__ import annotations

import numpy as np

from .base import Metamodel


class GaussianProcess(Metamodel):
    """GP avec noyau RBF + bruit blanc ; hyperparamètres fixés par l'utilisateur."""

    def __init__(
        self,
        length_scale: float = 1.0,
        noise: float = 1e-6,
        signal_var: float = 1.0,
        **kwargs,
    ):
        self.length_scale = length_scale
        self.noise = noise
        self.signal_var = signal_var
        self.models_: list | None = None  # sklearn GaussianProcessRegressor par sortie
        self.yscaler = None
        self.xscaler = None
        super().__init__(**kwargs)

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "GaussianProcess":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, WhiteKernel

        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.output_fields = self.output_fields or tuple(f"y{i}" for i in range(Y.shape[1]))

        from sklearn.preprocessing import StandardScaler

        self.xscaler = StandardScaler().fit(X)
        Xs = self.xscaler.transform(X)
        self.yscaler = StandardScaler().fit(Y)
        Ys = self.yscaler.transform(Y)

        kernel = self.signal_var * RBF(length_scale=self.length_scale) + WhiteKernel(
            noise_level=self.noise
        )
        self.models_ = []
        for j in range(Y.shape[1]):
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False)
            gp.fit(Xs, Ys[:, j])
            self.models_.append(gp)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self.xscaler.transform(np.asarray(X, dtype=float))
        cols = [m.predict(Xs) for m in self.models_]
        return self.yscaler.inverse_transform(np.column_stack(cols))

    def predict_with_uncertainty(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Prédictions et écarts-types (même ordre que `predict`)."""
        Xs = self.xscaler.transform(np.asarray(X, dtype=float))
        cols, stds = [], []
        for m in self.models_:
            mu, sd = m.predict(Xs, return_std=True)
            cols.append(mu)
            stds.append(sd)
        return (
            self.yscaler.inverse_transform(np.column_stack(cols)),
            np.column_stack(stds) * self.yscaler.scale_,
        )
