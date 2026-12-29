"""Expansion en chaos polynomial (PCE) par régression sur base Hermite.

Pour des entrées θ uniformes (DOE), la base adaptée est celle des polynômes
de Legendre (mesure uniforme) ; on utilise `PolynomialFeatures` de scikit-learn
sur des entrées recentrées/réduites dans [-1, 1], ce qui revient à une base
orthogonale sous mesure uniforme. Régression par moindres carrés avec
régularisation de ridge optionnelle (utile pour les ordres élevés).
"""
from __future__ import annotations

import numpy as np

from .base import Metamodel


class PolynomialChaos(Metamodel):
    """PCE : Y ≈ Σ c_α Ψ_α(θ), Ψ polynômes multivariés de degree ≤ `degree`."""

    def __init__(self, degree: int = 3, alpha: float = 1e-8, **kwargs):
        self.degree = degree
        self.alpha = alpha  # régularisation ridge (0 = moindres carrés purs)
        self.poly = None
        self.coefs_: np.ndarray | None = None  # (n_sorties, n_terms)
        self.xlo_: np.ndarray | None = None
        self.xhi_: np.ndarray | None = None
        super().__init__(**kwargs)

    # ------------------------------------------------------------- normalisation
    def _to_unit(self, X: np.ndarray) -> np.ndarray:
        """Mappe les bornes d'entraînement vers [-1, 1]."""
        return 2.0 * (X - self.xlo_) / (self.xhi_ - self.xlo_) - 1.0

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "PolynomialChaos":
        from sklearn.preprocessing import PolynomialFeatures

        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self.xlo_ = X.min(axis=0)
        self.xhi_ = X.max(axis=0)
        span = self.xhi_ - self.xlo_
        span[span == 0.0] = 1.0
        self.xhi_ = self.xlo_ + span

        U = self._to_unit(X)
        # include_bias=True : le terme constant est nécessaire (la moyenne de Y
        # n'est pas nulle après la standardisation du métamodèle parent).
        self.poly = PolynomialFeatures(degree=self.degree, include_bias=True)
        B = self.poly.fit_transform(U)

        # moindres carrés ridge : (BᵀB + αI) c = BᵀY
        if self.alpha > 0.0:
            G = B.T @ B
            G[np.diag_indices_from(G)] += self.alpha
            self.coefs_ = np.linalg.solve(G, B.T @ Y).T  # (n_sorties, n_terms)
        else:
            self.coefs_ = np.linalg.lstsq(B, Y, rcond=None)[0].T
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        U = self._to_unit(np.asarray(X, dtype=float))
        B = self.poly.transform(U)
        return B @ self.coefs_.T
