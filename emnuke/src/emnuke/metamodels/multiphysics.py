"""Métamodèle multiphysique : θ → tous les champs convergés d'un coup.

C'est le candidat « M » du benchmark : un seul modèle apprend la carte
complète conditions d'exploitation → état convergé (122 sorties pour le
jouet : 2 scalaires + 6 champs × 20 nœuds).

Pour les régressions qui supportent mal les grandes dimensions de sortie
(GP, chaos polynomial), on réduit d'abord les sorties par ACP (PCA) : on
entraîne le modèle sur les scores, puis on reconstruit les champs.
"""
from __future__ import annotations

import numpy as np

from .base import Metamodel


def _make_regressor(kind: str, **kw):
    """Fabrique le modèle de base à partir d'une étiquette."""
    if kind == "gp":
        from .gp import GaussianProcess

        return GaussianProcess(**kw)
    if kind == "pce":
        from .pce import PolynomialChaos

        return PolynomialChaos(**kw)
    if kind == "mlp":
        from .mlp import MLP

        return MLP(**kw)
    if kind == "ridge":
        from .baselines import Ridge

        return Ridge(**kw)
    if kind == "rf":
        from .baselines import RandomForest

        return RandomForest(**kw)
    raise ValueError(f"modèle de base inconnu : {kind!r}")


class MultiphysicsMetamodel(Metamodel):
    """θ → état convergé, avec réduction ACP des sorties optionnelle.

    Parameters
    ----------
    base :
        Étiquette du modèle de base ("gp", "pce", "mlp", "ridge", "rf").
    n_components :
        None (pas de PCA), entier (nombre de scores) ou flottant ∈ ]0, 1[
        (fraction de variance expliquée visée).
    regressor_kwargs :
        Arguments du modèle de base (ex. ``{"degree": 3}`` pour un PCE).
    """

    def __init__(
        self,
        base: str = "mlp",
        n_components: int | float | None = None,
        regressor_kwargs: dict | None = None,
        **kwargs,
    ):
        self.base = base
        self.n_components = n_components
        self.regressor_kwargs = regressor_kwargs or {}
        self.xscaler = None
        self.yscaler = None
        self.pca = None
        self.model = None
        self._n_outputs: int | None = None
        super().__init__(**kwargs)

    @classmethod
    def from_dataset(cls, ds, base: str = "mlp", n_components=None, regressor_kwargs: dict | None = None):
        """Construit le modèle en récupérant les champs/formes du jeu de données."""
        mm = cls(base=base, n_components=n_components, regressor_kwargs=regressor_kwargs)
        mm.input_fields = tuple(ds.theta_names)
        shapes = []
        for name in ds.converged_names:
            arr = ds.converged(name)
            shapes.append(tuple(arr.shape[1:]))
        mm.output_fields = tuple(ds.converged_names)
        mm.output_shapes = tuple(shapes)
        return mm

    # ------------------------------------------------------------------ entraînement
    def fit(self, X: np.ndarray, Y: np.ndarray) -> "MultiphysicsMetamodel":
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        self._n_outputs = Y.shape[1]

        self.xscaler = StandardScaler().fit(X)
        self.yscaler = StandardScaler().fit(Y)
        Xs = self.xscaler.transform(X)
        Ys = self.yscaler.transform(Y)

        if self.n_components is None:
            scores = Ys
        else:
            self.pca = PCA(n_components=self.n_components, svd_solver="full")
            scores = self.pca.fit_transform(Ys)

        self.model = _make_regressor(self.base, **self.regressor_kwargs)
        self.model.fit(Xs, scores)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self.xscaler.transform(np.asarray(X, dtype=float))
        scores = self.model.predict(Xs)
        if self.pca is not None:
            scores = self.pca.inverse_transform(scores)
        return self.yscaler.inverse_transform(scores)

    @property
    def explained_variance(self) -> float | None:
        """Fraction de variance des sorties conservée par l'ACP (sinon None)."""
        if self.pca is None:
            return None
        return float(np.sum(self.pca.explained_variance_ratio_))
