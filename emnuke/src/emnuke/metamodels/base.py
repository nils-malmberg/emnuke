"""Contrat commun aux métamodèles.

Chaque métamodèle remplace un solveur dans la boucle de couplage : il expose
`inputs` / `outputs` (mêmes noms de champs que le solveur remplacé) et une
méthode `run(inputs) -> outputs`, exactement comme `emnuke.solvers.base.Solver`.
Il expose en plus `fit(X, Y)` / `predict(X)` pour l'entraînement et
`save` / `load` pour la persistance.

Conventions :
- X : (n, d) entrées aplaties, dans l'ordre alphabétique de `inputs`
  (cf. `Dataset.training_pairs`) ;
- Y : (n, p) sorties aplaties, dans l'ordre alphabétique de `outputs`.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from ..solvers.base import Fields, Solver


class Metamodel(Solver, ABC):
    """Solveur entraînable : `run` vient de `Solver`, plus fit/predict/save."""

    #: ordre des champs d'entrée/sortie aplatifiés pour l'entraînement
    input_fields: tuple[str, ...] = ()
    output_fields: tuple[str, ...] = ()
    #: forme d'origine des sorties (ex. (20,) pour un champ axial), en ordre
    output_shapes: tuple[tuple[int, ...], ...] = ()

    @abstractmethod
    def fit(self, X: np.ndarray, Y: np.ndarray) -> "Metamodel":
        """Entraîne le modèle sur des paires (entrées aplaties, sorties aplaties)."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prédit les sorties aplaties pour des entrées aplaties (n, d)."""

    # ------------------------------------------------------------------ Solver
    def run(self, inputs: Fields) -> dict[str, np.ndarray]:
        """Appel compatible avec la boucle de couplage.

        Reconstruit la matrice d'entrées (concaténation alphabétique, comme
        `Dataset.training_pairs`), prédit, puis re-distribue les sorties dans
        les champs avec leur forme d'origine.
        """
        X = self._pack_inputs(inputs)
        Y = self.predict(X)
        return self._unpack_outputs(Y)

    def _pack_inputs(self, inputs: Fields) -> np.ndarray:
        if tuple(inputs.keys()) != self.input_fields and set(inputs) != set(self.input_fields):
            missing = set(self.input_fields) - set(inputs)
            raise KeyError(f"champs d'entrée manquants : {sorted(missing)}")
        cols = [np.asarray(inputs[k], dtype=float).reshape(1, -1) for k in self.input_fields]
        return np.concatenate(cols, axis=1)

    def _unpack_outputs(self, Y: np.ndarray) -> dict[str, np.ndarray]:
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        if Y.shape[0] != 1:
            raise ValueError("predict ne renvoie qu'une ligne pour un appel de solveur")
        out: dict[str, np.ndarray] = {}
        col = 0
        for name, shape in zip(self.output_fields, self.output_shapes):
            n = int(np.prod(shape)) if shape else 1
            chunk = Y[0, col : col + n]
            out[name] = chunk.reshape(shape) if shape else chunk.reshape(())
            col += n
        if col != Y.shape[1]:
            raise ValueError(
                f"sorties imprévisibles : {Y.shape[1]} colonnes pour "
                f"{sum(int(np.prod(s)) if s else 1 for s in self.output_shapes)} attendues"
            )
        return out

    # ------------------------------------------------------------ persistance
    def save(self, path: Path | str) -> Path:
        """Sauvegarde : JSON de métadonnées + poids pickle à côté."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        import pickle

        with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "kind": type(self).__name__,
                    "input_fields": list(self.input_fields),
                    "output_fields": list(self.output_fields),
                    "output_shapes": [list(s) for s in self.output_shapes],
                },
                f,
                indent=2,
            )
        with open(path.with_suffix(".pkl"), "wb") as f:
            pickle.dump(self, f)
        return path

    @staticmethod
    def load(path: Path | str) -> "Metamodel":
        path = Path(path)
        import pickle

        with open(path.with_suffix(".pkl"), "rb") as f:
            return pickle.load(f)


def standardizer() -> "Standardizer":
    """Normaliseur réutilisable (moyenne/écart-type), sérialisable."""
    return Standardizer()


class Standardizer:
    """Recentrage/réduction (z-score) ; `fit` puis `transform`/`inverse_transform`."""

    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0.0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def inverse_transform(self, Y: np.ndarray) -> np.ndarray:
        return np.asarray(Y, dtype=float) * self.std_ + self.mean_
