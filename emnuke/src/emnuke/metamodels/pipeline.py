"""Pipeline d'entraînement : Dataset → métamodèles → chaîne couplée.

Deux usages du benchmark :

- **chaîne « C »** : chaque solveur de la boucle est remplacé par un
  métamodèle mono-physique entraîné sur les paires (entrées → sorties) de
  tous ses appels de Picard (`Dataset.training_pairs`) ;
- **métamodèle « M »** : un seul modèle multiphysique entraîne la carte
  θ → état convergé (`MultiphysicsMetamodel.from_dataset`).

Les métamodèles respectent l'interface `Solver` : la boucle de Picard ne
change pas, on remplace simplement les solveurs.
"""
from __future__ import annotations

import numpy as np

from ..coupling import CoupledLoop
from ..operating import OperatingPoint, initial_state
from ..solvers.base import Solver
from .base import Metamodel
from .multiphysics import MultiphysicsMetamodel


def _factory(kind: str, **kwargs) -> Metamodel:
    """Fabrique un métamodèle mono-physique à partir d'une étiquette."""
    if kind == "gp":
        from .gp import GaussianProcess

        return GaussianProcess(**kwargs)
    if kind == "pce":
        from .pce import PolynomialChaos

        return PolynomialChaos(**kwargs)
    if kind == "mlp":
        from .mlp import MLP

        return MLP(**kwargs)
    if kind == "ridge":
        from .baselines import Ridge

        return Ridge(**kwargs)
    if kind == "linear":
        from .baselines import LinearRegression

        return LinearRegression(**kwargs)
    if kind == "rf":
        from .baselines import RandomForest

        return RandomForest(**kwargs)
    if kind == "et":
        from .baselines import ExtraTrees

        return ExtraTrees(**kwargs)
    if kind == "pinn":
        from .pinn import ConductionPINN

        return ConductionPINN(**kwargs)
    raise ValueError(f"métamodèle inconnu : {kind!r}")


def configure(mm: Metamodel, ds, solver: str) -> Metamodel:
    """Renseigne champs et formes d'origine du métamodèle depuis le Dataset."""
    entry = ds._traj[solver]
    in_fields = sorted(entry["in"])
    out_fields = sorted(entry["out"])
    n_calls = entry["offsets"][-1]
    mm.input_fields = tuple(in_fields)
    mm.output_fields = tuple(out_fields)
    mm.output_shapes = tuple(
        entry["out"][f].shape[1:] for f in out_fields
    )
    mm.name = f"mm_{solver}"
    mm.inputs = tuple(in_fields)
    mm.outputs = tuple(out_fields)
    return mm


def train_monophysics(ds, solver: str, kind: str = "mlp", **kwargs) -> Metamodel:
    """Entraîne un métamodèle mono-physique pour `solver` sur tous les appels."""
    X, Y, _, _ = ds.training_pairs(solver)
    mm = _factory(kind, **kwargs)
    configure(mm, ds, solver)
    # le PINN sait avaler les paires aplaties (n, 40) comme les paires nodales
    mm.fit(X, Y)
    return mm


def train_chain(ds, kind: str = "mlp", **kwargs) -> dict[str, Metamodel]:
    """Entraîne un métamodèle par solveur du jeu (même `kind` pour tous)."""
    return {s: train_monophysics(ds, s, kind=kind, **kwargs) for s in ds.solver_names}


#: noms possibles du solveur thermique dans la boucle (analytique ou volumes
#: finis k(T)) ; un seul des deux est présent dans le jeu de données
THERMAL_NAMES: tuple[str, ...] = ("thermal_rod_1d", "thermal_rod_fv")


def build_chain(models: dict[str, Solver]) -> list[Solver]:
    """Ordonne les métamodèles comme la boucle : canal → thermique → neutronique.

    Le solveur thermique est indifférencié : `thermal_rod_1d` (analytique) ou
    `thermal_rod_fv` (volumes finis k(T)) convient, pour peu qu'un seul des
    deux soit présent.
    """
    thermal = next((s for s in THERMAL_NAMES if s in models), None)
    if thermal is None or "channel_1d" not in models:
        raise ValueError(
            "métamodèles manquants : channel_1d et un solveur thermique "
            f"({' ou '.join(THERMAL_NAMES)}) sont requis"
        )
    order = ["channel_1d", thermal]
    neutro = [s for s in models if s not in order]
    if len(neutro) != 1:
        raise ValueError(f"un seul solveur neutronique attendu, trouvé : {neutro}")
    return [models[s] for s in order + neutro]


def run_chain(
    models: dict[str, Solver],
    theta: OperatingPoint,
    loop_kwargs: dict | None = None,
) -> "CoupledLoop":
    """Boucle de Picard avec la chaîne de métamodèles (même API que d'habitude)."""
    kwargs = {"relaxation": 0.7, "tol": 1e-6, "max_iter": 100}
    if loop_kwargs:
        kwargs.update(loop_kwargs)
    loop = CoupledLoop(build_chain(models), **kwargs)
    return loop.run(initial_state(theta))


def train_multiphysics(ds, kind: str = "mlp", n_components=None, **kwargs) -> MultiphysicsMetamodel:
    """Entraîne le métamodèle multiphysique θ → état convergé."""
    mm = MultiphysicsMetamodel.from_dataset(ds, base=kind, n_components=n_components)
    M, _ = ds.converged_matrix()
    mm.fit(ds.theta, M)
    return mm
