"""Métamodèles remplaçant les solveurs dans la boucle de couplage.

Deux usages (cf. `pipeline`) :

- **chaîne « C »** : un métamodèle mono-physique par solveur, entraîné sur
  les paires (entrées → sorties) de tous ses appels de Picard ;
- **métamodèle « M »** : un seul modèle multiphysique, θ → état convergé.

Familles : processus gaussien (`gp`), chaos polynomial (`pce`), MLP (`mlp`),
baselines linéaires/arbres (`baselines`), modèle physique calibré (`physics`),
PINN expérimental (`pinn`). Tous respectent l'interface `Solver` : la boucle
de Picard (`emnuke.coupling`) ne change pas.
"""

from .base import Metamodel, Standardizer
from .baselines import ExtraTrees, LinearRegression, RandomForest, Ridge
from .gp import GaussianProcess
from .mlp import MLP
from .multiphysics import MultiphysicsMetamodel
from .pce import PolynomialChaos
from .pipeline import (
    build_chain,
    configure,
    run_chain,
    train_chain,
    train_monophysics,
    train_multiphysics,
)

# `physics` (iapws) et `pinn` (torch) sont importés à la demande : leurs
# dépendances sont facultatives (extras pyproject).


def calibrated_physics(**kwargs):
    """Modèle physique réduit calibré (nécessite iapws)."""
    from .physics import CalibratedPhysics

    return CalibratedPhysics(**kwargs)


def conduction_pinn(**kwargs):
    """PINN de conduction radiale (nécessite torch)."""
    from .pinn import ConductionPINN

    return ConductionPINN(**kwargs)


__all__ = [
    "Metamodel",
    "Standardizer",
    "GaussianProcess",
    "PolynomialChaos",
    "MLP",
    "Ridge",
    "LinearRegression",
    "RandomForest",
    "ExtraTrees",
    "MultiphysicsMetamodel",
    "build_chain",
    "configure",
    "run_chain",
    "train_chain",
    "train_monophysics",
    "train_multiphysics",
    "calibrated_physics",
    "conduction_pinn",
]