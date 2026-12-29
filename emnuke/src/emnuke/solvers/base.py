"""Interface commune à tous les solveurs.

Un « solveur » peut être un code de calcul (OpenMC, OpenMOC, DRAGON, modèle
Python simple) ou un métamodèle entraîné. Tant qu'il respecte cette interface,
on peut l'échanger avec un autre dans la boucle de couplage sans rien changer.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping

import numpy as np

Fields = Mapping[str, np.ndarray]


class Solver(ABC):
    name: str = "solver"
    #: noms des champs lus en entrée
    inputs: tuple[str, ...] = ()
    #: noms des champs produits en sortie
    outputs: tuple[str, ...] = ()

    @abstractmethod
    def run(self, inputs: Fields) -> dict[str, np.ndarray]:
        """Calcule les sorties à partir des entrées (tableaux numpy)."""
