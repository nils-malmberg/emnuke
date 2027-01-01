"""Enregistrement des appels de solveurs pendant la boucle couplée.

`LoggingSolver` encapsule un `Solver` et mémorise chaque couple
(entrées → sorties). Ces couples sont exactement les données d'entraînement
des métamodèles mono-physiques : quelle que soit l'itérée de Picard, chaque
solveur doit rester valide. `run_case` exécute une boucle complète pour un θ
et rassemble trajectoires + état convergé (données du métamodèle
multiphysique).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..coupling import CoupledLoop
from ..operating import OperatingPoint, build_solvers, initial_state
from ..solvers.base import Fields, Solver


class LoggingSolver(Solver):
    """Encapsule un solveur et journalise chaque appel (entrées → sorties)."""

    def __init__(self, solver: Solver):
        self._solver = solver
        self.name = solver.name
        self.inputs = solver.inputs
        self.outputs = solver.outputs
        self.calls: list[dict[str, np.ndarray]] = []

    def run(self, inputs: Fields) -> dict[str, np.ndarray]:
        outputs = self._solver.run(inputs)
        self.calls.append(
            {
                "inputs": {k: np.asarray(v, copy=True) for k, v in inputs.items()},
                "outputs": {k: np.asarray(v, copy=True) for k, v in outputs.items()},
            }
        )
        return outputs


def run_case(
    theta: OperatingPoint,
    neutronique: str = "toy",
    work_dir: Path | str | None = None,
    loop_kwargs: dict | None = None,
    openmc_kwargs: dict | None = None,
    dragon_kwargs: dict | None = None,
    thermal: str = "analytique",
    n_rings: int = 1,
) -> dict:
    """Boucle couplée complète pour un θ, avec journalisation.

    `openmc_kwargs` : surcharges de `OpenMCConfig` (statistique Monte Carlo,
    threads…) pour neutronique="openmc".
    `dragon_kwargs` : surcharges de `DragonConfig` (executable, threads,
    timeout_s…) pour neutronique="dragon".
    `thermal` : "analytique" ou "fv" (voir `build_solvers`).
    `n_rings` : anneaux radiaux de combustible (champ `ring_temperatures`).

    Retourne un dictionnaire :
    - `theta` : vecteur (4,) ;
    - `converged` : état final {champ → tableau} ;
    - `converged_flag`, `iterations`, `residuals`, `n_samples`,
      `standard_error` : diagnostics de la boucle ;
    - `trajectories` : {solveur → [{"inputs": {...}, "outputs": {...}}, ...]}.
    """
    kwargs = {"relaxation": 0.7, "tol": 1e-6, "max_iter": 100}
    if loop_kwargs:
        kwargs.update(loop_kwargs)
    if neutronique == "openmc":
        # moyennage de Robbins-Monro dès que le résidu passe sous 10 % ;
        # plafond large : le critère se < 2 % demande typiquement jusqu'à ~21
        # itérations sur le DOE (mesuré sur 32 cas), 15 tronquerait la moitié
        kwargs.setdefault("averaging_threshold", 0.1)
        kwargs.setdefault("min_samples", 5)
        kwargs.setdefault("se_tol", 0.02)
        kwargs.setdefault("max_iter", 30)

    raw = build_solvers(theta, neutronique=neutronique, work_dir=work_dir,
                        openmc_kwargs=openmc_kwargs, dragon_kwargs=dragon_kwargs,
                        thermal=thermal, n_rings=n_rings)
    logged = [LoggingSolver(s) for s in raw]
    loop = CoupledLoop(logged, **kwargs)
    res = loop.run(initial_state(theta))

    trajectories = {s.name: s.calls for s in logged}
    return {
        "theta": np.asarray(theta.to_vector(), dtype=float),
        "converged": {k: np.asarray(v, copy=True) for k, v in res.state.items()},
        "converged_flag": bool(res.converged),
        "iterations": int(res.iterations),
        "residuals": [float(r) for r in res.residuals],
        "n_samples": int(res.n_samples),
        "standard_error": res.standard_error,
        "trajectories": trajectories,
    }
