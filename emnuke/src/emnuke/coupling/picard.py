"""Boucle de couplage en point fixe (Picard) avec relaxation, puis moyennage.

Les solveurs sont exécutés dans l'ordre. Chacun lit dans un état partagé les
champs déclarés dans `solver.inputs` et y écrit ses `outputs`.

Deux régimes pour le champ `relaxed_key` (la puissance) :

1. Relaxation constante : state = (1-w) * ancien + w * nouveau.
   Suffisant pour des solveurs déterministes.
2. Moyennage (si `averaging_threshold` est donné) : dès que le résidu passe
   sous ce seuil, chaque nouvel échantillon est ajouté à une moyenne courante
   (moyenne de Robbins-Monro). Avec un solveur bruité (Monte Carlo) et des
   graines indépendantes, le bruit baisse en 1/sqrt(n). L'arrêt se fait sur
   l'erreur-type relative estimée à partir de la dispersion réelle des
   échantillons, et non sur l'incertitude annoncée par le code de calcul.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from emnuke.solvers.base import Solver


@dataclass
class CoupledResult:
    converged: bool
    iterations: int
    residuals: list[float] = field(default_factory=list)
    state: dict[str, np.ndarray] = field(default_factory=dict)
    n_samples: int = 0  # échantillons moyennés (0 sans moyennage)
    standard_error: float | None = None  # erreur-type relative de la puissance moyennée


class CoupledLoop:
    def __init__(
        self,
        solvers: Sequence[Solver],
        relaxed_key: str = "linear_power_w_m",
        relaxation: float = 0.7,
        tol: float = 1e-6,
        max_iter: int = 100,
        verbose: bool = False,
        averaging_threshold: float | None = None,
        min_samples: int = 5,
        se_tol: float = 1e-2,
    ):
        if not 0.0 < relaxation <= 1.0:
            raise ValueError("relaxation doit être dans ]0, 1]")
        if min_samples < 2:
            raise ValueError("min_samples doit être >= 2")
        self.solvers = list(solvers)
        self.relaxed_key = relaxed_key
        self.relaxation = relaxation
        self.tol = tol
        self.max_iter = max_iter
        self.verbose = verbose
        self.averaging_threshold = averaging_threshold
        self.min_samples = min_samples
        self.se_tol = se_tol

    def run(self, initial_state: dict[str, np.ndarray]) -> CoupledResult:
        key = self.relaxed_key
        state = {k: np.asarray(v, dtype=float).copy() for k, v in initial_state.items()}
        residuals: list[float] = []

        averaging = False
        n_avg = 0
        mean = m2 = None  # moyenne courante et somme des carrés des écarts (Welford)
        se: float | None = None

        for it in range(1, self.max_iter + 1):
            old = state[key].copy()
            for solver in self.solvers:
                try:
                    args = {k: state[k] for k in solver.inputs}
                except KeyError as exc:
                    raise KeyError(
                        f"{solver.name} attend le champ {exc} absent de l'état"
                    ) from exc
                for name, value in solver.run(args).items():
                    value = np.asarray(value, dtype=float)
                    if name != key:
                        state[name] = value
                    elif averaging:
                        n_avg += 1
                        delta = value - mean
                        mean = mean + delta / n_avg
                        m2 = m2 + delta * (value - mean)
                        state[key] = mean.copy()
                    else:
                        w = self.relaxation
                        state[key] = (1.0 - w) * old + w * value

            res = float(np.linalg.norm(state[key] - old) / np.linalg.norm(old))
            residuals.append(res)

            if averaging:
                se = None
                if n_avg >= 2:
                    var_sum = float(m2.sum()) / (n_avg - 1)
                    se = float(np.sqrt(var_sum / n_avg) / np.linalg.norm(mean))
            if self.verbose:
                keff = state.get("keff")
                extra = f"  keff = {float(keff):.5f}" if keff is not None else ""
                if averaging:
                    se_txt = f"{se:.2e}" if se is not None else "n/a"
                    print(
                        f"[couplage] itération {it:3d}  moyennage n={n_avg:3d}  "
                        f"erreur-type = {se_txt}{extra}",
                        flush=True,
                    )
                else:
                    print(f"[couplage] itération {it:3d}  résidu = {res:.3e}{extra}", flush=True)

            if averaging:
                if n_avg >= self.min_samples and se is not None and se < self.se_tol:
                    return CoupledResult(True, it, residuals, state, n_avg, se)
            else:
                if res < self.tol:
                    return CoupledResult(True, it, residuals, state)
                if self.averaging_threshold is not None and res < self.averaging_threshold:
                    averaging = True
                    n_avg = 0
                    mean = np.zeros_like(state[key])
                    m2 = np.zeros_like(state[key])

        return CoupledResult(False, self.max_iter, residuals, state, n_avg, se)
