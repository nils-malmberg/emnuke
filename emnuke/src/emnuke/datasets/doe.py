"""Plan d'expériences dans θ : échantillonnage reproductible.

Deux méthodes via `scipy.stats.qmc` :
- « latin » : hypercube latin (strength=1), projection uniforme sur chaque axe ;
- « sobol » : suite de Sobol balayée (scramble=True), meilleure couverture.

Les points sont générés dans le cube unité puis mis à l'échelle vers
`THETA_BOUNDS` : le même (seed, n, method) redonne exactement le même plan.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from ..operating import THETA_BOUNDS, THETA_NAMES


def sample_theta(
    n: int, method: str = "latin", seed: int = 0
) -> np.ndarray:
    """Plan d'expériences : (n, len(THETA_NAMES)) dans les bornes physiques."""
    if method == "latin":
        sampler = qmc.LatinHypercube(d=len(THETA_BOUNDS), seed=seed, strength=1)
    elif method == "sobol":
        sampler = qmc.Sobol(d=len(THETA_BOUNDS), seed=seed, scramble=True)
    else:
        raise ValueError(f"méthode inconnue : {method!r} (« latin » ou « sobol »)")
    u = sampler.random(n)
    lo = np.array([b[0] for b in THETA_BOUNDS])
    hi = np.array([b[1] for b in THETA_BOUNDS])
    return qmc.scale(u, lo, hi)


def theta_names() -> tuple[str, ...]:
    return THETA_NAMES
