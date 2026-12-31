"""Conductivité thermique du combustible UO₂ — corrélation de Fink (2002).

Référence : J. K. Fink, « Thermophysical Properties of LWR Fuel Materials »,
rapport INSC — corrélation recommandée par ORNL/TM-2000-351 et IAEA
TECDOC-1496. Plage de validité 298–3120 K ; incertitude ± 10 % (298–2000 K),
± 20 % au-delà.

k₀(T) pour l'UO₂ **à 100 % de densité théorique** (TD), t = T/1000 :

    k₀ = 115,8 / (7,5408 + 17,692·t + 3,6142·t²) + 7410,5·t^(−5/2)·exp(−16,35/t)

[terme réticulaire + terme ambipolaire petit-polaron (Ronchi)].

Le combustible emnuke (ρ = 10,4 g/cm³, ρ_TD ≈ 10,97 g/cm³) est à ≈ 94,8 % TD :
la courbe **95 % TD** s'applique directement (écart < 1 %). Elle s'obtient en
divisant les coefficients de la courbe 100 % TD par 1,158 (facteur de
porosité type Maxwell-Eucken pour p = 0,05) :

    k₉₅ = 100,0 / (7,5408 + 17,692·t + 3,6142·t²) + 6400·t^(−5/2)·exp(−16,35/t)

Valeurs de contrôle (tableau IAEA TECDOC-1496, 95 % TD, W·m⁻¹·K⁻¹) :
298,15 K → 7,61 ; 600 → 5,14 ; 900 → 3,79 ; 1200 → 2,95 ; 1500 → 2,41 ;
1800 → 2,12 ; 2000 → 2,06 (minimum, puis remonte sous l'effet du terme
ambipolaire).
"""
from __future__ import annotations

import numpy as np

#: coefficients de la courbe 95 % TD (courbe 100 % TD / 1,158)
_A_LATTICE = 100.0
_B0 = 7.5408
_B1 = 17.692
_B2 = 3.6142
_A_AMBI = 6400.0
_C_AMBI = 16.35

#: valeurs de contrôle IAEA TECDOC-1496 (95 % TD) : (T [K], k [W·m⁻¹·K⁻¹])
REFERENCE_95TD: tuple[tuple[float, float], ...] = (
    (298.15, 7.61),
    (600.0, 5.14),
    (900.0, 3.79),
    (1200.0, 2.95),
    (1500.0, 2.41),
    (1800.0, 2.12),
    (2000.0, 2.06),
)


def conductivity_uo2(t_k: float | np.ndarray) -> np.ndarray:
    """Conductivité thermique de l'UO₂ à 95 % TD, en W·m⁻¹·K⁻¹.

    Corrélation de Fink (2002), valide 298–3120 K. Accepte un scalaire ou un
    tableau de températures [K] et renvoie un `np.ndarray` float.
    """
    t = np.asarray(t_k, dtype=float) / 1000.0
    lattice = _A_LATTICE / (_B0 + _B1 * t + _B2 * t * t)
    ambipolar = _A_AMBI * t**-2.5 * np.exp(-_C_AMBI / t)
    return lattice + ambipolar