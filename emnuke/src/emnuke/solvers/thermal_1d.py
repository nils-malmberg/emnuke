"""Conduction radiale 1D dans un crayon (pastille, jeu, gaine).

Version analytique à conductivités constantes. Étape suivante naturelle :
k(T) avec un solveur en volumes finis radial.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import log, pi

import numpy as np

from .base import Fields, Solver


@dataclass(frozen=True)
class RodParams:
    r_fuel_m: float = 4.1e-3
    r_clad_in_m: float = 4.18e-3
    r_clad_out_m: float = 4.75e-3
    k_fuel_w_m_k: float = 3.0
    k_clad_w_m_k: float = 17.0
    h_gap_w_m2_k: float = 5000.0


class ThermalRodSolver(Solver):
    name = "thermal_rod_1d"
    inputs = ("linear_power_w_m", "t_clad_outer_k")
    outputs = ("t_fuel_avg_k", "t_fuel_center_k", "ring_temperatures")

    def __init__(self, params: RodParams | None = None):
        self.params = params or RodParams()

    def run(self, inputs: Fields) -> dict[str, np.ndarray]:
        p = self.params
        q = np.asarray(inputs["linear_power_w_m"], dtype=float)
        t_co = np.asarray(inputs["t_clad_outer_k"], dtype=float)

        dt_clad = q * log(p.r_clad_out_m / p.r_clad_in_m) / (2 * pi * p.k_clad_w_m_k)
        dt_gap = q / (2 * pi * p.r_fuel_m * p.h_gap_w_m2_k)
        t_fuel_surface = t_co + dt_clad + dt_gap
        t_center = t_fuel_surface + q / (4 * pi * p.k_fuel_w_m_k)
        t_avg = t_fuel_surface + q / (8 * pi * p.k_fuel_w_m_k)
        return {
            "t_fuel_avg_k": t_avg,
            "t_fuel_center_k": t_center,
            # profil radialement plat : un seul anneau, égal à la moyenne
            "ring_temperatures": t_avg[:, None],
        }
