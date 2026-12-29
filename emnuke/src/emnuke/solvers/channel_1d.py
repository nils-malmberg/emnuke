"""Canal thermohydraulique 1D axial (monophasique liquide), crayon chauffé.

Modèle volontairement simple : bilan d'enthalpie axial + corrélation de
Dittus-Boelter. À remplacer plus tard par un code plus fidèle.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
from iapws import IAPWS97

from .base import Fields, Solver


@dataclass(frozen=True)
class ChannelParams:
    pressure_mpa: float = 15.5
    t_inlet_k: float = 565.0
    mdot_kg_s: float = 0.30  # débit par canal
    height_m: float = 3.66
    pitch_m: float = 0.0126
    rod_diameter_m: float = 0.0095
    n_nodes: int = 20


class ChannelSolver(Solver):
    name = "channel_1d"
    inputs = ("linear_power_w_m",)
    outputs = (
        "t_coolant_k",
        "rho_coolant_kg_m3",
        "t_clad_outer_k",
        "enthalpy_outlet_kj_kg",
    )

    def __init__(self, params: ChannelParams | None = None):
        self.params = params or ChannelParams()

    def run(self, inputs: Fields) -> dict[str, np.ndarray]:
        p = self.params
        q = np.asarray(inputs["linear_power_w_m"], dtype=float)
        if q.shape != (p.n_nodes,):
            raise ValueError(f"linear_power_w_m doit avoir la forme ({p.n_nodes},)")

        dz = p.height_m / p.n_nodes
        d = p.rod_diameter_m
        area = p.pitch_m**2 - pi * d**2 / 4.0
        d_h = 4.0 * area / (pi * d)
        mass_flux = p.mdot_kg_s / area

        h_in = IAPWS97(P=p.pressure_mpa, T=p.t_inlet_k).h  # kJ/kg
        dh = q * dz / p.mdot_kg_s / 1e3  # kJ/kg par maille
        h_out = h_in + np.cumsum(dh)
        h_mid = h_out - dh / 2.0

        t_cool = np.empty(p.n_nodes)
        rho = np.empty(p.n_nodes)
        t_wall = np.empty(p.n_nodes)
        for i in range(p.n_nodes):
            w = IAPWS97(P=p.pressure_mpa, h=h_mid[i])
            if w.mu is None or (w.x is not None and w.x > 0):
                raise ValueError(
                    "état diphasique (x > 0) dans le canal : le modèle "
                    "monophasique liquide + Dittus-Boelter n'est pas valide. "
                    "Réduire la puissance ou augmenter le débit (voir "
                    "THETA_BOUNDS pour le domaine de validité)."
                )
            re = mass_flux * d_h / w.mu
            pr = w.mu * w.cp * 1e3 / w.k
            nu = 0.023 * re**0.8 * pr**0.4  # Dittus-Boelter
            htc = nu * w.k / d_h
            flux = q[i] / (pi * d)
            t_cool[i] = w.T
            rho[i] = w.rho
            t_wall[i] = w.T + flux / htc

        return {
            "t_coolant_k": t_cool,
            "rho_coolant_kg_m3": rho,
            "t_clad_outer_k": t_wall,
            "enthalpy_outlet_kj_kg": np.asarray(h_out[-1]),
        }
