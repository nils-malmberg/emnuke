"""Neutronique JOUET, uniquement pour tester la boucle de couplage.

Ce n'est PAS de la physique réaliste : forme axiale en cosinus modulée par la
densité du modérateur, keff avec coefficients de contre-réaction illustratifs.
À remplacer par OpenMC / OpenMOC / DRAGON via la même interface.
"""
from __future__ import annotations

import numpy as np

from .base import Fields, Solver


class ToyNeutronics(Solver):
    name = "toy_neutronics"
    inputs = ("t_fuel_avg_k", "rho_coolant_kg_m3")
    outputs = ("linear_power_w_m", "keff")

    def __init__(
        self,
        n_nodes: int = 20,
        height_m: float = 3.66,
        power_per_rod_w: float = 65e3,
        rho_ref: float = 720.0,
        t_fuel_ref_k: float = 900.0,
        alpha_rho: float = 0.8,
        doppler_per_k: float = -3e-5,
        moderator_coeff: float = 0.25,
        enrichment_pct: float = 3.0,
        enrichment_ref_pct: float = 3.0,
        keff_per_enrichment_pct: float = 0.01,
    ):
        self.n_nodes = n_nodes
        self.height_m = height_m
        self.power_per_rod_w = power_per_rod_w
        self.rho_ref = rho_ref
        self.t_fuel_ref_k = t_fuel_ref_k
        self.alpha_rho = alpha_rho
        self.doppler_per_k = doppler_per_k
        self.moderator_coeff = moderator_coeff
        # enrichissement massique en U235 (%). Dans le jouet il ne pilote que
        # keff (terme illustratif) ; dans OpenMC il change réellement la
        # composition du combustible.
        self.enrichment_pct = enrichment_pct
        self.enrichment_ref_pct = enrichment_ref_pct
        self.keff_per_enrichment_pct = keff_per_enrichment_pct

    def run(self, inputs: Fields) -> dict[str, np.ndarray]:
        t_fuel = np.asarray(inputs["t_fuel_avg_k"], dtype=float)
        rho = np.asarray(inputs["rho_coolant_kg_m3"], dtype=float)
        dz = self.height_m / self.n_nodes

        z = (np.arange(self.n_nodes) + 0.5) / self.n_nodes
        shape = np.cos(np.pi * (z - 0.5)) * (rho / self.rho_ref) ** self.alpha_rho
        q = self.power_per_rod_w * shape / (shape.sum() * dz)

        keff = (
            1.0
            + self.doppler_per_k * (t_fuel.mean() - self.t_fuel_ref_k)
            + self.moderator_coeff * (rho.mean() - self.rho_ref) / self.rho_ref
            + self.keff_per_enrichment_pct
            * (self.enrichment_pct - self.enrichment_ref_pct)
        )
        return {"linear_power_w_m": q, "keff": np.asarray(keff)}
