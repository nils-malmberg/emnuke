"""Point d'exploitation : paramètres libres θ de l'étude paramétrique.

θ ne contient que des **conditions d'exploitation** (puissance, débit,
température d'entrée, enrichissement) ; la géométrie et le maillage sont figés
pour l'étude. `build_solvers` assemble la chaîne couplée pour un θ donné, avec
la neutronique jouet (rapide, pour le pipeline complet) ou OpenMC (référence).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .solvers import (
    ChannelParams,
    ChannelSolver,
    FVRodParams,
    OpenMCConfig,
    OpenMCSolver,
    RodParams,
    ThermalFVSolver,
    ThermalRodSolver,
    ToyNeutronics,
)

#: noms des paramètres d'exploitation (θ), dans cet ordre
THETA_NAMES: tuple[str, ...] = (
    "power_w",
    "mdot_kg_s",
    "t_inlet_k",
    "enrichment_pct",
)

#: bornes physiques de l'étude paramétrique, dans l'ordre de THETA_NAMES
#:
#: Contrainte de validité : le solveur de canal est monophasique liquide et
#: Dittus-Boelter ne s'applique pas en ébullition. À 15.5 MPa l'eau sature à
#: hf ≈ 1630 kJ/kg ; le pire coin (70 kW, 0.25 kg/s, 570 K) donne une sortie à
#: ≈ 1600 kJ/kg (≈ 3 K de sous-refroidissement). Toute la boîte reste donc en
#: régime sous-refroidi — au-delà, il faudrait un modèle diphasique.
THETA_BOUNDS: tuple[tuple[float, float], ...] = (
    (40e3, 70e3),  # puissance par crayon (W)
    (0.25, 0.45),  # débit massique par canal (kg/s)
    (555.0, 570.0),  # température d'entrée eau (K)
    (3.0, 5.0),  # enrichissement U-235 (% massique)
)


@dataclass(frozen=True)
class OperatingPoint:
    """Point d'exploitation d'un crayon dans un canal REP.

    Seuls les quatre premiers champs varient dans l'étude paramétrique ; le
    reste (géométrie, maillage) est identique pour tous les θ.
    """

    power_w: float = 65e3
    mdot_kg_s: float = 0.30
    t_inlet_k: float = 565.0
    enrichment_pct: float = 3.0
    # --- géométrie figée
    n_nodes: int = 20
    height_m: float = 3.66
    pitch_m: float = 0.0126
    rod_diameter_m: float = 0.0095
    pressure_mpa: float = 15.5

    def to_vector(self) -> np.ndarray:
        """θ sous forme de vecteur (ordre de `THETA_NAMES`)."""
        return np.array([getattr(self, n) for n in THETA_NAMES], dtype=float)

    @classmethod
    def from_vector(cls, v, **fixed) -> "OperatingPoint":
        v = np.asarray(v, dtype=float).ravel()
        if v.shape != (len(THETA_NAMES),):
            raise ValueError(
                f"θ doit avoir {len(THETA_NAMES)} composantes, reçu {v.shape}"
            )
        return cls(**dict(zip(THETA_NAMES, v)), **fixed)


def build_solvers(
    theta: OperatingPoint,
    neutronique: str = "toy",
    work_dir: Path | str | None = None,
    openmc_kwargs: dict | None = None,
    thermal: str = "analytique",
) -> list:
    """Chaîne couplée [canal, thermique, neutronique] pour un θ donné.

    `neutronique` : "toy" (jouet instantané) ou "openmc" (référence coûteuse ;
    `work_dir` obligatoire, un sous-dossier par appel sera créé).
    `openmc_kwargs` : surcharges de `OpenMCConfig` (particles, batches,
    inactive, threads…) pour la neutronique OpenMC uniquement.
    `thermal` : "analytique" (conduction radiale à conductivités constantes,
    `ThermalRodSolver`) ou "fv" (volumes finis avec k(T) UO₂ de Fink,
    `ThermalFVSolver`) ; mêmes entrées/sorties, la boucle de Picard est
    inchangée.
    """
    cp = ChannelParams(
        pressure_mpa=theta.pressure_mpa,
        t_inlet_k=theta.t_inlet_k,
        mdot_kg_s=theta.mdot_kg_s,
        height_m=theta.height_m,
        pitch_m=theta.pitch_m,
        rod_diameter_m=theta.rod_diameter_m,
        n_nodes=theta.n_nodes,
    )
    rp = RodParams()
    channel = ChannelSolver(cp)
    if thermal == "analytique":
        thermal_solver = ThermalRodSolver(rp)
    elif thermal == "fv":
        thermal_solver = ThermalFVSolver(FVRodParams())
    else:
        raise ValueError(
            f"modèle thermique inconnu : {thermal!r} "
            "(attendu 'analytique' ou 'fv')"
        )

    if neutronique == "toy":
        neutro = ToyNeutronics(
            n_nodes=theta.n_nodes,
            height_m=theta.height_m,
            power_per_rod_w=theta.power_w,
            enrichment_pct=theta.enrichment_pct,
        )
    elif neutronique == "openmc":
        if work_dir is None:
            raise ValueError("work_dir est obligatoire avec la neutronique OpenMC")
        cfg = OpenMCConfig(
            n_nodes=theta.n_nodes,
            height_cm=theta.height_m * 100,
            pitch_cm=theta.pitch_m * 100,
            r_fuel_cm=rp.r_fuel_m * 100,
            r_clad_in_cm=rp.r_clad_in_m * 100,
            r_clad_out_cm=rp.r_clad_out_m * 100,
            power_per_rod_w=theta.power_w,
            enrichment_wpercent=theta.enrichment_pct,
            work_dir=Path(work_dir),
            **(openmc_kwargs or {}),
        )
        neutro = OpenMCSolver(cfg)
    else:
        raise ValueError(f"neutronique inconnue : {neutronique!r}")

    return [channel, thermal_solver, neutro]


def initial_state(theta: OperatingPoint) -> dict[str, np.ndarray]:
    """État initial de la boucle : puissance linéique uniforme.

    Les autres champs sont écrasés par les solveurs avant d'être lus (ordre
    canal → thermique → neutronique).
    """
    return {
        "linear_power_w_m": np.full(theta.n_nodes, theta.power_w / theta.height_m)
    }
