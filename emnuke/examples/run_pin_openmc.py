"""Boucle couplée avec OpenMC (à lancer dans l'environnement conda).

Prérequis : `openmc` dans le PATH et OPENMC_CROSS_SECTIONS défini (ou passé
via OpenMCConfig.cross_sections).

Le bruit Monte Carlo est traité par moyennage des itérations : on s'arrête
quand l'erreur-type relative de la puissance moyenne passe sous `se_tol`,
estimée sur la dispersion réelle entre itérations (pas sur l'incertitude
annoncée par OpenMC, qui est trop optimiste pour un crayon de 3,66 m).
"""
import numpy as np

from emnuke.coupling import CoupledLoop
from emnuke.solvers import (
    ChannelParams,
    ChannelSolver,
    OpenMCConfig,
    OpenMCSolver,
    RodParams,
    ThermalRodSolver,
)

N = 20
cp = ChannelParams(n_nodes=N)
rp = RodParams()

# La géométrie OpenMC est dérivée des mêmes paramètres que les autres solveurs
cfg = OpenMCConfig(
    n_nodes=N,
    height_cm=cp.height_m * 100,
    pitch_cm=cp.pitch_m * 100,
    r_fuel_cm=rp.r_fuel_m * 100,
    r_clad_in_cm=rp.r_clad_in_m * 100,
    r_clad_out_cm=rp.r_clad_out_m * 100,
    particles=10_000,
    batches=250,
    inactive=100,
)

loop = CoupledLoop(
    [ChannelSolver(cp), ThermalRodSolver(rp), OpenMCSolver(cfg)],
    relaxation=0.5,
    averaging_threshold=0.1,  # on passe au moyennage quand le résidu < 10 %
    min_samples=5,
    se_tol=0.02,  # erreur-type relative visée sur la puissance
    max_iter=15,
    verbose=True,
)
res = loop.run({"linear_power_w_m": np.full(N, cfg.power_per_rod_w / cp.height_m)})
s = res.state
print(f"\nconvergé: {res.converged} en {res.iterations} itérations "
      f"({res.n_samples} échantillons moyennés)")
if res.standard_error is not None:
    print(f"erreur-type relative sur la puissance : {100 * res.standard_error:.2f} %")
print(f"keff (dernier échantillon) = {float(s['keff']):.5f}")
print(f"puissance linéique max : {s['linear_power_w_m'].max() / 1e3:.1f} kW/m")
print(f"T combustible centre max: {s['t_fuel_center_k'].max():.0f} K")
