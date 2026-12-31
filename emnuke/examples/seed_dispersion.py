"""Dispersion réelle de la puissance entre graines vs incertitude annoncée par OpenMC.

Usage :
    python examples/seed_dispersion.py                       # réglages par défaut
    python examples/seed_dispersion.py --inactive 300 --batches 450
    python examples/seed_dispersion.py --uniform-source      # ancienne source uniforme

Affiche aussi l'entropie de Shannon de la source (première graine) à quelques
cycles : elle doit être stable AVANT la fin des cycles inactifs.
"""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from emnuke.solvers import OpenMCConfig, OpenMCSolver
from emnuke.solvers.openmc_solver import read_entropy

ap = argparse.ArgumentParser()
ap.add_argument("--particles", type=int, default=10_000)
ap.add_argument("--batches", type=int, default=250)
ap.add_argument("--inactive", type=int, default=100)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--uniform-source", action="store_true")
args = ap.parse_args()

N = 20
z = (np.arange(N) + 0.5) / N
inputs = {
    "ring_temperatures": np.linspace(850, 1100, N)[:, None],  # n_rings = 1
    "t_clad_outer_k": np.linspace(570, 610, N),
    "t_coolant_k": np.linspace(565, 600, N),
    "rho_coolant_kg_m3": np.linspace(740, 680, N),
    "linear_power_w_m": 25e3 * np.cos(np.pi * (z - 0.5)),
}
base = OpenMCConfig(
    n_nodes=N,
    particles=args.particles,
    batches=args.batches,
    inactive=args.inactive,
    source_from_power=not args.uniform_source,
)

qs, annonce = [], []
for k in range(args.seeds):
    cfg = replace(base, seed=1000 * k, work_dir=Path(f"runs/seedcheck/seed_{k}"))
    solver = OpenMCSolver(cfg)
    out = solver.run(inputs)
    qs.append(out["linear_power_w_m"])
    annonce.append(out["linear_power_std_w_m"])
    if k == 0:
        ent = read_entropy(cfg.work_dir / "call_00001", cfg.batches)
        if ent is not None:
            pts = sorted({0, args.inactive // 4, args.inactive // 2, args.inactive - 1,
                          args.batches // 2, args.batches - 1})
            print("entropie de Shannon (cycle : valeur)")
            print("  " + "  ".join(f"{i + 1}: {ent[i]:.3f}" for i in pts))
            act = ent[args.inactive:]
            print(f"  actifs : moyenne {act.mean():.3f}, écart-type {act.std():.3f}")

qs, annonce = np.array(qs), np.array(annonce)
print(f"\nparticules={args.particles} cycles={args.batches} inactifs={args.inactive} "
      f"source={'uniforme' if args.uniform_source else 'pilotée par la puissance'}")
print("empirique (%) :", np.round(100 * qs.std(axis=0, ddof=1) / qs.mean(axis=0), 2))
print("annoncé   (%) :", np.round(100 * annonce.mean(axis=0) / qs.mean(axis=0), 2))
print("(estimation sur", args.seeds, "graines : incertitude relative de l'ordre de "
      f"{100 / np.sqrt(2 * (args.seeds - 1)):.0f} % sur chaque valeur empirique)")
