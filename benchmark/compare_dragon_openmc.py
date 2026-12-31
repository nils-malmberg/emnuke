"""Comparaison DRAGON vs OpenMC : pincell UO2 2D, maille réfléchissante.

Même géométrie radiale que le solveur DRAGON emnuke (pitch 1,26 ; r_fuel 0,41 ;
gaine 0,418–0,475 ; gap vide), mêmes formules de composition (réutilisées depuis
`dragon_solver`), eau S(α,β). OpenMC : ENDF/B-VIII.0 vs DRAGON : JEFF-3.1.1/SHEM-295.

Les keff DRAGON correspondants (DragonSolver, mêmes points) sont dans
docs/dragon.md ; les résultats OpenMC de la référence sont commités dans
`results_dragon_openmc.json`. Le script reprend les points déjà calculés depuis
ce fichier (reprise après interruption).

    OMP_NUM_THREADS=8 python benchmark/compare_dragon_openmc.py
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault(
    "OPENMC_CROSS_SECTIONS",
    "/home/nils/projects/emnuke/data/nuclear/endfb-viii.0-hdf5/cross_sections.xml",
)

import numpy as np
import openmc

from emnuke.solvers.dragon_solver import (
    uo2_atom_densities,
    water_atom_densities,
    zirconium_atom_densities,
)

PITCH = 1.26
WORK_DIR = Path(__file__).resolve().parent
R_FUEL = 0.41
R_CLAD_IN = 0.418
R_CLAD_OUT = 0.475
RHO_FUEL = 10.4
RHO_CLAD = 6.55


def build_model(enrichment, rho_water, t_fuel, t_clad, t_water):
    # --- matériaux (densités atomiques en atoms/barn-cm, mêmes formules que DRAGON)
    fuel = openmc.Material(name="fuel")
    fuel.set_density("g/cm3", RHO_FUEL)
    for nuc, n in uo2_atom_densities(enrichment, RHO_FUEL).items():
        fuel.add_nuclide(nuc, n)
    fuel.temperature = t_fuel

    clad = openmc.Material(name="clad")
    clad.set_density("g/cm3", RHO_CLAD)
    for nuc, n in zirconium_atom_densities(RHO_CLAD).items():
        clad.add_nuclide(nuc, n)
    clad.temperature = t_clad

    water = openmc.Material(name="water")
    rho = rho_water / 1000.0
    water.set_density("g/cm3", rho)
    for nuc, n in water_atom_densities(rho).items():
        water.add_nuclide(nuc, n)
    water.add_s_alpha_beta("c_H_in_H2O")
    water.temperature = t_water

    # --- géométrie : cellule 2D infinie en z, maille réfléchissante
    s_fuel = openmc.ZCylinder(r=R_FUEL)
    s_gap = openmc.ZCylinder(r=R_CLAD_IN)
    s_clad = openmc.ZCylinder(r=R_CLAD_OUT)
    h = PITCH / 2.0
    x_min = openmc.XPlane(-h, boundary_type="reflective")
    x_max = openmc.XPlane(h, boundary_type="reflective")
    y_min = openmc.YPlane(-h, boundary_type="reflective")
    y_max = openmc.YPlane(h, boundary_type="reflective")

    cells = []
    for name, region, mat, temp in [
        ("fuel", -s_fuel, fuel, t_fuel),
        ("gap", +s_fuel & -s_gap, None, None),  # vide
        ("clad", +s_gap & -s_clad, clad, t_clad),
        (
            "water",
            +s_clad & +x_min & -x_max & +y_min & -y_max,
            water,
            t_water,
        ),
    ]:
        cell = openmc.Cell(name=name, region=region)
        if mat is not None:
            cell.fill = mat
            cell.temperature = temp
        cells.append(cell)
    geometry = openmc.Geometry(cells)

    settings = openmc.Settings()
    settings.run_mode = "eigenvalue"
    settings.batches = 100
    settings.inactive = 30
    settings.particles = 100_000
    return openmc.Model(geometry=geometry, materials=openmc.Materials([fuel, clad, water]), settings=settings)


def run_point(label, enrichment, rho_water, t_fuel, t_clad, t_water):
    t0 = time.time()
    model = build_model(enrichment, rho_water, t_fuel, t_clad, t_water)
    sp_path = model.run(cwd=str(WORK_DIR))
    sp = openmc.StatePoint(sp_path)
    keff = sp.keff.nominal_value
    std = sp.keff.std_dev
    dt = time.time() - t0
    print(f"{label:44s} keff = {keff:.6f} ± {std:.6f}  ({dt:.0f} s)", flush=True)
    return keff, std


if __name__ == "__main__":
    import json

    points = [
        ("3%w, 600K, 715 kg/m3 (référence)", 3.0, 715.0, 600.0, 600.0, 600.0),
        ("5%w, 600K, 715 kg/m3", 5.0, 715.0, 600.0, 600.0, 600.0),
        ("3%w, 900K Doppler, 715 kg/m3", 3.0, 715.0, 900.0, 600.0, 600.0),
        ("3%w, 600K, eau 690 kg/m3", 3.0, 690.0, 600.0, 600.0, 600.0),
    ]
    results_path = WORK_DIR / "results_dragon_openmc.json"
    if results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        results = {}
    for label, enr, rho, tf, tc, tw in points:
        if label in results:
            print(f"{label:44s} déjà calculé (reprise)", flush=True)
            continue
        keff, std = run_point(label, enr, rho, tf, tc, tw)
        results[label] = {"keff": keff, "std_dev": std}
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
