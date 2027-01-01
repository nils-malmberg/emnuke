"""Tests du solveur DRAGON qui ne nécessitent PAS le binaire ni la bibliothèque.

On vérifie la génération des entrées (template Jinja `.x2m`), les formules de
composition (validées contre le banc Rowland et le run de cohérence emnuke),
l'extraction du keff depuis le listing, et les garde-fous. Une exécution
DRAGON simulée (`FakeDragon`) teste la boucle `run` sans lancer le binaire.
"""
import re
from pathlib import Path

import numpy as np
import pytest

from emnuke.coupling import CoupledLoop
from emnuke.solvers import (
    ChannelParams,
    ChannelSolver,
    DragonConfig,
    DragonSolver,
    RodParams,
    ThermalRodSolver,
)
from emnuke.solvers.dragon_solver import (
    _dragon_real,
    parse_keff,
    uo2_atom_densities,
    water_atom_densities,
    zirconium_atom_densities,
)

N = 20  # nombre de mailles axiales des solveurs canal/thermique

# valeurs du run de cohérence emnuke (keff = 1,325976), en 1e24 atomes/cm3
SANITY_FUEL = {"U235": 7.0466e-4, "U238": 2.2496e-2, "O16": 4.6402e-2}
SANITY_CLAD = {
    "Zr90": 2.2247e-2,
    "Zr91": 4.8515e-3,
    "Zr92": 7.4156e-3,
    "Zr94": 7.5151e-3,
    "Zr96": 1.2107e-3,
}
SANITY_WATER = {"H1": 4.7802e-2, "O16": 2.3901e-2}

LISTING_FACTICE = (
    " ++ TRACKING CALLED=   7 TIMES FINAL KINF= 1.325976E+00"
    " FINAL KEFF= 1.325976E+00 B2= 0.00000E+00 PRECISION= 1.77E-07\n"
    " normal end of execution for dragon 5  Version 5.1.0\n"
)


def make_inputs(n_rings=1):
    """Entrées du run de cohérence : 600 K partout, eau 715 kg/m3.

    `ring_temperatures` est fournie sous la forme `(n_mailles, n_rings)`
    (celle du solveur thermique) ; DRAGON en fait la moyenne axiale par anneau.
    """
    return {
        "ring_temperatures": np.full((20, n_rings), 600.0),
        "t_clad_outer_k": np.array([600.0]),
        "t_coolant_k": np.array([600.0]),
        "rho_coolant_kg_m3": np.array([715.0]),
    }


def make_config(tmp_path, **kw):
    return DragonConfig(work_dir=tmp_path, **kw)


# ------------------------------------------------------------- composition
def test_uo2_atom_densities_match_sanity_values():
    d = uo2_atom_densities(3.0, 10.4)
    for name, ref in SANITY_FUEL.items():
        assert d[name] == pytest.approx(ref, rel=1e-3), name


def test_water_and_zirconium_densities_match_sanity_values():
    w = water_atom_densities(0.715)
    for name, ref in SANITY_WATER.items():
        assert w[name] == pytest.approx(ref, rel=1e-3), name
    z = zirconium_atom_densities(6.55)
    for name, ref in SANITY_CLAD.items():
        assert z[name] == pytest.approx(ref, rel=1e-3), name


def test_enrichment_conversion():
    # 3 % massique en U235 ~ 3,04 % atomique ; O/U = 2 en fraction atomique
    d = uo2_atom_densities(3.0, 10.4)
    x5 = d["U235"] / (d["U235"] + d["U238"])
    assert 0.0295 < x5 < 0.0310
    assert d["O16"] == pytest.approx(2.0 * (d["U235"] + d["U238"]))


def test_dragon_real_formatting():
    # notation DRAGON : pas de zéro dans l'exposant, 5 chiffres significatifs
    assert _dragon_real(7.0466e-4) == "7.0466E-4"
    assert _dragon_real(2.2496e-2) == "2.2496E-2"
    assert _dragon_real(3.76439e-6, sig=6) == "3.76439E-6"


# ------------------------------------------------------------- parsing keff
def test_parse_keff_from_listing():
    assert parse_keff(LISTING_FACTICE) == pytest.approx(1.325976)


def test_parse_keff_takes_last_occurrence():
    line = (
        " ++ TRACKING CALLED=   7 TIMES FINAL KINF= 1.100000E+00"
        " FINAL KEFF= 1.100000E+00 B2= 0.00000E+00 PRECISION= 1.00E-07\n"
    )
    assert parse_keff(line + LISTING_FACTICE) == pytest.approx(1.325976)


def test_parse_keff_missing_raises():
    with pytest.raises(RuntimeError, match="FINAL KEFF"):
        parse_keff("aucune ligne utile")


# ------------------------------------------------------------- rendu template
def test_inputs_are_rendered(tmp_path):
    solver = DragonSolver(make_config(tmp_path))
    files = solver.write_inputs(make_inputs(), tmp_path / "run")
    assert [f.name for f in files] == ["pin.x2m"]
    text = (tmp_path / "run" / "pin.x2m").read_text(encoding="utf-8")
    # structure de la chaîne minimale validée
    assert "LINKED_LIST GEOM TRACK_SS TRACK LIBRARY LIBRARY2 CP CALC ;" in text
    assert "MODULE LIB: GEO: SYBILT: G2S: SALT: MAC: USS: ASM: FLU: ;" in text
    assert "RADIUS 0.0 0.41 0.418 0.475" in text
    assert "MIX 1 2 3 4" in text
    assert "MESHX 0.0 1.26 MESHY 0.0 1.26" in text
    assert "GRMIN 52" in text
    assert "TYPE K" in text
    # toutes les variables Jinja ont été résolues
    assert "{{" not in text and "}}" not in text


def test_rendered_script_contains_sanity_densities(tmp_path):
    solver = DragonSolver(make_config(tmp_path))
    solver.write_inputs(make_inputs(), tmp_path / "run")
    text = (tmp_path / "run" / "pin.x2m").read_text(encoding="utf-8")
    fuel = uo2_atom_densities(3.0, 10.4)
    clad = zirconium_atom_densities(6.55)
    water = water_atom_densities(0.715)
    assert f"U235    = U235   {_dragon_real(fuel['U235'])} 1" in text
    assert f"U238    = U238   {_dragon_real(fuel['U238'])} 1" in text
    assert f"O16     = O16    {_dragon_real(fuel['O16'])}" in text
    assert "O16     = O16    3.76439E-6" in text  # gap quasi-vide
    assert f"Zr90    = Zr90   {_dragon_real(clad['Zr90'])} 2" in text
    assert f"H1      = H1     {_dragon_real(water['H1'])}" in text
    assert f"O16     = O16    {_dragon_real(water['O16'])}" in text
    # les 4 mélanges portent la température de leur région
    assert "MIX 1 600.0" in text
    assert "MIX 4 600.0" in text


def test_water_density_follows_input(tmp_path):
    solver = DragonSolver(make_config(tmp_path))
    inputs = make_inputs()
    inputs["rho_coolant_kg_m3"] = np.array([690.0])  # 0,690 g/cm3
    solver.write_inputs(inputs, tmp_path / "run")
    text = (tmp_path / "run" / "pin.x2m").read_text(encoding="utf-8")
    water = water_atom_densities(0.690)
    assert f"H1      = H1     {_dragon_real(water['H1'])}" in text


# ------------------------------------------------------------- hygiène répertoire
def test_prepare_run_dir_removes_stale_intermediates(tmp_path):
    """Régression : un run DRAGON abandonné (XABORT) laisse des intermédiaires
    CLE (``UOX_TBH``, ``TF_EXC``, ...) que le run suivant refuse d'écraser
    (``unable to open file``). ``_prepare_run_dir`` repart d'un répertoire
    vierge : tout est supprimé sauf la symlink bibliothèque, les modules
    d'assertion CLE et le script ``.x2m`` déjà rendu par ``write_inputs``."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name in ("assertS.c2m", "assertV.c2m"):
        (data_dir / name).write_text("", encoding="utf-8")
    cfg = make_config(
        tmp_path,
        draglib_dir=tmp_path / "lib",  # la cible du symlink n'a pas d'importance
        dragon_data_dir=data_dir,
    )
    solver = DragonSolver(cfg)
    run_dir = tmp_path / "run"
    solver.write_inputs(make_inputs(), run_dir)
    # résidus typiques d'un run abandonné
    for name in ("UOX_TBH", "TF_EXC", "lib_DUMMY", "main.o2m"):
        (run_dir / name).write_text("residu", encoding="utf-8")
    (run_dir / "sous_repertoire").mkdir()
    (run_dir / "sous_repertoire" / "fichier").write_text("residu", encoding="utf-8")

    solver._prepare_run_dir(run_dir)

    assert {p.name for p in run_dir.iterdir()} == {
        "pin.x2m",
        "DLIB_295",
        "assertS.c2m",
        "assertV.c2m",
    }
    assert (run_dir / "DLIB_295").is_symlink()
    assert (run_dir / "pin.x2m").read_text(encoding="utf-8")  # non écrasé


# ------------------------------------------------------------- multi-anneaux
def test_multi_ring_geometry(tmp_path):
    solver = DragonSolver(make_config(tmp_path, n_rings=3))
    solver.write_inputs(make_inputs(n_rings=3), tmp_path / "run")
    text = (tmp_path / "run" / "pin.x2m").read_text(encoding="utf-8")
    # 3 anneaux + gap + gaine + eau : 6 régions, 6 mélanges
    assert "CARCEL 5" in text
    assert "RADIUS 0.0 0.136667 0.273333 0.41 0.418 0.475" in text
    assert "MIX 1 2 3 4 5 6" in text
    assert "NMIX 6" in text
    assert "MESHX 0.0 1.26 MESHY 0.0 1.26" in text
    # gap / gaine / eau : mélanges 4, 5, 6 avec leurs températures
    assert "MIX 4 600.0" in text
    assert "MIX 5 600.0" in text
    assert "MIX 6 600.0" in text


def test_ring_ordering_follows_columns(tmp_path):
    # moyenne axiale par colonne : anneau 1 (intérieur) = première colonne
    solver = DragonSolver(make_config(tmp_path, n_rings=3))
    inputs = make_inputs(n_rings=3)
    inputs["ring_temperatures"] = np.tile(
        np.array([[800.0, 900.0, 1000.0]]), (20, 1)
    )
    solver.write_inputs(inputs, tmp_path / "run")
    text = (tmp_path / "run" / "pin.x2m").read_text(encoding="utf-8")
    assert "MIX 1 800.0" in text
    assert "MIX 2 900.0" in text
    assert "MIX 3 1000.0" in text


def test_vector_ring_input_accepted(tmp_path):
    # forme directe (n_rings,) sans dimension maille
    solver = DragonSolver(make_config(tmp_path, n_rings=2))
    inputs = make_inputs(n_rings=2)
    inputs["ring_temperatures"] = np.array([700.0, 900.0])
    solver.write_inputs(inputs, tmp_path / "run")
    text = (tmp_path / "run" / "pin.x2m").read_text(encoding="utf-8")
    assert "MIX 1 700.0" in text
    assert "MIX 2 900.0" in text


# ------------------------------------------------------------- garde-fous
def test_scalar_inputs_required(tmp_path):
    solver = DragonSolver(make_config(tmp_path))
    inputs = make_inputs()
    inputs["t_clad_outer_k"] = np.array([[600.0, 700.0]])  # forme 2D refusée
    with pytest.raises(ValueError, match="scalaire"):
        solver.write_inputs(inputs, tmp_path / "run")


def test_axial_fields_averaged(tmp_path):
    # champs axiaux (n_mailles,) des solveurs thermiques : moyenne axiale
    solver = DragonSolver(make_config(tmp_path, n_rings=1))
    inputs = make_inputs(n_rings=1)
    inputs["t_clad_outer_k"] = np.array([600.0, 640.0])  # -> 620 K
    inputs["t_coolant_k"] = np.array([600.0, 620.0])  # -> 610 K
    inputs["rho_coolant_kg_m3"] = np.array([715.0, 705.0])  # -> 710 kg/m3
    solver.write_inputs(inputs, tmp_path / "run")
    text = (tmp_path / "run" / "pin.x2m").read_text(encoding="utf-8")
    # n_rings = 1 : MIX 3 = gaine, MIX 4 = eau
    assert "MIX 3 620.0" in text
    assert "MIX 4 610.0" in text
    water = water_atom_densities(0.710)
    assert f"H1      = H1     {_dragon_real(water['H1'])}" in text


def test_inconsistent_radii_raise(tmp_path):
    cfg = DragonConfig(work_dir=tmp_path, r_fuel_cm=0.5, r_clad_in_cm=0.418)
    solver = DragonSolver(cfg)
    with pytest.raises(ValueError, match="rayons"):
        solver.write_inputs(make_inputs(), tmp_path / "run")


def test_enrichment_out_of_bounds_raises(tmp_path):
    for bad in (0.0, -1.0, 101.0):
        solver = DragonSolver(DragonConfig(work_dir=tmp_path, enrichment_wpercent=bad))
        with pytest.raises(ValueError, match="enrichissement"):
            solver.write_inputs(make_inputs(), tmp_path / "run")


def test_nonpositive_densities_raise(tmp_path):
    solver = DragonSolver(DragonConfig(work_dir=tmp_path, fuel_density_g_cm3=-1.0))
    with pytest.raises(ValueError, match="densités"):
        solver.write_inputs(make_inputs(), tmp_path / "run")


def test_nonpositive_temperature_raises(tmp_path):
    inputs = make_inputs()
    inputs["t_coolant_k"] = np.array([-1.0])
    solver = DragonSolver(make_config(tmp_path))
    with pytest.raises(ValueError, match="t_coolant_k"):
        solver.write_inputs(inputs, tmp_path / "run")


def test_n_rings_below_one_raises(tmp_path):
    solver = DragonSolver(make_config(tmp_path, n_rings=0))
    with pytest.raises(ValueError, match="n_rings"):
        solver.write_inputs(make_inputs(), tmp_path / "run")


def test_ring_shape_mismatch_raises(tmp_path):
    solver = DragonSolver(make_config(tmp_path, n_rings=3))
    inputs = make_inputs(n_rings=3)
    inputs["ring_temperatures"] = np.full((20, 2), 600.0)  # 2 colonnes, pas 3
    with pytest.raises(ValueError, match="ring_temperatures"):
        solver.write_inputs(inputs, tmp_path / "run")


def test_nonpositive_ring_temperature_raises(tmp_path):
    solver = DragonSolver(make_config(tmp_path, n_rings=2))
    inputs = make_inputs(n_rings=2)
    inputs["ring_temperatures"] = np.array([[600.0, -1.0]])
    with pytest.raises(ValueError, match="ring_temperatures"):
        solver.write_inputs(inputs, tmp_path / "run")


# ------------------------------------------------------------- run simulé
class FakeDragon(DragonSolver):
    """Même génération d'entrées, mais sans lancer Dragon : listing factice."""

    def _execute(self, run_dir):
        Path(run_dir, "dragon_listing.txt").write_text(LISTING_FACTICE, encoding="utf-8")


def test_fake_run_returns_keff(tmp_path):
    solver = FakeDragon(make_config(tmp_path))
    out = solver.run(make_inputs())
    assert set(out) == set(DragonSolver.outputs)
    assert float(out["keff"]) == pytest.approx(1.325976)
    assert (tmp_path / "call_00001" / "pin.x2m").is_file()


def test_fake_run_increments_call_dirs(tmp_path):
    solver = FakeDragon(make_config(tmp_path))
    solver.run(make_inputs())
    solver.run(make_inputs())
    assert (tmp_path / "call_00002" / "pin.x2m").is_file()


def test_fake_run_multi_ring(tmp_path):
    solver = FakeDragon(make_config(tmp_path, n_rings=3))
    out = solver.run(make_inputs(n_rings=3))
    assert float(out["keff"]) == pytest.approx(1.325976)
    text = (tmp_path / "call_00001" / "pin.x2m").read_text(encoding="utf-8")
    assert "CARCEL 5" in text and "NMIX 6" in text


def test_coupled_loop_with_dragon_inputs(tmp_path):
    """Compatibilité boucle de Picard : les champs axiaux des solveurs
    thermique/canal (n_mailles,) sont moyennés par DRAGON ; comme il ne
    produit que keff, la puissance prescrite n'est jamais mise à jour et la
    boucle converge dès la première itération (résidu nul)."""
    cp = ChannelParams(n_nodes=N)
    cfg = DragonConfig(work_dir=tmp_path)
    loop = CoupledLoop(
        [ChannelSolver(cp), ThermalRodSolver(RodParams()), FakeDragon(cfg)],
        relaxation=0.7,
    )
    res = loop.run({"linear_power_w_m": np.full(N, 65e3 / cp.height_m)})
    assert res.converged
    assert float(res.state["keff"]) == pytest.approx(1.325976)
    # le script rendu porte la température moyenne axiale de l'eau (> entrée)
    text = (tmp_path / "call_00001" / "pin.x2m").read_text(encoding="utf-8")
    assert "MIX 1 2 3 4" in text
    t_eau = float(re.search(r"MIX 4 ([\d.]+)", text).group(1))
    assert t_eau > cp.t_inlet_k
