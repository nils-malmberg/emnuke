"""Tests du solveur OpenMC qui ne nécessitent PAS les sections efficaces.

On vérifie la génération des entrées (templates Jinja), leur lecture par l'API
OpenMC quand elle est installée, la normalisation de la puissance, et le
fonctionnement de la boucle couplée avec une exécution OpenMC simulée.
"""
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from emnuke.coupling import CoupledLoop
from emnuke.solvers import (
    ChannelParams,
    ChannelSolver,
    OpenMCConfig,
    OpenMCSolver,
    RodParams,
    ThermalRodSolver,
)
from emnuke.solvers.openmc_solver import normalize_power, uo2_nuclides

N = 20


def make_inputs(n=N):
    return {
        "t_fuel_avg_k": np.linspace(850.0, 1100.0, n),
        "t_clad_outer_k": np.linspace(570.0, 610.0, n),
        "t_coolant_k": np.linspace(565.0, 600.0, n),
        "rho_coolant_kg_m3": np.linspace(740.0, 680.0, n),
    }


def make_config(tmp_path, **kw):
    return OpenMCConfig(n_nodes=N, work_dir=tmp_path, **kw)


def test_inputs_are_well_formed_xml(tmp_path):
    solver = OpenMCSolver(make_config(tmp_path))
    files = solver.write_inputs(make_inputs(), tmp_path / "run")
    assert {f.name for f in files} == {
        "geometry.xml", "materials.xml", "settings.xml", "tallies.xml"
    }
    for f in files:
        ET.parse(f)  # lève une exception si le XML est invalide


def test_geometry_structure(tmp_path):
    solver = OpenMCSolver(make_config(tmp_path))
    inputs = make_inputs()
    solver.write_inputs(inputs, tmp_path / "run")
    geo = ET.parse(tmp_path / "run" / "geometry.xml").getroot()

    cells = geo.findall("cell")
    surfaces = geo.findall("surface")
    assert len(cells) == 4 * N
    assert len(surfaces) == 3 + 4 + (N + 1)

    z = [s for s in surfaces if s.get("type") == "z-plane"]
    bounds = [s.get("boundary") for s in z]
    assert bounds[0] == "vacuum" and bounds[-1] == "vacuum"
    assert all(b == "transmission" for b in bounds[1:-1])
    lateral = [s for s in surfaces if s.get("type") in ("x-plane", "y-plane")]
    assert all(s.get("boundary") == "reflective" for s in lateral)

    fuel = [c for c in cells if c.get("name", "").startswith("fuel_")]
    temps = [float(c.get("temperature")) for c in fuel]
    assert np.allclose(temps, inputs["t_fuel_avg_k"], rtol=1e-5)


def test_materials_water_density_per_node(tmp_path):
    solver = OpenMCSolver(make_config(tmp_path))
    inputs = make_inputs()
    solver.write_inputs(inputs, tmp_path / "run")
    mats = ET.parse(tmp_path / "run" / "materials.xml").getroot().findall("material")
    assert len(mats) == 2 + N
    water = [m for m in mats if m.get("name", "").startswith("water_")]
    dens = [float(m.find("density").get("value")) for m in water]
    assert np.allclose(dens, inputs["rho_coolant_kg_m3"] / 1000.0, rtol=1e-6)
    assert all(m.find("sab").get("name") == "c_H_in_H2O" for m in water)


def test_enrichment_conversion():
    nuc = uo2_nuclides(3.0)
    # 3 % massique en U235 ~ 3,03 % atomique
    assert 0.0295 < nuc["U235"] < 0.0310
    assert np.isclose(nuc["U235"] + nuc["U238"], 1.0)
    assert nuc["O16"] == 2.0


def test_inputs_are_read_by_openmc_api(tmp_path):
    openmc = pytest.importorskip("openmc")
    solver = OpenMCSolver(make_config(tmp_path))
    solver.write_inputs(make_inputs(), tmp_path / "run")
    d = tmp_path / "run"
    materials = openmc.Materials.from_xml(d / "materials.xml")
    geometry = openmc.Geometry.from_xml(d / "geometry.xml", materials)
    settings = openmc.Settings.from_xml(d / "settings.xml")
    tallies = openmc.Tallies.from_xml(d / "tallies.xml")
    assert len(materials) == 2 + N
    assert len(geometry.get_all_cells()) == 4 * N
    cfg = make_config(tmp_path)
    assert settings.batches == cfg.batches and settings.inactive == cfg.inactive
    assert settings.temperature["method"] == "interpolation"
    assert len(tallies) == 1
    assert tallies[0].scores == ["kappa-fission"]
    # chaque maille de combustible porte bien sa propre température
    fuel_cells = [c for c in geometry.get_all_cells().values() if c.name.startswith("fuel_")]
    assert len(fuel_cells) == N
    assert all(c.temperature is not None for c in fuel_cells)


def test_geometry_has_no_overlap_or_gap(tmp_path):
    openmc = pytest.importorskip("openmc")
    cfg = make_config(tmp_path)
    solver = OpenMCSolver(cfg)
    solver.write_inputs(make_inputs(), tmp_path / "run")
    d = tmp_path / "run"
    materials = openmc.Materials.from_xml(d / "materials.xml")
    geometry = openmc.Geometry.from_xml(d / "geometry.xml", materials)
    cells = list(geometry.get_all_cells().values())

    rng = np.random.default_rng(0)
    h = cfg.pitch_cm / 2.0
    for _ in range(400):
        pt = (
            rng.uniform(-h * 0.999, h * 0.999),
            rng.uniform(-h * 0.999, h * 0.999),
            rng.uniform(0.001, cfg.height_cm * 0.999),
        )
        inside = [c for c in cells if pt in c.region]
        assert len(inside) == 1, f"{len(inside)} mailles contiennent le point {pt}"


def test_normalize_power():
    kappa = np.array([1.0, 3.0, 4.0, 2.0])
    q = normalize_power(kappa, power_per_rod_w=65e3, dz_m=0.9)
    assert np.isclose(q.sum() * 0.9, 65e3)
    assert np.allclose(q / q.sum(), kappa / kappa.sum())


def test_missing_cross_sections_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENMC_CROSS_SECTIONS", raising=False)
    solver = OpenMCSolver(make_config(tmp_path))
    with pytest.raises(RuntimeError, match="Sections efficaces"):
        solver.run(make_inputs())


class FakeOpenMC(OpenMCSolver):
    """Même génération d'entrées, mais sans lancer OpenMC : renvoie un tally factice."""

    def _execute(self, run_dir):
        pass

    def _read_statepoint(self, run_dir):
        z = (np.arange(self.config.n_nodes) + 0.5) / self.config.n_nodes
        kappa = np.cos(np.pi * (z - 0.5)) * 1e6
        return kappa, 0.01 * kappa, 1.2, 0.001


def test_fake_run_returns_expected_fields(tmp_path):
    solver = FakeOpenMC(make_config(tmp_path))
    out = solver.run(make_inputs())
    assert set(out) == set(OpenMCSolver.outputs)
    dz = solver.config.height_cm / 100 / N
    assert np.isclose(out["linear_power_w_m"].sum() * dz, solver.config.power_per_rod_w)
    assert (tmp_path / "call_00001" / "geometry.xml").is_file()


def test_coupled_loop_with_openmc_input_path(tmp_path):
    cp = ChannelParams(n_nodes=N)
    cfg = OpenMCConfig(
        n_nodes=N,
        height_cm=cp.height_m * 100,
        pitch_cm=cp.pitch_m * 100,
        work_dir=tmp_path,
    )
    loop = CoupledLoop(
        [ChannelSolver(cp), ThermalRodSolver(RodParams()), FakeOpenMC(cfg)],
        relaxation=0.7,
    )
    res = loop.run({"linear_power_w_m": np.full(N, 65e3 / cp.height_m)})
    assert res.converged
    assert np.isclose(float(res.state["keff"]), 1.2)


# ---------------------------------------------------------------- source / entropie
def inputs_with_power(n=N):
    d = make_inputs(n)
    z = (np.arange(n) + 0.5) / n
    d["linear_power_w_m"] = 25e3 * np.cos(np.pi * (z - 0.5))
    return d


def test_source_follows_current_power(tmp_path):
    openmc = pytest.importorskip("openmc")
    cfg = make_config(tmp_path)
    solver = OpenMCSolver(cfg)
    inputs = inputs_with_power()
    solver.write_inputs(inputs, tmp_path / "run")
    settings = openmc.Settings.from_xml(tmp_path / "run" / "settings.xml")

    space = settings.source[0].space
    assert isinstance(space, openmc.stats.CartesianIndependent)
    samples, _weights = space.z.sample(200_000, seed=1)  # (valeurs, poids)
    samples = np.asarray(samples)
    assert samples.min() >= 0.0 and samples.max() <= cfg.height_cm

    # la distribution des points suit la puissance : plus de points au centre
    hist, _ = np.histogram(samples, bins=N, range=(0.0, cfg.height_cm))
    expected = np.clip(inputs["linear_power_w_m"], 0.01 * inputs["linear_power_w_m"].max(), None)
    assert np.allclose(hist / hist.sum(), expected / expected.sum(), atol=0.005)


def test_uniform_source_fallback_without_power(tmp_path):
    openmc = pytest.importorskip("openmc")
    solver = OpenMCSolver(make_config(tmp_path))
    solver.write_inputs(make_inputs(), tmp_path / "run")  # pas de linear_power_w_m
    settings = openmc.Settings.from_xml(tmp_path / "run" / "settings.xml")
    assert isinstance(settings.source[0].space, openmc.stats.Box)


def test_entropy_mesh_is_declared(tmp_path):
    openmc = pytest.importorskip("openmc")
    solver = OpenMCSolver(make_config(tmp_path))
    solver.write_inputs(inputs_with_power(), tmp_path / "run")
    settings = openmc.Settings.from_xml(tmp_path / "run" / "settings.xml")
    mesh = settings.entropy_mesh
    assert mesh is not None
    assert tuple(mesh.dimension) == (1, 1, N)


def test_entropy_can_be_disabled(tmp_path):
    openmc = pytest.importorskip("openmc")
    solver = OpenMCSolver(make_config(tmp_path, entropy=False))
    solver.write_inputs(inputs_with_power(), tmp_path / "run")
    settings = openmc.Settings.from_xml(tmp_path / "run" / "settings.xml")
    assert settings.entropy_mesh is None
