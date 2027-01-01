"""Tests du pipeline de données : θ, DOE, enregistrement, stockage HDF5."""
from __future__ import annotations

import numpy as np
import pytest

from emnuke.datasets import CaseStore, Dataset, run_case, sample_theta
from emnuke.operating import (
    THETA_BOUNDS,
    THETA_NAMES,
    OperatingPoint,
    build_solvers,
    initial_state,
)
from emnuke.solvers import ChannelParams, ChannelSolver


# --------------------------------------------------------------------- θ
def test_theta_roundtrip():
    op = OperatingPoint()
    v = op.to_vector()
    assert v.shape == (len(THETA_NAMES),)
    op2 = OperatingPoint.from_vector(v)
    assert op2 == op


def test_theta_from_vector_bad_shape():
    with pytest.raises(ValueError):
        OperatingPoint.from_vector([1.0, 2.0])


def test_build_solvers_toy():
    solvers = build_solvers(OperatingPoint(), neutronique="toy")
    assert [s.name for s in solvers] == ["channel_1d", "thermal_rod_1d", "toy_neutronics"]


def test_build_solvers_dragon(tmp_path):
    op = OperatingPoint()
    solvers = build_solvers(
        op, neutronique="dragon", work_dir=tmp_path, dragon_kwargs={"threads": 4}
    )
    assert [s.name for s in solvers] == [
        "channel_1d",
        "thermal_rod_1d",
        "dragon_pin_2d",
    ]
    cfg = solvers[2].config
    assert cfg.n_rings == 1
    assert cfg.enrichment_wpercent == op.enrichment_pct
    assert cfg.pitch_cm == pytest.approx(op.pitch_m * 100)
    assert cfg.r_fuel_cm == pytest.approx(0.41)
    assert cfg.threads == 4  # pass-through dragon_kwargs
    with pytest.raises(ValueError, match="work_dir"):
        build_solvers(op, neutronique="dragon")


def test_build_solvers_dragon_multi_ring(tmp_path):
    solvers = build_solvers(
        OperatingPoint(),
        neutronique="dragon",
        work_dir=tmp_path,
        thermal="fv",
        n_rings=2,
    )
    assert solvers[1].name == "thermal_rod_fv"
    assert solvers[2].config.n_rings == 2


def test_initial_state_uniform_power():
    op = OperatingPoint(power_w=50e3, height_m=2.0, n_nodes=5)
    q = initial_state(op)["linear_power_w_m"]
    assert np.allclose(q, 25e3)  # 50 kW / 2 m


# --------------------------------------------------------------------- DOE
def test_sample_theta_in_bounds_and_reproducible():
    a = sample_theta(64, method="latin", seed=1)
    b = sample_theta(64, method="latin", seed=1)
    c = sample_theta(64, method="latin", seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    lo = np.array([b[0] for b in THETA_BOUNDS])
    hi = np.array([b[1] for b in THETA_BOUNDS])
    assert (a >= lo).all() and (a <= hi).all()


def test_sample_theta_sobol():
    u = sample_theta(32, method="sobol", seed=0)
    assert u.shape == (32, len(THETA_BOUNDS))


def test_sample_theta_bad_method():
    with pytest.raises(ValueError):
        sample_theta(4, method="aucune")


# ------------------------------------------------------- domaine monophasique
def test_channel_guard_two_phase():
    """Puissance/débit hors domaine : le solveur doit refuser l'état diphasique."""
    cp = ChannelParams(pressure_mpa=15.5, t_inlet_k=570.0, mdot_kg_s=0.05, n_nodes=4)
    solver = ChannelSolver(cp)
    q = np.full(4, 200e3 / 3.66)  # ~200 kW sur 3.66 m avec 0.05 kg/s : ébullition
    with pytest.raises(ValueError, match="diphasique"):
        solver.run({"linear_power_w_m": q})


# ------------------------------------------------- run_case + stockage HDF5
@pytest.fixture(scope="module")
def petit_jeu(tmp_path_factory):
    thetas = sample_theta(3, method="latin", seed=7)
    store = CaseStore(theta_names=THETA_NAMES, neutronique="toy")
    for v in thetas:
        store.add(run_case(OperatingPoint.from_vector(v), neutronique="toy"))
    path = tmp_path_factory.mktemp("data") / "petit.h5"
    store.save(path)
    return path


def test_run_case_structure():
    case = run_case(OperatingPoint(), neutronique="toy")
    assert case["converged_flag"]
    assert case["iterations"] > 0
    assert set(case["trajectories"]) == {"channel_1d", "thermal_rod_1d", "toy_neutronics"}
    for calls in case["trajectories"].values():
        assert len(calls) == case["iterations"]
        assert {"inputs", "outputs"} <= set(calls[0])


def test_run_case_thermal_fv_multi_ring():
    """`run_case` transmet thermal/n_rings : solveur fv + ring_temperatures (n, n_rings)."""
    case = run_case(OperatingPoint(), neutronique="toy",
                    thermal="fv", n_rings=2)
    assert case["converged_flag"]
    assert "thermal_rod_fv" in case["trajectories"]
    rings = case["converged"]["ring_temperatures"]
    assert rings.shape == (20, 2)
    assert np.isfinite(rings).all() and (rings > 0).all()


def test_store_extra_attrs_roundtrip(tmp_path):
    """La traçabilité (thermal, n_rings, kwargs) survit au HDF5."""
    attrs = {"thermal": "fv", "n_rings": 4, "dragon_kwargs": {"threads": 2}}
    store = CaseStore(theta_names=THETA_NAMES, neutronique="dragon",
                      extra_attrs=attrs)
    store.add(run_case(OperatingPoint(), neutronique="toy"))
    path = tmp_path / "attrs.h5"
    store.save(path)
    ds = Dataset(path)
    assert ds.extra_attrs == attrs
    # jeu sans attribut : défauts vides (rétrocompatibilité)
    store2 = CaseStore(theta_names=THETA_NAMES)
    store2.add(run_case(OperatingPoint(), neutronique="toy"))
    path2 = tmp_path / "sans.h5"
    store2.save(path2)
    assert Dataset(path2).extra_attrs == {}


def test_dataset_roundtrip(petit_jeu):
    ds = Dataset(petit_jeu)
    assert ds.n_cases == 3
    assert ds.neutronique == "toy"
    assert ds.theta.shape == (3, len(THETA_NAMES))
    assert ds.converged_flag.all()

    # matrice convergée : 9 champs (2 scalaires + 7 champs × 20 mailles,
    # dont ring_temperatures à n_rings = 1)
    M, names = ds.converged_matrix()
    assert M.shape == (3, 2 + 7 * 20)
    assert len(names) == M.shape[1]

    # trajectoires : même nombre d'appels que d'itérations par cas
    for s in ds.solver_names:
        assert ds.trajectory_case_index(s).sum() == ds._traj[s]["offsets"][-1]

    # paires d'entraînement du jouet : (t_fuel_avg, rho) -> (keff, linear_power)
    X, Y, inf, outf = ds.training_pairs("toy_neutronics")
    assert X.shape[1] == 40 and Y.shape[1] == 21
    assert inf == ["rho_coolant_kg_m3", "t_fuel_avg_k"]
    assert outf == ["keff", "linear_power_w_m"]


def test_dataset_converged_matches_last_call(petit_jeu):
    ds = Dataset(petit_jeu)
    off = ds._traj["toy_neutronics"]["offsets"]
    for i in range(ds.n_cases):
        last = ds.trajectory("toy_neutronics", "out", "keff")[off[i + 1] - 1]
        assert np.isclose(last, ds.converged("keff")[i])


def test_store_rejects_bad_theta():
    store = CaseStore(theta_names=THETA_NAMES)
    case = run_case(OperatingPoint(), neutronique="toy")
    case["theta"] = [1.0, 2.0]  # incomplet
    with pytest.raises(ValueError):
        store.add(case)