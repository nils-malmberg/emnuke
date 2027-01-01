"""Tests du pipeline de données : θ, DOE, enregistrement, stockage HDF5."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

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


# ------------------------------------------------- indice DOE + reprise --resume
def test_store_case_index_roundtrip(tmp_path):
    """L'indice DOE survit au HDF5, indépendamment de l'ordre de stockage."""
    thetas = sample_theta(3, method="latin", seed=7)
    store = CaseStore(theta_names=THETA_NAMES, neutronique="toy")
    # ordre de complétion désynchronisé de l'ordre du plan (run parallèle)
    for idx in (2, 0, 1):
        case = run_case(OperatingPoint.from_vector(thetas[idx]), neutronique="toy")
        case["index"] = idx
        store.add(case)
    path = tmp_path / "indexe.h5"
    store.save(path)
    ds = Dataset(path)
    assert ds.case_index is not None
    assert list(ds.case_index) == [2, 0, 1]  # ordre de stockage
    # le θ stocké en position p est bien celui d'indice case_index[p]
    for p in range(3):
        assert np.array_equal(ds.theta[p], thetas[int(ds.case_index[p])])


def test_store_sans_index_retrocompat(tmp_path):
    """Un jeu sans clé `index` : pas de `meta/case_index` (rétrocompatibilité)."""
    store = CaseStore(theta_names=THETA_NAMES, neutronique="toy")
    store.add(run_case(OperatingPoint(), neutronique="toy"))
    path = tmp_path / "sans_index.h5"
    store.save(path)
    assert Dataset(path).case_index is None


def test_store_index_partiel_non_ecrit(tmp_path):
    """Règle tout-ou-rien : un cas sans `index` supprime l'indice du fichier."""
    store = CaseStore(theta_names=THETA_NAMES, neutronique="toy")
    for idx in (0, 1):
        case = run_case(OperatingPoint(), neutronique="toy")
        case["index"] = idx
        store.add(case)
    store.add(run_case(OperatingPoint(), neutronique="toy"))  # sans index
    path = tmp_path / "partiel.h5"
    store.save(path)
    assert Dataset(path).case_index is None


@pytest.fixture(scope="module")
def module_generate_data():
    """Charge `benchmark/generate_data.py` (script hors paquet, via importlib)."""
    racine = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "generate_data", racine / "benchmark" / "generate_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resume_ne_recalcule_que_les_indices_manquants(
        tmp_path, monkeypatch, module_generate_data):
    """Régression : dans un run parallèle les cas se terminent dans le
    désordre ; `--resume` doit reprendre les indices manquants (et non une
    tranche finale du plan, qui recalculerait des cas déjà faits)."""
    gd = module_generate_data
    out = tmp_path / "doe.h5"
    real = gd._run_one
    executes: list[int] = []
    panne = {"idx": None}  # indice à faire échouer (None : aucune panne)

    def flaky(job):
        idx = job[0]
        executes.append(idx)
        if idx == panne["idx"]:
            raise RuntimeError("panne simulée")
        return real(job)

    monkeypatch.setattr(gd, "_run_one", flaky)
    argv = ["generate_data.py", "--n-cases", "6", "--neutronique", "toy",
            "--out", str(out), "--workers", "1"]

    # run 1 : le cas 3 échoue → 5 cas stockés, sortie en code 1
    panne["idx"] = 3
    executes.clear()
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        gd.main()
    assert exc.value.code == 1
    ds = Dataset(out)
    assert sorted(int(i) for i in ds.case_index) == [0, 1, 2, 4, 5]

    # run 2 : reprise — seul l'indice manquant (3) doit être recalculé
    panne["idx"] = None
    executes.clear()
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    gd.main()
    assert executes == [3]
    ds = Dataset(out)
    assert sorted(int(i) for i in ds.case_index) == list(range(6))
    thetas = sample_theta(6, method="latin", seed=0)
    for p in range(ds.n_cases):
        assert np.array_equal(ds.theta[p], thetas[int(ds.case_index[p])])