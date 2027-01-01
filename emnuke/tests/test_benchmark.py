"""Tests du benchmark M vs C : utilitaires, métriques, évaluateurs, extrapolation.

Le module `benchmark/run_benchmark.py` vit hors du paquet (script à la racine) :
il est chargé via importlib. Un petit jeu couplé (4 cas douxs, solveurs jouets)
est construit dans tmp_path — aucun accès à `runs/` (gitignored).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from emnuke.datasets import CaseStore, Dataset, run_case
from emnuke.operating import THETA_BOUNDS, THETA_NAMES, OperatingPoint

_RACINE = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "run_benchmark", _RACINE / "benchmark" / "run_benchmark.py")
rb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rb)

#: cas volontairement douxs (faible puissance, débit élevé, T modérée) : la
#: marge sous-saturée du canal reste grande même si un modèle mal entraîné
#: surestime la puissance — les chaînes « C » ne déclenchent pas le garde-fou.
_THETA_DOUX = (
    (45e3, 0.42, 558.0, 3.2),
    (50e3, 0.40, 560.0, 3.5),
    (55e3, 0.38, 562.0, 3.8),
    (60e3, 0.36, 564.0, 4.0),
)


@pytest.fixture(scope="module")
def jeu(tmp_path_factory):
    store = CaseStore(theta_names=THETA_NAMES, neutronique="toy")
    for v in _THETA_DOUX:
        store.add(run_case(OperatingPoint.from_vector(np.array(v)), neutronique="toy"))
    path = tmp_path_factory.mktemp("bench") / "jeu.h5"
    store.save(path)
    return Dataset(path)


@pytest.fixture(scope="module")
def contexte(jeu):
    """(matrice converge, layout, index, dz) comme dans `main`."""
    M_all, _ = jeu.converged_matrix()
    layout = rb.field_layout(jeu)
    index = {name: (c0, w) for name, c0, w in layout}
    dz = OperatingPoint().height_m / OperatingPoint().n_nodes
    return M_all, layout, index, dz


# ------------------------------------------------------- utilitaires jeu/layout
def test_field_layout(jeu, contexte):
    M_all, layout, _, _ = contexte
    assert sum(w for _, _, w in layout) == M_all.shape[1] == 142
    assert [name for name, _, _ in layout] == jeu.converged_names
    largeurs = {name: w for name, _, w in layout}
    assert largeurs["keff"] == 1 and largeurs["enthalpy_outlet_kj_kg"] == 1
    assert largeurs["t_fuel_center_k"] == 20  # 7 champs × 20 nœuds + 2 scalaires
    assert largeurs["ring_temperatures"] == 20  # n_rings = 1 → aplatit en 20


def test_split_cases(jeu):
    tr1, te1 = rb.split_cases(jeu, 3, seed=0)
    tr2, te2 = rb.split_cases(jeu, 3, seed=0)
    assert np.array_equal(tr1, tr2) and np.array_equal(te1, te2)  # reproductible
    assert len(tr1) == 3 and len(te1) == 1
    assert set(tr1) & set(te1) == set()  # disjoints
    assert set(tr1) | set(te1) == set(range(jeu.n_cases))  # exhaustif


def test_physics_kwargs_depuis_extra_attrs():
    """`_physics_kwargs` déduit CalibratedPhysics du HDF5 (défauts si absent)."""
    import types

    # jeu historique : pas d'attribut thermal/n_rings → comportement inchangé
    assert rb._physics_kwargs(types.SimpleNamespace(extra_attrs={})) == {
        "n_rings": 1, "fuel_k_model": "const"}
    attrs = {"thermal": "fv", "n_rings": 4}
    assert rb._physics_kwargs(types.SimpleNamespace(extra_attrs=attrs)) == {
        "n_rings": 4, "fuel_k_model": "fink"}
    # attributs partiels : chaque défaut indépendant
    assert rb._physics_kwargs(
        types.SimpleNamespace(extra_attrs={"n_rings": 2})) == {
        "n_rings": 2, "fuel_k_model": "const"}





def test_pairs_subset(jeu):
    Xf, Yf, _, _ = jeu.training_pairs("toy_neutronics")
    case_idx = jeu.trajectory_case_index("toy_neutronics")
    X, Y = rb.pairs_subset(jeu, "toy_neutronics", np.array([1]))
    assert X.shape[0] == Y.shape[0] == int((case_idx == 1).sum())
    attendu = np.isin(case_idx, [1])
    np.testing.assert_array_equal(X, Xf[attendu])
    np.testing.assert_array_equal(Y, Yf[attendu])


# -------------------------------------------------------------------- métriques
def test_field_metrics_parfait(contexte):
    M_all, layout, _, _ = contexte
    m = rb.field_metrics(M_all, M_all, layout)
    assert m["rel_l2_global"] == 0.0
    assert m["max_abs_error"] == 0.0
    assert all(v == 0.0 for v in m["rel_l2_per_field"].values())


def test_field_metrics_degrade(contexte):
    M_all, layout, _, _ = contexte
    m = rb.field_metrics(M_all, M_all + 1.0, layout)
    assert m["rel_l2_global"] > 0.0
    assert m["rel_l2_median"] > 0.0
    assert m["max_abs_error"] == pytest.approx(1.0)


def test_bilans_analytiques():
    """Σq·dz = P et ṁ·(h_out − h_in) = P exactement sur des données synthétiques."""
    dz = 3.66 / 20
    layout = [("linear_power_w_m", 0, 20), ("enthalpy_outlet_kj_kg", 20, 1)]
    index = {name: (c0, w) for name, c0, w in layout}
    theta = np.array([[50e3, 0.40, 560.0, 3.5], [60e3, 0.35, 565.0, 4.0]])
    Y = np.zeros((2, 21))
    Y[:, :20] = theta[:, 0:1] / (20 * dz)  # puissance linéaire uniforme : P = q·20·dz
    from iapws import IAPWS97

    h_in = np.array([float(IAPWS97(P=15.5, T=float(t)).h) for t in theta[:, 2]])
    Y[:, 20] = h_in + theta[:, 0] / (theta[:, 1] * 1e3)  # élévation exacte
    assert np.all(rb.power_conservation(theta, Y, index, dz) < 1e-12)
    assert np.all(rb.enthalpy_balance(theta, Y, index) < 1e-12)


class _FauxResultat:
    """CoupledResult bidon pour `picard_metrics` (attributs only)."""

    def __init__(self, converged, iterations):
        self.converged = converged
        self.iterations = iterations


def test_picard_metrics():
    m = rb.picard_metrics([_FauxResultat(True, 5), _FauxResultat(False, 100),
                           _FauxResultat(True, 7)])
    assert m["picard_converged_fraction"] == pytest.approx(2 / 3)
    assert m["picard_iterations_mean"] == pytest.approx(112 / 3)
    assert m["picard_iterations_max"] == 100


def test_state_row(jeu, contexte):
    M_all, layout, _, _ = contexte
    case = run_case(OperatingPoint.from_vector(np.array(_THETA_DOUX[1])),
                    neutronique="toy")
    ligne = rb.state_row(case["converged"], layout)
    assert ligne.shape == (M_all.shape[1],)
    np.testing.assert_allclose(ligne, M_all[1], rtol=1e-12, atol=0.0)


# ------------------------------------------------------------------ évaluateurs
def test_evaluate_reference(jeu, contexte):
    M_all, layout, index, dz = contexte
    met = rb.evaluate("reference", jeu, M_all, np.array([0, 1, 2]),
                      np.array([3]), index, dz, layout)
    assert met["rel_l2_global"] == 0.0  # la référence EST l'état stocké
    assert met["power_conservation_max_rel"] < 1e-9
    assert met["enthalpy_balance_max_rel"] < 1e-9
    assert "picard_converged_fraction" not in met  # pas de boucle de Picard
    assert met["kind"].startswith("reference")


def test_evaluate_ridge(jeu, contexte):
    M_all, layout, index, dz = contexte
    met = rb.evaluate("M:ridge", jeu, M_all, np.array([0, 1, 2]),
                      np.array([3]), index, dz, layout)
    assert met["kind"] == "multiphysique"
    assert np.isfinite(met["rel_l2_global"]) and met["rel_l2_global"] >= 0.0
    assert np.isfinite(met["keff_rel_error"])
    assert met["train_seconds"] >= 0.0 and met["infer_seconds_per_case"] >= 0.0


def test_evaluate_physique(jeu, contexte):
    M_all, layout, index, dz = contexte
    met = rb.evaluate("M:physique", jeu, M_all, np.array([0, 1, 2]),
                      np.array([3]), index, dz, layout)
    assert met["kind"] == "physique calibré (sans entraînement)"
    assert met["train_seconds"] == 0.0
    # CalibratedPhysics est validé sur le jeu complet (rel-L2 ~2.5e-4) :
    # marge large ici car un seul cas doux.
    assert met["rel_l2_global"] < 0.05


def test_evaluate_chain_ridge(jeu, contexte):
    """Chaîne C bout-en-bout : ridge par solveur + boucle de Picard."""
    M_all, layout, index, dz = contexte
    met = rb.evaluate("C:ridge", jeu, M_all, np.array([0, 1, 2]),
                      np.array([3]), index, dz, layout)
    assert met["kind"] == "chaîne mono-physiques"
    assert met["picard_converged_fraction"] in (0.0, 1.0)
    assert met["picard_iterations_max"] >= 1
    assert np.isfinite(met["rel_l2_global"])


# ---------------------------------------------------------------- extrapolation
def test_extrapolation_points():
    pts = rb.extrapolation_points(16, seed=0)
    assert pts.shape == (16, 4)
    bounds = np.array(THETA_BOUNDS, dtype=float)  # (4, 2)
    span = bounds[:, 1] - bounds[:, 0]
    lo, hi = bounds[:, 0] - 0.5 * span, bounds[:, 1] + 0.5 * span
    assert np.all(pts >= lo) and np.all(pts <= hi)
    assert np.array_equal(pts, rb.extrapolation_points(16, seed=0))  # graine fixe


def test_analytical_reference(jeu, contexte):
    """La chaîne analytique recalculée reproduit l'état stocké (déterminisme)."""
    M_all, layout, _, _ = contexte
    theta_ref, Y_ref, excl, nonconv = rb.analytical_reference(
        np.array(_THETA_DOUX[:2]), layout)
    assert excl == 0  # points doux : jamais diphasiques
    assert nonconv == 0  # jouet déterministe : toujours convergé
    assert theta_ref.shape == (2, 4) and Y_ref.shape == (2, M_all.shape[1])
    np.testing.assert_allclose(Y_ref[0], M_all[0], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(Y_ref[1], M_all[1], rtol=1e-12, atol=0.0)


# ------------------------------------------------------------- sérialisation
def test_to_py_et_json():
    obj = {"a": np.float64(1.5), "b": np.int32(2), "c": np.array([1.0, 2.0]),
           "d": {"e": np.bool_(True)}, "f": (np.float32(0.5),)}
    charge = json.loads(json.dumps(rb._to_py(obj)))
    assert charge == {"a": 1.5, "b": 2, "c": [1.0, 2.0], "d": {"e": True},
                      "f": [0.5]}


def test_parse_labels():
    assert rb._parse_labels(None, False) == list(rb.DEFAULT_CANDIDATES)
    assert rb._parse_labels("M:gp, C:ridge", False) == ["M:gp", "C:ridge"]
    labels = rb._parse_labels(None, True)
    assert "C:pinn" in labels and labels[-1] == "C:pinn"
    assert rb._parse_labels("C:pinn", True) == ["C:pinn"]


def test_drop_toy_only():
    # jouet : M:physique conservé, ordre inchangé
    kept, dropped = rb._drop_toy_only(["M:physique", "M:gp"], "toy")
    assert kept == ["M:physique", "M:gp"] and dropped == []
    # OpenMC : M:physique exclu (CalibratedPhysics reproduit le jouet)
    kept, dropped = rb._drop_toy_only(["M:physique", "M:gp"], "openmc")
    assert kept == ["M:gp"] and dropped == ["M:physique"]
    # DRAGON : idem (keff ≈ 1,3 hors de la loi du jouet, pas de statistiques MC)
    kept, dropped = rb._drop_toy_only(["M:physique", "M:gp"], "dragon")
    assert kept == ["M:gp"] and dropped == ["M:physique"]
    # "reference" jamais filtré
    kept, dropped = rb._drop_toy_only(["reference"], "openmc")
    assert kept == ["reference"] and dropped == []
