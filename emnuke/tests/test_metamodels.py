"""Tests des métamodèles : contrat, familles, multiphysique, pipeline, physique, PINN.

Rapides et autonomes : un petit jeu couplé (3 cas, solveurs jouets) est
construit dans tmp_path, aucune dépendance à `runs/` (gitignored).
"""
from __future__ import annotations

import numpy as np
import pytest

from emnuke.datasets import CaseStore, Dataset, run_case, sample_theta
from emnuke.metamodels import (
    GaussianProcess,
    MLP,
    MultiphysicsMetamodel,
    PolynomialChaos,
    Ridge,
    build_chain,
    configure,
    run_chain,
    train_monophysics,
    train_multiphysics,
)
from emnuke.metamodels.base import Metamodel, Standardizer
from emnuke.metamodels.baselines import ExtraTrees, LinearRegression, RandomForest
from emnuke.metamodels.pipeline import _factory, train_chain
from emnuke.operating import THETA_NAMES, OperatingPoint, initial_state


# --------------------------------------------------------------------- contrat
class _Double(Metamodel):
    """Métamodèle bidon : s = 2(a+b), v = [a, b, 2a] (contrat de base)."""

    input_fields = ("a", "b")
    output_fields = ("s", "v")
    output_shapes = ((), (3,))

    def fit(self, X, Y):
        return self

    def predict(self, X):
        a, b = np.asarray(X)[:, 0], np.asarray(X)[:, 1]
        return np.column_stack([2 * (a + b), a, b, 2 * a])


def test_standardizer_roundtrip():
    X = np.arange(10, dtype=float).reshape(5, 2) * 3.0 + 7.0
    s = Standardizer().fit(X)
    assert np.allclose(s.inverse_transform(s.transform(X)), X)
    # écart-type nul → remplacé par 1 (pas de division par zéro)
    const = np.full((4, 1), 2.0)
    s2 = Standardizer().fit(const)
    assert np.allclose(s2.transform(const), 0.0)


def test_metamodel_run_contract():
    mm = _Double()
    out = mm.run({"a": np.array([1.0]), "b": np.array([2.0])})
    assert out["s"] == pytest.approx(6.0)
    assert out["s"].shape == ()
    assert np.allclose(out["v"], [1.0, 2.0, 2.0])
    assert out["v"].shape == (3,)


def test_metamodel_run_missing_input():
    with pytest.raises(KeyError):
        _Double().run({"a": np.array([1.0])})


def test_metamodel_run_bad_output_width():
    class _Narrow(_Double):
        def predict(self, X):
            return np.zeros((1, 2))  # 2 colonnes au lieu de 1 + 3

    with pytest.raises(ValueError):
        _Narrow().run({"a": np.array([1.0]), "b": np.array([2.0])})


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(30, 2))
    Y = X @ np.array([[2.0, -1.0], [0.5, 3.0]])
    mm = Ridge(alpha=1e-6).fit(X, Y)
    path = mm.save(tmp_path / "ridge")
    assert path.with_suffix(".json").exists()
    mm2 = Metamodel.load(tmp_path / "ridge")
    assert np.allclose(mm2.predict(X), mm.predict(X))


# -------------------------------------------------------------------------- GP
def test_gp_interpolates_smooth_function():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 2 * np.pi, (25, 1))
    Y = np.sin(X)
    gp = GaussianProcess(length_scale=0.5).fit(X, Y)
    pred = gp.predict(X)
    assert np.max(np.abs(pred - Y)) < 0.1
    mu, sd = gp.predict_with_uncertainty(X)
    assert (sd >= 0).all()
    assert np.max(sd) < 0.5  # incertitude faible aux points d'entraînement


# ------------------------------------------------------------------------- PCE
def test_pce_exact_on_quadratic():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1.0, 1.0, (40, 2))
    Y = 1.0 + 2.0 * X[:, 0] - 3.0 * X[:, 1] + 0.5 * X[:, 0] * X[:, 1] + X[:, 0] ** 2
    pce = PolynomialChaos(degree=2).fit(X, Y[:, None])
    assert np.max(np.abs(pce.predict(X).ravel() - Y)) < 1e-8


# ------------------------------------------------------------------------- MLP
def test_mlp_learns_smooth_function():
    rng = np.random.default_rng(2)
    X = rng.uniform(0.0, 1.0, (150, 2))
    Y = (X[:, 0] ** 2 + np.sin(3.0 * X[:, 1]))[:, None]
    mlp = MLP(hidden_layers=(32, 32), max_iter=600, random_state=0).fit(X, Y)
    rel = np.linalg.norm(mlp.predict(X) - Y, axis=1) / np.linalg.norm(Y, axis=1)
    assert np.median(rel) < 0.05


# ------------------------------------------------------------------- baselines
def test_linear_regression_exact_on_linear():
    rng = np.random.default_rng(3)
    X = rng.uniform(size=(40, 2))
    Y = (3.0 * X[:, 0] - 2.0 * X[:, 1] + 5.0)[:, None]
    lr = LinearRegression().fit(X, Y)
    assert np.max(np.abs(lr.predict(X).ravel() - Y.ravel())) < 1e-8


def test_forests_run_and_are_finite():
    rng = np.random.default_rng(4)
    X = rng.uniform(size=(50, 2))
    Y = (X[:, 0] ** 2 - X[:, 1])[:, None]
    for cls in (RandomForest, ExtraTrees):
        mm = cls(n_estimators=10).fit(X, Y)
        pred = mm.predict(X)
        assert pred.shape == Y.shape and np.isfinite(pred).all()


# ---------------------------------------------------------------- multiphysique
def test_multiphysics_pca_low_rank():
    rng = np.random.default_rng(5)
    X = rng.uniform(size=(80, 3))
    # sorties de rang 2 : combinaisons linéaires de x0 et x1 (+ petit bruit).
    # Cible linéaire car le modèle de base (ridge) est linéaire en X : on teste
    # le mécanisme ACP, pas la capacité d'approximation du régresseur.
    B = rng.normal(size=(2, 12))
    C = rng.normal(size=(2, 12))
    Y = X[:, 0:1] * B[0] + X[:, 1:2] * C[1] + rng.normal(size=(80, 12)) * 0.01
    mm = MultiphysicsMetamodel(base="ridge", n_components=2, regressor_kwargs={"alpha": 1e-6}).fit(X, Y)
    pred = mm.predict(X)
    assert pred.shape == (80, 12)
    assert mm.explained_variance > 0.99
    # erreur relative globale (Frobenius) : robuste aux lignes de norme faible
    rel = np.linalg.norm(pred - Y) / np.linalg.norm(Y)
    assert rel < 0.05


# -------------------------------------------------------------------- pipeline
def test_factory_unknown_kind():
    with pytest.raises(ValueError):
        _factory("aucune")


def test_build_chain_order_and_missing():
    models = {"toy_neutronics": object(), "channel_1d": object(), "thermal_rod_1d": object()}
    chain = build_chain(models)
    assert [getattr(s, "__class__", object) for s in chain]  # ordre ci-dessous
    # ordre attendu : canal → thermique → neutronique
    names = [id(s) for s in chain]
    assert names == [id(models["channel_1d"]), id(models["thermal_rod_1d"]), id(models["toy_neutronics"])]
    with pytest.raises(ValueError):
        build_chain({"channel_1d": object()})


@pytest.fixture(scope="module")
def petit_jeu(tmp_path_factory):
    thetas = sample_theta(3, method="latin", seed=7)
    store = CaseStore(theta_names=THETA_NAMES, neutronique="toy")
    for v in thetas:
        store.add(run_case(OperatingPoint.from_vector(v), neutronique="toy"))
    path = tmp_path_factory.mktemp("mm") / "petit.h5"
    store.save(path)
    return Dataset(path)


def test_train_monophysics_toy_neutronics(petit_jeu):
    mm = train_monophysics(petit_jeu, "toy_neutronics", kind="linear")
    assert mm.input_fields == ("rho_coolant_kg_m3", "t_fuel_avg_k")
    assert mm.output_fields == ("keff", "linear_power_w_m")
    out = mm.run(
        {
            "rho_coolant_kg_m3": np.full(20, 700.0),
            "t_fuel_avg_k": np.full(20, 900.0),
        }
    )
    assert out["keff"].shape == ()
    assert out["linear_power_w_m"].shape == (20,)
    assert np.isfinite(out["keff"])


def test_train_chain_and_run_chain(petit_jeu):
    models = train_chain(petit_jeu, kind="ridge")
    assert set(models) == {"channel_1d", "thermal_rod_1d", "toy_neutronics"}
    theta = OperatingPoint.from_vector(petit_jeu.theta[0])
    result = run_chain(models, theta, loop_kwargs={"tol": 1e-4, "max_iter": 60})
    assert result.iterations >= 1
    assert "keff" in result.state and "linear_power_w_m" in result.state
    assert np.isfinite(result.state["keff"])
    assert (result.state["linear_power_w_m"] > 0).all()
    # la puissance conservée : somme(q) * dz ≈ puissance du point θ (dz = H/n)
    q = result.state["linear_power_w_m"]
    dz = theta.height_m / theta.n_nodes
    assert abs(q.sum() * dz - theta.power_w) < 0.05 * theta.power_w


def test_train_multiphysics(petit_jeu):
    mm = train_multiphysics(petit_jeu, kind="ridge", n_components=None)
    M, names = petit_jeu.converged_matrix()
    pred = mm.predict(petit_jeu.theta)
    assert pred.shape == M.shape
    assert mm.explained_variance is None  # pas d'ACP
    mm2 = train_multiphysics(petit_jeu, kind="ridge", n_components=2)
    assert 0.0 < mm2.explained_variance <= 1.0
    assert mm2.predict(petit_jeu.theta).shape == M.shape


def test_configure_from_dataset(petit_jeu):
    mm = Ridge()
    configure(mm, petit_jeu, "thermal_rod_1d")
    assert mm.input_fields == ("linear_power_w_m", "t_clad_outer_k")
    # tri alphabétique : ring_temperatures (nœuds, 1) précède les deux champs
    assert mm.output_fields == ("ring_temperatures", "t_fuel_avg_k", "t_fuel_center_k")
    assert mm.output_shapes == ((20, 1), (20,), (20,))
    assert mm.name == "mm_thermal_rod_1d"


# --------------------------------------------------------------- modèle physique
@pytest.fixture(scope="module")
def physique():
    from emnuke.metamodels.physics import CalibratedPhysics

    return CalibratedPhysics()


def test_calibrated_physics_matches_jeu(physique, petit_jeu):
    M, names = petit_jeu.converged_matrix()
    pred = physique.predict(petit_jeu.theta)
    assert pred.shape == M.shape
    rel = np.linalg.norm(pred - M, axis=1) / np.linalg.norm(M, axis=1)
    assert np.max(rel) < 1e-2  # ≈ 2.5e-4 sur le DOE complet


def test_calibrated_physics_monotone_power(physique):
    lo = OperatingPoint(power_w=40e3).to_vector()
    hi = OperatingPoint(power_w=70e3).to_vector()
    h_lo, h_hi = physique.predict(np.array([lo, hi]))
    assert h_hi[0] > h_lo[0]  # enthalpie de sortie plus grande à puissance égale


def test_calibrated_physics_fit_checks_width(physique):
    physique.output_fields = ("a", "b")
    physique.output_shapes = ((), (3,))
    with pytest.raises(ValueError):
        physique.fit(np.zeros((2, 4)), np.zeros((2, 99)))


# ------------------------------------------------------------------------- PINN
def test_pinn_area_average_exact():
    from emnuke.metamodels.pinn import ConductionPINN

    p = ConductionPINN()
    rho = p._rho_grid()
    u = 1.0 - rho**2  # profil exact
    u_area, u_cen = p._avg_center(u[None, :])
    assert u_area[0] == pytest.approx(0.5, abs=1e-12)
    assert u_cen[0] == pytest.approx(1.0, abs=1e-12)


def _pinn_synthetic(pinn, n, seed):
    """Paires (q, t_paroi) → (t_avg, t_center) selon la solution exacte u = 1 − ρ²."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(15e3, 60e3, n)
    t_co = rng.uniform(555.0, 580.0, n)
    t_surf = pinn._surface(q, t_co)
    dt = pinn._delta_t(q)
    return (
        np.column_stack([q, t_co]),
        np.column_stack([t_surf + 0.5 * dt, t_surf + dt]),
    )


def test_pinn_fit_predict(petit_jeu=None):
    from emnuke.metamodels.pinn import ConductionPINN

    p = ConductionPINN(hidden=16, n_layers=2, n_collocation=32, n_steps=400, seed=0)
    X, Y = _pinn_synthetic(p, 200, seed=0)
    p.fit(X, Y)
    Xt, Yt = _pinn_synthetic(p, 50, seed=1)
    pred = p.predict(Xt)
    assert pred.shape == (50, 2)
    rel = np.linalg.norm(pred - Yt, axis=1) / np.linalg.norm(Yt, axis=1)
    assert np.median(rel) < 0.1
    assert (pred[:, 1] > pred[:, 0]).all()  # centre plus chaud que la moyenne


def test_pinn_expanded_pairs_and_run():
    from emnuke.metamodels.pinn import ConductionPINN

    p = ConductionPINN(hidden=8, n_layers=1, n_collocation=16, n_steps=50, seed=0)
    X, Y = _pinn_synthetic(p, 40, seed=2)
    p.fit(X, Y)
    # paires aplaties (n, 40 = 20 nœuds × 2 champs) comme le pipeline
    rng = np.random.default_rng(3)
    q = rng.uniform(15e3, 60e3, (5, 20))
    t_co = rng.uniform(555.0, 580.0, (5, 20))
    Xf = np.concatenate([q, t_co], axis=1)
    pred = p.predict(Xf)
    assert pred.shape == (5, 40)
    assert np.isfinite(pred).all()
    # interface run() (compatible boucle de Picard)
    out = p.run({"linear_power_w_m": q[0], "t_clad_outer_k": t_co[0]})
    assert set(out) == {"t_fuel_avg_k", "t_fuel_center_k"}
    assert out["t_fuel_avg_k"].shape == (20,)


def test_pinn_champs_anneaux():
    """`ring_temperatures` (n_rings = 1) : colonnes lues par nom de champ
    (ordre alphabétique : ring en tête), prédiction = moyenne surfacique
    reproduite par anneau."""
    from emnuke.metamodels.pinn import ConductionPINN

    p = ConductionPINN(hidden=8, n_layers=1, n_collocation=16, n_steps=50, seed=0)
    # contrat posé par `pipeline.configure` sur un jeu à anneaux
    p.output_fields = ("ring_temperatures", "t_fuel_avg_k", "t_fuel_center_k")
    p.output_shapes = ((20, 1), (20,), (20,))
    rng = np.random.default_rng(4)
    q = rng.uniform(15e3, 60e3, (5, 20))
    t_co = rng.uniform(555.0, 580.0, (5, 20))
    Xf = np.concatenate([q, t_co], axis=1)
    # Y exact (u = 1 − ρ²) dans l'ordre ring | avg | cen, ring reproduisant avg
    t_surf = p._surface(q, t_co)
    dt = p._delta_t(q)
    avg = t_surf + 0.5 * dt
    cen = t_surf + dt
    Y = np.concatenate([avg, avg, cen], axis=1)
    p.fit(Xf, Y)
    pred = p.predict(Xf)
    assert pred.shape == (5, 60)
    assert np.allclose(pred[:, :20], pred[:, 20:40])  # ring reproduit avg
    out = p.run({"linear_power_w_m": q[0], "t_clad_outer_k": t_co[0]})
    assert out["ring_temperatures"].shape == (20, 1)
    assert np.allclose(out["ring_temperatures"][:, 0], out["t_fuel_avg_k"])