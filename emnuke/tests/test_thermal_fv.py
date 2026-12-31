"""Tests du solveur thermique volumes finis k(T) et de la corrélation Fink.

Couvre : points de référence IAEA TECDOC-1496, conservation de l'énergie,
conformité à la solution analytique à conductivité constante, monotonie du
profil radial, températures par anneaux (entrée du couplage 2D), garde-fous
de maillage, et intégration (`build_solvers`, `build_chain`, `CalibratedPhysics`).
"""

import numpy as np
import pytest

import emnuke.solvers.thermal_fv as tfv
from emnuke.metamodels import build_chain
from emnuke.operating import OperatingPoint, build_solvers
from emnuke.solvers import (
    FVRodParams,
    REFERENCE_95TD,
    ThermalFVSolver,
    ThermalRodSolver,
    conductivity_uo2,
)

Q_REF = 65e3 / 3.66  # puissance linéique au point θ par défaut [W/m]
T_CO_REF = 590.0  # surface externe de gaine au point θ par défaut [K]


# ------------------------------------------------------------- corrélation Fink
def test_fink_reference_points():
    """Tous les points du tableau IAEA (95 % TD) reproduits à ± 0,5 %."""
    for t_k, k_ref in REFERENCE_95TD:
        k = float(conductivity_uo2(t_k))
        assert abs(k - k_ref) / k_ref < 0.005, f"T = {t_k} K : k = {k:.3f} vs {k_ref}"


def test_fink_scalar_and_vector():
    assert conductivity_uo2(np.array([600.0, 900.0])).shape == (2,)
    assert np.isfinite(float(conductivity_uo2(900.0)))


def test_fink_minimum_puis_remontee():
    """Minimum vers 2000 K (terme réticulaire), remontée ensuite (ambipolaire)."""
    assert float(conductivity_uo2(1500.0)) > float(conductivity_uo2(2000.0))
    assert float(conductivity_uo2(2500.0)) > float(conductivity_uo2(2000.0))


# ------------------------------------------------------------ solveur volumes finis
@pytest.fixture(scope="module")
def fv():
    return ThermalFVSolver()


def test_contrat(fv):
    assert fv.name == "thermal_rod_fv"
    assert fv.inputs == ("linear_power_w_m", "t_clad_outer_k")
    assert fv.outputs == (
        "t_fuel_avg_k",
        "t_fuel_center_k",
        "ring_temperatures",
    )


def test_garde_fous_maillage():
    with pytest.raises(ValueError):
        ThermalFVSolver(FVRodParams(n_fuel_cells=1))
    with pytest.raises(ValueError):
        ThermalFVSolver(FVRodParams(n_clad_cells=1))


def test_conversation_energie(fv):
    """P' entrant = flux conductif franchissant la surface externe de gaine.

    Le schéma en volumes finis est conservatif par construction (forme flux) ;
    le solde doit être au niveau machine.
    """
    _, _, t = fv._solve_one(Q_REF, T_CO_REF)
    gb = fv._gb_geo * fv.params.k_clad_w_m_k  # conductance cellule → paroi
    q_out = gb * (t[-1] - T_CO_REF)
    assert abs(q_out - Q_REF) / Q_REF < 1e-10


def test_recupere_analytique_k_constant(monkeypatch):
    """À k = 3,0 W·m⁻¹·K⁻¹ constant, le FV converge vers la solution
    analytique `ThermalRodSolver` (erreur < 0,1 % à 48 cellules)."""
    monkeypatch.setattr(
        tfv, "conductivity_uo2", lambda t: 3.0 * np.ones_like(np.asarray(t, float))
    )
    solver = ThermalFVSolver(FVRodParams(n_fuel_cells=48, n_clad_cells=12))
    ref = ThermalRodSolver()
    q = np.array([40e3 / 3.66, 55e3 / 3.66, 70e3 / 3.66])
    tco = np.array([585.0, 590.0, 600.0])
    inp = {"linear_power_w_m": q, "t_clad_outer_k": tco}
    out = solver.run(inp)
    exp = ref.run(inp)
    assert np.allclose(out["t_fuel_avg_k"], exp["t_fuel_avg_k"], rtol=1e-3)
    assert np.allclose(out["t_fuel_center_k"], exp["t_fuel_center_k"], rtol=1e-3)


def test_picard_converge(fv):
    """La substitution successive sur k(T) est convergée : doubliner
    `max_iter` ne change pas la solution."""
    inp = {"linear_power_w_m": np.array([Q_REF]), "t_clad_outer_k": np.array([T_CO_REF])}
    large = ThermalFVSolver(FVRodParams(max_iter=200))
    a, b = fv.run(inp), large.run(inp)
    assert np.allclose(a["t_fuel_avg_k"], b["t_fuel_avg_k"], rtol=1e-10)
    assert np.allclose(a["t_fuel_center_k"], b["t_fuel_center_k"], rtol=1e-10)


def test_profil_radial_monotone(fv):
    """T décroît du centre vers la paroi (génération uniforme, k > 0)."""
    _, _, t = fv._solve_one(Q_REF, T_CO_REF)
    assert np.all(np.diff(t) < 0)


def test_k_variable_refroidit(fv):
    """k(T) UO₂ > 3,0 aux températures d'exploitation → combustible plus
    frais que la chaîne analytique à k constant."""
    ref = ThermalRodSolver()
    inp = {"linear_power_w_m": np.array([Q_REF]), "t_clad_outer_k": np.array([T_CO_REF])}
    assert fv.run(inp)["t_fuel_avg_k"][0] < ref.run(inp)["t_fuel_avg_k"][0]


# ------------------------------------------------------------ températures par anneau
def test_ring_temperatures(fv):
    q = np.full(3, Q_REF)
    tco = np.full(3, T_CO_REF)
    inp = {"linear_power_w_m": q, "t_clad_outer_k": tco}

    rings = fv.ring_temperatures(inp, 4)
    assert rings.shape == (3, 4)
    # plus chaud vers l'axe
    assert np.all(np.diff(rings, axis=1) < 0)

    # n_rings = 1 : moyenne volumique = t_fuel_avg_k
    out = fv.run(inp)
    r1 = fv.ring_temperatures(inp, 1)
    assert np.allclose(r1[:, 0], out["t_fuel_avg_k"], rtol=1e-12)

    # moyenne pondérée par les volumes d'anneaux = t_fuel_avg_k
    # (partition exacte : 24 cellules / 4 anneaux)
    p = fv.params
    edges = np.linspace(0.0, p.r_fuel_m, 5)
    v = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    assert np.allclose(rings @ v / v.sum(), out["t_fuel_avg_k"], rtol=1e-12)


def test_ring_temperatures_garde_fous(fv):
    inp = {"linear_power_w_m": np.array([Q_REF]), "t_clad_outer_k": np.array([T_CO_REF])}
    with pytest.raises(ValueError):
        fv.ring_temperatures(inp, 0)
    with pytest.raises(ValueError):
        fv.ring_temperatures(inp, fv.params.n_fuel_cells + 1)


def test_run_fournit_ring_temperatures():
    """`run` agrège les anneaux depuis le profil résolu (sans re-solve) :
    n_rings = 1 (défaut) → ring[:, 0] == t_fuel_avg_k ; n_rings = 4 →
    identique à la méthode `ring_temperatures` du solveur par défaut."""
    inp = {
        "linear_power_w_m": np.full(3, Q_REF),
        "t_clad_outer_k": np.full(3, T_CO_REF),
    }
    out = ThermalFVSolver().run(inp)
    r1 = out["ring_temperatures"]
    assert r1.shape == (3, 1)
    assert np.allclose(r1[:, 0], out["t_fuel_avg_k"], rtol=1e-12)

    r4 = ThermalFVSolver(FVRodParams(n_rings=4)).run(inp)["ring_temperatures"]
    assert r4.shape == (3, 4)
    assert np.allclose(r4, ThermalFVSolver().ring_temperatures(inp, 4), rtol=1e-12)
    # plus chaud vers l'axe
    assert np.all(np.diff(r4, axis=1) < 0)


def test_garde_fous_n_rings():
    with pytest.raises(ValueError):
        ThermalFVSolver(FVRodParams(n_rings=0))
    with pytest.raises(ValueError):
        ThermalFVSolver(FVRodParams(n_rings=25))  # > n_fuel_cells = 24


# ------------------------------------------------------------------- intégration
def test_build_solvers_thermal_fv():
    solvers = build_solvers(OperatingPoint(), neutronique="toy", thermal="fv")
    assert [s.name for s in solvers] == [
        "channel_1d",
        "thermal_rod_fv",
        "toy_neutronics",
    ]
    # le défaut reste la chaîne historique (rétrocompatibilité des jeux)
    solvers = build_solvers(OperatingPoint(), neutronique="toy")
    assert solvers[1].name == "thermal_rod_1d"
    with pytest.raises(ValueError):
        build_solvers(OperatingPoint(), thermal="inconnu")


def test_run_case_thermal_fv():
    from emnuke.datasets import run_case

    case = run_case(OperatingPoint(), neutronique="toy", thermal="fv")
    assert case["converged_flag"]
    assert "thermal_rod_fv" in case["trajectories"]
    assert set(case["converged"]) >= {"t_fuel_avg_k", "t_fuel_center_k"}


def test_build_chain_accepte_fv():
    models = {
        "toy_neutronics": object(),
        "channel_1d": object(),
        "thermal_rod_fv": object(),
    }
    chain = build_chain(models)
    assert [id(s) for s in chain] == [
        id(models["channel_1d"]),
        id(models["thermal_rod_fv"]),
        id(models["toy_neutronics"]),
    ]


def test_calibrated_physics_fink():
    """`fuel_k_model="fink"` : combustible plus frais (k > 3,0 à ces T),
    donc Doppler moindre et keff supérieur à la version k constante."""
    from emnuke.metamodels.physics import CalibratedPhysics

    const = CalibratedPhysics()
    fink = CalibratedPhysics(fuel_k_model="fink")
    theta = OperatingPoint().to_vector()[None, :]
    h_c, h_f = const.predict(theta)[0], fink.predict(theta)[0]
    # ordre alphabétique : enthalpie, keff (scalaires) puis puissance, rho,
    # ring_temperatures, paroi, eau (5 × n), puis t_fuel_avg, t_fuel_center
    i_avg = 2 + 5 * const.n_nodes
    assert h_f[i_avg : i_avg + 20].mean() < h_c[i_avg : i_avg + 20].mean()
    assert h_f[1] > h_c[1]  # keff
    with pytest.raises(ValueError):
        CalibratedPhysics(fuel_k_model="inconnu")