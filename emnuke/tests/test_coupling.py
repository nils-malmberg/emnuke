import numpy as np
from iapws import IAPWS97

from emnuke.coupling import CoupledLoop
from emnuke.solvers import ChannelParams, ChannelSolver, ThermalRodSolver, ToyNeutronics

N = 20


def build(power_w=65e3, relaxation=0.7):
    cp = ChannelParams(n_nodes=N)
    channel = ChannelSolver(cp)
    thermal = ThermalRodSolver()
    neutro = ToyNeutronics(n_nodes=N, height_m=cp.height_m, power_per_rod_w=power_w)
    loop = CoupledLoop([channel, thermal, neutro], relaxation=relaxation)
    q0 = np.full(N, power_w / cp.height_m)
    return cp, loop, q0


def test_converges():
    _, loop, q0 = build()
    res = loop.run({"linear_power_w_m": q0})
    assert res.converged
    assert res.residuals[-1] < 1e-6


def test_power_conservation():
    cp, loop, q0 = build()
    res = loop.run({"linear_power_w_m": q0})
    dz = cp.height_m / N
    assert np.isclose(res.state["linear_power_w_m"].sum() * dz, 65e3, rtol=1e-6)


def test_energy_balance():
    cp, loop, q0 = build()
    res = loop.run({"linear_power_w_m": q0})
    h_in = IAPWS97(P=cp.pressure_mpa, T=cp.t_inlet_k).h
    dh = res.state["enthalpy_outlet_kj_kg"] - h_in
    assert np.isclose(dh, 65e3 / cp.mdot_kg_s / 1e3, rtol=1e-4)


def test_temperature_ordering():
    _, loop, q0 = build()
    s = loop.run({"linear_power_w_m": q0}).state
    assert np.all(s["t_fuel_center_k"] > s["t_fuel_avg_k"])
    assert np.all(s["t_fuel_avg_k"] > s["t_clad_outer_k"])
    assert np.all(s["t_clad_outer_k"] > s["t_coolant_k"])
    assert np.all(np.diff(s["t_coolant_k"]) > 0)


def test_doppler_feedback_sign():
    _, loop_a, q0_a = build(power_w=65e3)
    _, loop_b, q0_b = build(power_w=80e3)
    k_a = loop_a.run({"linear_power_w_m": q0_a}).state["keff"]
    k_b = loop_b.run({"linear_power_w_m": q0_b}).state["keff"]
    assert k_b < k_a


# ------------------------------------------------------------ moyennage (solveur bruité)
class NoisyNeutronics(ToyNeutronics):
    """Neutronique jouet + bruit multiplicatif indépendant à chaque appel (type Monte Carlo)."""

    def __init__(self, sigma, seed=0, **kw):
        super().__init__(**kw)
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)

    def run(self, inputs):
        out = super().run(inputs)
        out["linear_power_w_m"] = out["linear_power_w_m"] * np.exp(
            self.rng.normal(0.0, self.sigma, size=self.n_nodes)
        )
        return out


def noisy_loop(**loop_kw):
    cp = ChannelParams(n_nodes=N)
    neutro = NoisyNeutronics(0.05, seed=42, n_nodes=N, height_m=cp.height_m)
    loop = CoupledLoop([ChannelSolver(cp), ThermalRodSolver(), neutro], **loop_kw)
    return loop, np.full(N, 65e3 / cp.height_m)


def test_constant_relaxation_stalls_on_noise():
    loop, q0 = noisy_loop(relaxation=0.5, tol=1e-3, max_iter=40)
    assert not loop.run({"linear_power_w_m": q0}).converged


def test_averaging_converges_on_noisy_solver():
    # référence sans bruit
    _, ref_loop, q0 = build(relaxation=0.7)
    q_ref = ref_loop.run({"linear_power_w_m": q0}).state["linear_power_w_m"]

    loop, q0 = noisy_loop(
        relaxation=0.5,
        averaging_threshold=0.2,
        min_samples=8,
        se_tol=0.01,
        max_iter=300,
    )
    res = loop.run({"linear_power_w_m": q0})
    assert res.converged
    assert res.n_samples >= 8
    assert res.standard_error < 0.01
    q = res.state["linear_power_w_m"]
    err = np.linalg.norm(q - q_ref) / np.linalg.norm(q_ref)
    assert err < 0.04  # de l'ordre de l'erreur-type annoncée (1 %), avec marge


def test_averaging_with_deterministic_solvers_stops_quickly():
    _, loop, q0 = build()
    loop.averaging_threshold = 0.1
    loop.min_samples = 4
    loop.se_tol = 1e-3
    loop.tol = 1e-12  # le critère de relaxation seule ne suffirait pas
    res = loop.run({"linear_power_w_m": q0})
    assert res.converged
    assert res.n_samples >= 4
    assert res.standard_error < 1e-3
