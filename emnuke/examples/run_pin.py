"""Boucle couplée sur un crayon, avec le solveur neutronique jouet."""
import numpy as np

from emnuke.coupling import CoupledLoop
from emnuke.solvers import ChannelParams, ChannelSolver, ThermalRodSolver, ToyNeutronics

N = 20
cp = ChannelParams(n_nodes=N)
loop = CoupledLoop(
    [ChannelSolver(cp), ThermalRodSolver(), ToyNeutronics(n_nodes=N, height_m=cp.height_m)],
    relaxation=0.7,
)
res = loop.run({"linear_power_w_m": np.full(N, 65e3 / cp.height_m)})
s = res.state
print(f"convergé: {res.converged} en {res.iterations} itérations")
print(f"keff (jouet)           : {float(s['keff']):.5f}")
print(f"T eau entrée -> sortie : {s['t_coolant_k'][0]:.1f} -> {s['t_coolant_k'][-1]:.1f} K")
print(f"T combustible centre max: {s['t_fuel_center_k'].max():.0f} K")
print(f"puissance linéique max : {s['linear_power_w_m'].max() / 1e3:.1f} kW/m")
