import os
from pathlib import Path

XS = Path("~/projects/emnuke/data/nuclear/endfb-viii.0-hdf5/cross_sections.xml").expanduser()
if not XS.is_file():
    raise FileNotFoundError(f"cross_sections.xml introuvable : {XS}")
os.environ["OPENMC_CROSS_SECTIONS"] = str(XS)

import openmc

fuel = openmc.Material(name="UO2")
fuel.set_density("g/cm3", 10.4)
fuel.add_element("U", 1.0, enrichment=3.0)
fuel.add_element("O", 2.0)

clad = openmc.Material(name="Zr")
clad.set_density("g/cm3", 6.55)
clad.add_element("Zr", 1.0)

water = openmc.Material(name="H2O")
water.set_density("g/cm3", 0.72)
water.add_element("H", 2.0)
water.add_element("O", 1.0)
water.add_s_alpha_beta("c_H_in_H2O")

fr = openmc.ZCylinder(r=0.41)
cr = openmc.ZCylinder(r=0.475)
box = openmc.model.RectangularPrism(1.26, 1.26, boundary_type="reflective")

cells = [
    openmc.Cell(fill=fuel, region=-fr),
    openmc.Cell(fill=clad, region=+fr & -cr),
    openmc.Cell(fill=water, region=+cr & -box),
]

settings = openmc.Settings()
settings.batches, settings.inactive, settings.particles = 120, 20, 5000
settings.source = openmc.IndependentSource(space=openmc.stats.Point((0, 0, 0)))

model = openmc.Model(
    geometry=openmc.Geometry(cells),
    materials=openmc.Materials([fuel, clad, water]),
    settings=settings,
)
sp_path = model.run()
with openmc.StatePoint(sp_path) as sp:
    print(sp.keff)