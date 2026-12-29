"""Solveur neutronique OpenMC : crayon 3D découpé en mailles axiales.

Les fichiers d'entrée sont générés par templates Jinja (voir `templating.py`
et `templates/openmc_pin/`). Chaque maille axiale a ses propres températures
(combustible, gaine, eau) et sa propre densité d'eau ; les sections efficaces
sont interpolées en température par OpenMC. La puissance linéique par maille
vient du tally `kappa-fission` dans le combustible.

Choix de modélisation (simplifications assumées) :
- frontières réflectives sur les côtés, fuite (vide) en haut et en bas ;
- jeu pastille-gaine traité comme du vide ;
- gaine à la température de sa paroi externe ;
- compositions en nucléides simples (O16 seul, H1 seul).
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from emnuke.templating import render_directory

from .base import Fields, Solver

DEFAULT_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates" / "openmc_pin"

# Identifiants utilisés dans les templates
FUEL_MAT, CLAD_MAT, WATER_MAT_FIRST = 1, 2, 100
S_FUEL, S_CLAD_IN, S_CLAD_OUT = 1, 2, 3
X_MIN, X_MAX, Y_MIN, Y_MAX = 4, 5, 6, 7
Z_FIRST = 10
CELL_FIRST = 1000

# Masses atomiques (u) pour convertir l'enrichissement massique en fractions atomiques
_A_U235, _A_U238 = 235.0439, 238.0508

# Abondances atomiques naturelles du zirconium
_ZR_NATURAL = {"Zr90": 0.5145, "Zr91": 0.1122, "Zr92": 0.1715, "Zr94": 0.1738, "Zr96": 0.0280}


def uo2_nuclides(enrichment_wpercent: float) -> dict[str, float]:
    """Fractions atomiques de l'UO2 à partir de l'enrichissement massique en U235."""
    w5 = enrichment_wpercent / 100.0
    n5 = w5 / _A_U235
    n8 = (1.0 - w5) / _A_U238
    x5 = n5 / (n5 + n8)
    return {"U235": x5, "U238": 1.0 - x5, "O16": 2.0}


@dataclass(frozen=True)
class OpenMCConfig:
    # --- géométrie (cm) ; doit rester cohérente avec les autres solveurs
    n_nodes: int = 20
    height_cm: float = 366.0
    pitch_cm: float = 1.26
    r_fuel_cm: float = 0.41
    r_clad_in_cm: float = 0.418
    r_clad_out_cm: float = 0.475
    # --- matériaux
    power_per_rod_w: float = 65e3
    enrichment_wpercent: float = 3.0
    fuel_density_g_cm3: float = 10.4
    clad_density_g_cm3: float = 6.55
    water_sab: str = "c_H_in_H2O"
    # --- statistique Monte Carlo
    # Un crayon de 3,66 m a un rapport de dominance proche de 1 : la source de
    # fission converge lentement et les cycles restent corrélés. Il faut donc
    # beaucoup de cycles inactifs, à calibrer avec l'entropie de Shannon.
    particles: int = 10_000
    batches: int = 250
    inactive: int = 100
    seed: int = 1
    verbosity: int = 1
    source_from_power: bool = True  # source initiale ~ puissance courante
    entropy: bool = True  # suivi de l'entropie de Shannon (maillage axial)
    # --- exécution
    cross_sections: Path | None = None  # sinon variable OPENMC_CROSS_SECTIONS
    executable: str = "openmc"
    threads: int | None = None
    work_dir: Path = Path("runs/openmc")
    keep_files: bool = True
    template_dir: Path | None = None  # sinon templates fournis avec le paquet


def normalize_power(kappa_mean: np.ndarray, power_per_rod_w: float, dz_m: float) -> np.ndarray:
    """Convertit un tally kappa-fission par maille en puissance linéique (W/m).

    La somme de q' * dz sur le crayon vaut exactement `power_per_rod_w`.
    """
    kappa_mean = np.asarray(kappa_mean, dtype=float)
    return power_per_rod_w * kappa_mean / (kappa_mean.sum() * dz_m)


def _as_nodes(inputs: Fields, key: str, n: int) -> np.ndarray:
    arr = np.asarray(inputs[key], dtype=float)
    if arr.shape != (n,):
        raise ValueError(f"{key} doit avoir la forme ({n},), reçu {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{key} contient des valeurs non finies")
    return arr


class OpenMCSolver(Solver):
    name = "openmc_pin_3d"
    # `linear_power_w_m` sert uniquement à placer la source initiale de neutrons
    inputs = (
        "t_fuel_avg_k",
        "t_clad_outer_k",
        "t_coolant_k",
        "rho_coolant_kg_m3",
        "linear_power_w_m",
    )
    outputs = ("linear_power_w_m", "linear_power_std_w_m", "keff", "keff_std")

    def __init__(self, config: OpenMCConfig | None = None):
        self.config = config or OpenMCConfig()
        self._calls = 0

    # ------------------------------------------------------------------ API
    def run(self, inputs: Fields) -> dict[str, np.ndarray]:
        cfg = self.config
        self._calls += 1
        run_dir = Path(cfg.work_dir) / f"call_{self._calls:05d}"
        self.write_inputs(inputs, run_dir)
        self._execute(run_dir)
        kappa, kappa_std, keff, keff_std = self._read_statepoint(run_dir)

        dz_m = cfg.height_cm / 100.0 / cfg.n_nodes
        q = normalize_power(kappa, cfg.power_per_rod_w, dz_m)
        # écart-type ramené à l'échelle de q, en négligeant la corrélation
        # introduite par la normalisation
        q_std = cfg.power_per_rod_w * np.asarray(kappa_std) / (kappa.sum() * dz_m)
        if not cfg.keep_files:
            shutil.rmtree(run_dir, ignore_errors=True)
        return {
            "linear_power_w_m": q,
            "linear_power_std_w_m": q_std,
            "keff": np.asarray(keff),
            "keff_std": np.asarray(keff_std),
        }

    def write_inputs(self, inputs: Fields, run_dir: Path) -> list[Path]:
        """Génère les fichiers d'entrée OpenMC dans `run_dir` (sans lancer OpenMC)."""
        template_dir = self.config.template_dir or DEFAULT_TEMPLATE_DIR
        return render_directory(template_dir, self._context(inputs), Path(run_dir))

    # ------------------------------------------------------------- contexte
    def _context(self, inputs: Fields) -> dict:
        c = self.config
        n = c.n_nodes
        t_fuel = _as_nodes(inputs, "t_fuel_avg_k", n)
        t_clad = _as_nodes(inputs, "t_clad_outer_k", n)
        t_water = _as_nodes(inputs, "t_coolant_k", n)
        rho = _as_nodes(inputs, "rho_coolant_kg_m3", n)

        nodes = []
        for i in range(n):
            base = CELL_FIRST + 10 * i
            nodes.append(
                dict(
                    i=i,
                    fuel_cell=base + 1,
                    gap_cell=base + 2,
                    clad_cell=base + 3,
                    water_cell=base + 4,
                    water_mat=WATER_MAT_FIRST + i,
                    zlo=Z_FIRST + i,
                    zhi=Z_FIRST + i + 1,
                    t_fuel=float(t_fuel[i]),
                    t_clad=float(t_clad[i]),
                    t_water=float(t_water[i]),
                    rho_g_cm3=float(rho[i]) / 1000.0,
                )
            )
        z_edges, z_pdf = None, None
        if c.source_from_power and "linear_power_w_m" in inputs:
            q = _as_nodes(inputs, "linear_power_w_m", n)
            if q.max() <= 0.0:
                raise ValueError("linear_power_w_m doit contenir au moins une valeur > 0")
            q = np.clip(q, 0.01 * q.max(), None)  # pas de maille « vide » de source
            dz = c.height_cm / n
            z_pdf = [float(v) for v in q / (q.sum() * dz)] + [0.0]
            z_edges = [k * dz for k in range(n + 1)]
        return dict(
            z_edges=z_edges,
            z_pdf=z_pdf,
            entropy=c.entropy,
            nodes=nodes,
            n_nodes=n,
            height_cm=c.height_cm,
            dz_cm=c.height_cm / n,
            half_pitch=c.pitch_cm / 2.0,
            r_fuel=c.r_fuel_cm,
            r_clad_in=c.r_clad_in_cm,
            r_clad_out=c.r_clad_out_cm,
            fuel_mat=FUEL_MAT,
            clad_mat=CLAD_MAT,
            s_fuel=S_FUEL,
            s_clad_in=S_CLAD_IN,
            s_clad_out=S_CLAD_OUT,
            x_min=X_MIN,
            x_max=X_MAX,
            y_min=Y_MIN,
            y_max=Y_MAX,
            z_first=Z_FIRST,
            fuel_density=c.fuel_density_g_cm3,
            clad_density=c.clad_density_g_cm3,
            fuel_nuclides=uo2_nuclides(c.enrichment_wpercent),
            clad_nuclides=dict(_ZR_NATURAL),
            water_nuclides={"H1": 2.0, "O16": 1.0},
            water_sab=c.water_sab,
            particles=c.particles,
            batches=c.batches,
            inactive=c.inactive,
            seed=c.seed + self._calls,
            verbosity=c.verbosity,
        )

    # ------------------------------------------------------------ exécution
    def _execute(self, run_dir: Path) -> None:
        cfg = self.config
        env = os.environ.copy()
        if cfg.cross_sections is not None:
            env["OPENMC_CROSS_SECTIONS"] = str(cfg.cross_sections)
        xs = env.get("OPENMC_CROSS_SECTIONS")
        if not xs:
            raise RuntimeError(
                "Sections efficaces non définies : renseigner OpenMCConfig.cross_sections "
                "ou la variable d'environnement OPENMC_CROSS_SECTIONS."
            )
        if not Path(xs).is_file():
            raise FileNotFoundError(f"cross_sections.xml introuvable : {xs}")
        if shutil.which(cfg.executable) is None:
            raise FileNotFoundError(
                f"Exécutable '{cfg.executable}' introuvable (environnement conda activé ?)"
            )
        if cfg.threads:
            env["OMP_NUM_THREADS"] = str(cfg.threads)

        proc = subprocess.run(
            [cfg.executable], cwd=run_dir, env=env, capture_output=True, text=True
        )
        log = Path(run_dir) / "openmc.log"
        log.write_text(proc.stdout + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
            raise RuntimeError(
                f"OpenMC a échoué (code {proc.returncode}), journal : {log}\n{tail}"
            )

    def _read_statepoint(
        self, run_dir: Path
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        import openmc  # import tardif : le reste du paquet n'en dépend pas

        sp_path = Path(run_dir) / f"statepoint.{self.config.batches}.h5"
        with openmc.StatePoint(sp_path) as sp:
            tally = sp.get_tally(name="kappa-fission")
            kappa = np.asarray(tally.mean, dtype=float).ravel()
            kappa_std = np.asarray(tally.std_dev, dtype=float).ravel()
            keff = sp.keff
            return kappa, kappa_std, float(keff.nominal_value), float(keff.std_dev)


def read_entropy(run_dir: Path, batches: int) -> np.ndarray | None:
    """Entropie de Shannon de la source de fission, cycle par cycle (ou None)."""
    import openmc

    with openmc.StatePoint(Path(run_dir) / f"statepoint.{batches}.h5") as sp:
        ent = sp.entropy
        return None if ent is None else np.asarray(ent, dtype=float)
