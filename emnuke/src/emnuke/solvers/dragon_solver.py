"""Solveur neutronique DRAGON 5.1 : pincell UO2 2D (deterministe).

Le fichier d'entrée est un script CLE-2000 (``.x2m``) généré par template
Jinja (voir `templating.py` et `templates/dragon_pin/`). Le binaire ``Dragon``
lit le script sur son **stdin** et rend le listing sur stdout ; le solveur
extrait ``FINAL KEFF=`` du listing et vérifie la terminaison normale.

Choix de modélisation (simplifications assumées) :
- pincell 2D mono-maille, frontières réfléchissantes (maille infinie) ;
- combustible découpé en ``n_rings`` anneaux radiaux équidistants, puis gap
  quasi-vide, gaine Zr, eau — même géométrie radiale que le solveur OpenMC ;
- transport déterministe : flux d'auto-écrantage SYBILT, tables de probabilité
  (USS, méthode des sous-groupes, CALENDF), probabilités de collision (CP),
  valeur propre k (FLU TYPE K) ;
- bibliothèque JEFF-3.1.1 / SHEM-295 (``DLIB_295``), 295 groupes ;
- une température par anneau de combustible (moyenne axiale du champ
  ``ring_temperatures``) ; gaine et réfrigérant en température moyenne axiale
  (les champs axiaux des solveurs thermiques sont moyennés) ; densités imposées
  par l'utilisateur (pas de combustion, pas de retour thermohydraulique).

Validation (voir docs/dragon.md) :
- plomberie sous-processus : banc Rowland ECCO 1962 rejoué (keff 1,388335
  contre 1,388390 en référence, DELTA 3,98e-05) ;
- géométrie emnuke : run de cohérence keff = 1,325976 (3 %w, 600 K,
  eau 0,715 g/cm3, DLIB_295).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from emnuke.templating import render_directory

from .base import Fields, Solver

DEFAULT_TEMPLATE_DIR = Path(__file__).resolve().parents[1] / "templates" / "dragon_pin"

#: marqueur de terminaison normale dans le listing DRAGON
SUCCESS_MARK = "normal end of execution"
#: expression régulière : valeur propre finale du listing
_KEFF_RE = re.compile(r"FINAL KEFF=\s*([0-9.Ee+-]+)")

# --- constantes physiques ----------------------------------------------------
_N_A = 6.02214076e23  # nombre d'Avogadro (mol^-1)
_A_U235, _A_U238, _A_O16 = 235.0439, 238.0508, 15.999  # masses atomiques (u)
_A_ZR = 91.224  # masse molaire du zirconium naturel (g/mol)
_M_H2O = 18.015  # masse molaire de l'eau (g/mol)

# abondances atomiques naturelles du zirconium (fractions)
_ZR_NATURAL = {
    "Zr90": 0.5145,
    "Zr91": 0.1122,
    "Zr92": 0.1715,
    "Zr94": 0.1738,
    "Zr96": 0.0280,
}


def uo2_atom_densities(enrichment_wpercent: float, density_g_cm3: float) -> dict[str, float]:
    """Densités atomiques du UO2 en 1e24 atomes/cm3 (unités DRAGON).

    `enrichment_wpercent` est l'enrichissement **massique** en U235 ; la masse
    molaire du UO2 en découle (fractions atomiques de l'uranium déduites des
    fractions massiques). Formules validées contre le banc Rowland.
    """
    w5 = enrichment_wpercent / 100.0
    n5 = w5 / _A_U235  # moles d'U235 par gramme d'uranium
    n8 = (1.0 - w5) / _A_U238
    x5 = n5 / (n5 + n8)  # fraction atomique de U235 dans l'uranium
    m_uo2 = x5 * _A_U235 + (1.0 - x5) * _A_U238 + 2.0 * _A_O16  # g/mol
    n_u = density_g_cm3 * _N_A / m_uo2 / 1e24  # « molécules » de UO2 (1e24/cm3)
    return {"U235": x5 * n_u, "U238": (1.0 - x5) * n_u, "O16": 2.0 * n_u}


def water_atom_densities(rho_g_cm3: float) -> dict[str, float]:
    """Densités atomiques de l'eau liquide en 1e24 atomes/cm3 (H1, O16)."""
    n_h2o = rho_g_cm3 * _N_A / _M_H2O / 1e24
    return {"H1": 2.0 * n_h2o, "O16": n_h2o}


def zirconium_atom_densities(rho_g_cm3: float) -> dict[str, float]:
    """Densités atomiques du zirconium naturel en 1e24 atomes/cm3."""
    n_zr = rho_g_cm3 * _N_A / _A_ZR / 1e24
    return {name: frac * n_zr for name, frac in _ZR_NATURAL.items()}


def _dragon_real(value: float, sig: int = 5) -> str:
    """Formate un réel à `sig` chiffres significatifs, notation DRAGON (``7.0466E-4``)."""
    s = f"{value:.{sig - 1}E}"
    return s.replace("E-0", "E-").replace("E+0", "E+")


def _dragon_num(value: float) -> str:
    """Formate une valeur géométrique ou une densité sans exposant (``1.26``)."""
    return f"{value:.6g}"


def parse_keff(listing: str) -> float:
    """Extrait le keff final d'un listing DRAGON (dernière occurrence)."""
    matches = _KEFF_RE.findall(listing)
    if not matches:
        raise RuntimeError("Aucune ligne 'FINAL KEFF=' trouvée dans le listing DRAGON")
    return float(matches[-1])


@dataclass(frozen=True)
class DragonConfig:
    # --- géométrie (cm) ; doit rester cohérente avec les autres solveurs
    pitch_cm: float = 1.26
    r_fuel_cm: float = 0.41
    r_clad_in_cm: float = 0.418
    r_clad_out_cm: float = 0.475
    n_rings: int = 1  # anneaux radiaux de combustible (température par anneau)
    # --- matériaux
    enrichment_wpercent: float = 3.0
    fuel_density_g_cm3: float = 10.4
    clad_density_g_cm3: float = 6.55
    # densité O16 du gap quasi-vide (1e24 atomes/cm3), reprise du cas de
    # référence APOLLO (Mix_UOX.c2m) ; le gap ne joue aucun rôle dans keff.
    gap_o16_density: float = 3.76439e-6
    # --- bibliothèque et transport
    library_file: str = "DLIB_295"  # JEFF-3.1.1, structure SHEM-295
    grmin: int = 52  # premier groupe où s'applique l'auto-écrantage (USS)
    # --- exécution
    executable: Path = Path(
        "/home/nils/projects/dragon5/Dragon/bin/Linux_x86_64/Dragon"
    )
    draglib_dir: Path = Path(
        "/home/nils/projects/libraries/l_endian/draglibJeff3p1p1SHEM295_v5p1"
    )
    dragon_data_dir: Path = Path("/home/nils/projects/dragon5/Dragon/data")
    threads: int | None = None
    timeout_s: float = 600.0
    work_dir: Path = Path("runs/dragon")
    template_dir: Path | None = None  # sinon templates fournis avec le paquet


def _as_scalar(inputs: Fields, key: str) -> float:
    """Lit une entrée scalaire (solveur 2D mono-maille, pas de dimension axiale).

    Accepte un scalaire (taille 1) ou un champ axial ``(n_mailles,)`` produit
    par les solveurs thermiques : la moyenne axiale est alors prise,
    homogénéisation légitime pour le modèle 2D mono-maille. Les formes 2D ou
    vides sont refusées.
    """
    arr = np.asarray(inputs[key], dtype=float)
    if arr.size == 1:
        value = float(arr.ravel()[0])
    elif arr.ndim == 1 and arr.size > 0:
        value = float(arr.mean())
    else:
        raise ValueError(
            f"{key} doit être un scalaire ou un champ axial (n_mailles,), "
            f"reçu {arr.shape}"
        )
    if not np.isfinite(value):
        raise ValueError(f"{key} contient une valeur non finie")
    return value


def _ring_temperatures(inputs: Fields, n_rings: int) -> np.ndarray:
    """Lit les températures d'anneau sous forme de vecteur ``(n_rings,)``.

    Accepte la forme ``(n_mailles, n_rings)`` — moyenne axiale de chaque
    anneau, le solveur DRAGON étant 2D mono-maille — ou directement
    ``(n_rings,)``.
    """
    if n_rings < 1:
        raise ValueError(f"n_rings doit valoir au moins 1, reçu {n_rings}")
    arr = np.asarray(inputs["ring_temperatures"], dtype=float)
    if arr.shape == (n_rings,):
        rings = arr
    elif arr.ndim == 2 and arr.shape[1] == n_rings:
        rings = arr.mean(axis=0)
    else:
        raise ValueError(
            f"ring_temperatures doit avoir la forme (n_mailles, {n_rings}) ou "
            f"({n_rings},), reçu {arr.shape}"
        )
    if not np.all(np.isfinite(rings)):
        raise ValueError("ring_temperatures contient une valeur non finie")
    if np.any(rings <= 0.0):
        raise ValueError("ring_temperatures doit être strictement positive")
    return rings


class DragonSolver(Solver):
    name = "dragon_pin_2d"
    inputs = (
        "ring_temperatures",
        "t_clad_outer_k",
        "t_coolant_k",
        "rho_coolant_kg_m3",
    )
    outputs = ("keff",)

    def __init__(self, config: DragonConfig | None = None):
        self.config = config or DragonConfig()
        self._calls = 0

    # ------------------------------------------------------------------ API
    def run(self, inputs: Fields) -> dict[str, np.ndarray]:
        self._calls += 1
        run_dir = Path(self.config.work_dir) / f"call_{self._calls:05d}"
        self.write_inputs(inputs, run_dir)
        self._execute(run_dir)
        listing = (run_dir / "dragon_listing.txt").read_text(encoding="utf-8")
        return {"keff": np.asarray(parse_keff(listing))}

    def write_inputs(self, inputs: Fields, run_dir: Path) -> list[Path]:
        """Génère le fichier d'entrée DRAGON dans `run_dir` (sans lancer Dragon)."""
        template_dir = self.config.template_dir or DEFAULT_TEMPLATE_DIR
        return render_directory(template_dir, self._context(inputs), Path(run_dir))

    # ------------------------------------------------------------- contexte
    def _context(self, inputs: Fields) -> dict:
        c = self.config
        rings = _ring_temperatures(inputs, c.n_rings)
        t_clad = _as_scalar(inputs, "t_clad_outer_k")
        t_water = _as_scalar(inputs, "t_coolant_k")
        rho_water = _as_scalar(inputs, "rho_coolant_kg_m3") / 1000.0  # g/cm3

        # garde-fous structurels
        if c.n_rings < 1:
            raise ValueError(f"n_rings doit valoir au moins 1, reçu {c.n_rings}")
        if not 0.0 < c.r_fuel_cm < c.r_clad_in_cm < c.r_clad_out_cm < c.pitch_cm / 2.0:
            raise ValueError(
                "rayons incohérents : 0 < r_fuel < r_clad_in < r_clad_out < pitch/2 attendu"
            )
        if not 0.0 < c.enrichment_wpercent <= 100.0:
            raise ValueError(
                f"enrichissement hors intervalle (0, 100] %w : {c.enrichment_wpercent}"
            )
        if min(c.fuel_density_g_cm3, c.clad_density_g_cm3, rho_water) <= 0.0:
            raise ValueError("les densités doivent être strictement positives")
        for name, t in (
            ("t_clad_outer_k", t_clad),
            ("t_coolant_k", t_water),
        ):
            if t <= 0.0:
                raise ValueError(f"{name} doit être strictement positive")

        fuel = uo2_atom_densities(c.enrichment_wpercent, c.fuel_density_g_cm3)
        clad = zirconium_atom_densities(c.clad_density_g_cm3)
        water = water_atom_densities(rho_water)

        return dict(
            titre=f"EMNUKE UO2 e{c.enrichment_wpercent:g} T{rings.mean():.0f}",
            fichier_biblio=c.library_file,
            an2d=12,
            densur=20.0,
            n_rings=c.n_rings,
            pitch=_dragon_num(c.pitch_cm),
            # rayons des interfaces inter-anneaux (0 en interne, r_fuel en externe)
            rayons=[
                _dragon_num(c.r_fuel_cm * j / c.n_rings) for j in range(1, c.n_rings)
            ],
            r_fuel=_dragon_num(c.r_fuel_cm),
            r_clad_in=_dragon_num(c.r_clad_in_cm),
            r_clad_out=_dragon_num(c.r_clad_out_cm),
            t_anneaux=[f"{t:.1f}" for t in rings],  # intérieur → extérieur
            t_gap=f"{rings.mean():.1f}",  # gap quasi-vide : température sans rôle
            t_clad=f"{t_clad:.1f}",
            t_eau=f"{t_water:.1f}",
            densite_comb=_dragon_num(c.fuel_density_g_cm3),
            densite_gaine=_dragon_num(c.clad_density_g_cm3),
            rho_eau=_dragon_num(rho_water),
            enrich=f"{c.enrichment_wpercent:g}",
            n_u235=_dragon_real(fuel["U235"]),
            n_u238=_dragon_real(fuel["U238"]),
            n_o16_comb=_dragon_real(fuel["O16"]),
            n_o16_gap=_dragon_real(c.gap_o16_density, sig=6),
            n_zr90=_dragon_real(clad["Zr90"]),
            n_zr91=_dragon_real(clad["Zr91"]),
            n_zr92=_dragon_real(clad["Zr92"]),
            n_zr94=_dragon_real(clad["Zr94"]),
            n_zr96=_dragon_real(clad["Zr96"]),
            n_h1=_dragon_real(water["H1"]),
            n_o16_eau=_dragon_real(water["O16"]),
            grmin=c.grmin,
        )

    # ------------------------------------------------------------ exécution
    def _prepare_run_dir(self, run_dir: Path) -> None:
        """Prépare le répertoire de run : nettoyage, bibliothèque, modules CLE.

        DRAGON ouvre ses fichiers intermédiaires (``UOX_TBH``, ``TF_EXC``, ...)
        en création exclusive et ne les supprime qu'en terminaison normale : un
        run abandonné (``XABORT``) laisse donc des résidus qui font échouer le
        run suivant dès G2S (``unable to open file``). ``kdiop_c`` refuse de
        plus d'écraser un ``_DUMMY`` obsolète (``open error 0``). On repart
        donc d'un répertoire vierge à chaque run : tout y est supprimé sauf la
        bibliothèque (symlink), les modules d'assertion CLE et le script
        ``.x2m`` déjà rendu par ``write_inputs``.
        """
        cfg = self.config
        run_dir.mkdir(parents=True, exist_ok=True)
        template_dir = Path(cfg.template_dir or DEFAULT_TEMPLATE_DIR)
        keep = {cfg.library_file, "assertS.c2m", "assertV.c2m"}
        keep.update(tpl.name.removesuffix(".j2") for tpl in template_dir.glob("*.j2"))
        for entry in run_dir.iterdir():
            if entry.name in keep:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry)
            else:
                entry.unlink()
        # bibliothèque DRAGON : symlink (400 Mo, on ne copie pas)
        link = run_dir / cfg.library_file
        if not link.exists():  # absent ou symlink cassée
            if link.is_symlink():
                link.unlink()
            link.symlink_to(Path(cfg.draglib_dir).resolve())
        # modules d'assertion CLE, copiés depuis Dragon/data
        for name in ("assertS.c2m", "assertV.c2m"):
            src = Path(cfg.dragon_data_dir) / name
            dst = run_dir / name
            if not src.is_file():
                raise FileNotFoundError(f"module CLE introuvable : {src}")
            if not dst.exists():
                shutil.copyfile(src, dst)

    def _execute(self, run_dir: Path) -> None:
        """Lance le binaire DRAGON sur le script `.x2m` (stdin), listing sur stdout."""
        cfg = self.config
        exe = Path(cfg.executable)
        if not exe.is_file():
            raise FileNotFoundError(f"binaire DRAGON introuvable : {exe}")
        self._prepare_run_dir(run_dir)

        env = os.environ.copy()
        env["NO_STOP_MESSAGE"] = "1"  # pas de message interactif de fin
        if cfg.threads:
            env["OMP_NUM_THREADS"] = str(cfg.threads)

        script = (run_dir / "pin.x2m").read_text(encoding="utf-8")
        try:
            proc = subprocess.run(
                [str(exe)],
                cwd=run_dir,
                input=script,
                env=env,
                capture_output=True,
                text=True,
                timeout=cfg.timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"DRAGON a dépassé le timeout de {cfg.timeout_s} s"
            ) from exc

        listing = Path(run_dir) / "dragon_listing.txt"
        listing.write_text(proc.stdout, encoding="utf-8")
        (Path(run_dir) / "dragon_stderr.txt").write_text(proc.stderr, encoding="utf-8")

        if proc.returncode != 0:
            tail = "\n".join(proc.stdout.strip().splitlines()[-15:])
            raise RuntimeError(
                f"DRAGON a échoué (code {proc.returncode}), journal : {listing}\n{tail}"
            )
        if SUCCESS_MARK not in proc.stdout:
            tail = "\n".join(proc.stdout.strip().splitlines()[-15:])
            raise RuntimeError(
                f"DRAGON n'a pas terminé normalement (marqueur '{SUCCESS_MARK}' absent), "
                f"journal : {listing}\n{tail}"
            )