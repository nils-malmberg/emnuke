"""Benchmark « métamodèle multiphysique (M) » vs « chaîne mono-physiques (C) ».

Question : un seul métamodèle apprenant θ → état convergé (M) peut-il rivaliser
avec une chaîne de métamodèles mono-physiques réinsérés dans la boucle de
Picard (C) ?

Candidats :

- **M** — métamodèles multiphysiques (`MultiphysicsMetamodel`, θ → tous les
  champs convergés : 142 sur le jouet, 163 sur OpenMC, n_rings = 1 ; +20
  colonnes par anneau radial au-delà de 1) : gp/pce avec réduction
  ACP des sorties, mlp, ridge, rf, plus le modèle physique calibré
  `CalibratedPhysics` (sans entraînement, **jouet uniquement** : il reproduit
  la neutronique du jouet, pas celle d'OpenMC/DRAGON — exclu des autres jeux) ;
- **C** — un métamodèle par solveur (mêmes familles), réinsérés dans la boucle
  de Picard inchangée (`run_chain`) ; `C:pinn` remplace le solveur thermique
  par le PINN expérimental (les autres solveurs restent en ridge) ;
- **référence** — chaîne analytique (sans entraînement) : les cas de test
  proviennent du jeu, l'erreur y est donc nulle par construction ; elle sert de
  contrôle aux métriques physiques (conservation de puissance, bilan d'enthalpie).

Métriques : rel-L2 global et par champ, keff, conservation de puissance
(Σq·dz ≈ P), bilan d'enthalpie (ṁ·Δh ≈ P), itérations/stabilité de Picard (C),
coûts d'entraînement et d'inférence, courbes d'apprentissage
(`--learning-curves`), extrapolation hors de la boîte (`--extrapolation`, avec
référence recalculée par la chaîne analytique).

Exemples :

    python benchmark/run_benchmark.py --dataset runs/doe_toy.h5
    python benchmark/run_benchmark.py --only M:gp,M:mlp,C:ridge --pinn
    python benchmark/run_benchmark.py --learning-curves --extrapolation

    # jeu OpenMC : la référence d'extrapolation doit utiliser la même neutronique
    python benchmark/run_benchmark.py --dataset runs/doe_openmc.h5 \
        --n-train 48 --neutronique openmc --extrapolation --n-extrap 16

    # jeu DRAGON (déterministe, référence d'extrapolation ~10 s/point)
    python benchmark/run_benchmark.py --dataset runs/doe_dragon.h5 \
        --n-train 48 --neutronique dragon --extrapolation --n-extrap 16

Le réglage thermique du jeu (solveur, nombre d'anneaux) est relu depuis le
HDF5 (traçabilité) : référence d'extrapolation et `CalibratedPhysics`
restent cohérents avec les données entraînées.
"""
from __future__ import annotations

import os

# BLAS mono-thread AVANT tout import numpy/torch : les matrices du benchmark
# (noyaux GP ~1024×1024, MLP petits) sont trop petites pour amortir la
# synchronisation de 12 threads OpenBLAS — mesure : fit GP 4× plus rapide en
# mono-thread (4 s vs 17 s pour 40 GP). `setdefault` : surchargez via
# l'environnement si vous préférez multi-thread (grosses DOE).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "emnuke" / "src"))

from emnuke.datasets import Dataset
from emnuke.metamodels import MultiphysicsMetamodel
from emnuke.metamodels.physics import CalibratedPhysics
from emnuke.metamodels.pipeline import _factory, configure, run_chain, THERMAL_NAMES
from emnuke.operating import THETA_BOUNDS, OperatingPoint

#: candidats multiphysiques : étiquette → spécification `MultiphysicsMetamodel`
M_CANDIDATES: dict[str, dict] = {
    "gp": dict(n_components=0.995, regressor_kwargs={}),
    "pce": dict(n_components=0.995, regressor_kwargs={"degree": 3}),
    "mlp": dict(n_components=None, regressor_kwargs={}),
    "ridge": dict(n_components=None, regressor_kwargs={}),
    "rf": dict(n_components=None, regressor_kwargs={}),
}

#: candidats de la courbe d'apprentissage par défaut
LC_DEFAULT = ("M:mlp", "M:ridge", "C:ridge")

#: candidats évalués en extrapolation par défaut
EXTRAP_DEFAULT = ("M:mlp", "M:gp", "M:physique", "C:ridge")

#: candidats évalués par défaut (C:pinn est ajouté par --pinn : entraînement coûteux)
DEFAULT_CANDIDATES = (
    "M:gp", "M:pce", "M:mlp", "M:ridge", "M:rf", "M:physique",
    "C:ridge", "C:mlp", "C:gp",
)

#: candidats réservés au jeu jouet : `CalibratedPhysics` reproduit le jouet
#: (loi keff ≈ 1, forme axiale cosinus, constantes de contre-réaction du jouet)
#: et ne produit pas les grandeurs statistiques MC (keff_std,
#: linear_power_std_w_m) — non applicable aux jeux OpenMC/DRAGON
TOY_ONLY = ("M:physique",)


def _physics_kwargs(ds) -> dict:
    """Argument de `CalibratedPhysics` déduit du HDF5 (`thermal`, `n_rings`).

    Les jeux historiques (sans attribut) gardent les défauts (thermique
    analytique, n_rings = 1, k_fuel constant) : comportement inchangé.
    """
    attrs = ds.extra_attrs or {}
    thermal = attrs.get("thermal", "analytique")
    return {"n_rings": int(attrs.get("n_rings", 1)),
            "fuel_k_model": "fink" if thermal == "fv" else "const"}

#: familles mono-physiques utilisables dans la chaîne « C » (PCE exclue :
#: 40 entrées par solveur → base de 11 400 termes au degré 3)
C_FAMILIES = ("ridge", "linear", "mlp", "gp", "rf", "et", "pinn")


# --------------------------------------------------------------- utilitaires jeu
def split_cases(ds: Dataset, n_train: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Découpe aléatoire reproductible des cas en (entraînement, test)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ds.n_cases)
    return np.sort(perm[:n_train]), np.sort(perm[n_train:])


def pairs_subset(ds: Dataset, solver: str, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Paires (entrées → sorties) du solveur restreintes aux cas `idx`."""
    case_idx = ds.trajectory_case_index(solver)
    X, Y, _, _ = ds.training_pairs(solver)
    mask = np.isin(case_idx, idx)
    return X[mask], Y[mask]


def field_layout(ds: Dataset) -> list[tuple[str, int, int]]:
    """(nom, colonne de départ, largeur) de chaque champ dans `converged_matrix`."""
    layout, col = [], 0
    for name in ds.converged_names:
        width = int(np.prod(ds.converged(name).shape[1:]))
        layout.append((name, col, width))
        col += width
    return layout


def _block(mat: np.ndarray, index: dict, name: str) -> np.ndarray:
    """Sous-matrice (colonnes) d'un champ donné."""
    c0, w = index[name]
    return mat[:, c0:c0 + w]


def _to_py(obj):
    """Conversion récursive numpy → Python natif (pour json.dump)."""
    if isinstance(obj, dict):
        return {k: _to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


# -------------------------------------------------------------------- métriques
def field_metrics(Y_true: np.ndarray, Y_pred: np.ndarray, layout) -> dict:
    """Erreurs de prédiction sur la matrice des champs convergés.

    - `rel_l2_global` : norme de Frobenius relative ||Y_true − Y_pred||_F /
      ||Y_true||_F — robuste aux champs de faible norme (une erreur par ligne
      serait dominée par les cas peu energétiques) ;
    - `rel_l2_per_field` : rel-L2 par champ, puis `rel_l2_median` (médiane des
      champs finis) ;
    - `max_abs_error` : erreur absolue maximale (K, kJ/kg, … mélangés).
    """
    err = np.asarray(Y_true, dtype=float) - np.asarray(Y_pred, dtype=float)
    denom = float(np.linalg.norm(Y_true))
    index = {name: (c0, w) for name, c0, w in layout}
    per_field = {}
    for name, _c0, _w in layout:
        yt = _block(Y_true, index, name)
        yp = _block(Y_pred, index, name)
        num, den = float(np.linalg.norm(yt - yp)), float(np.linalg.norm(yt))
        per_field[name] = num / den if den > 0 else float("nan")
    finite = [v for v in per_field.values() if np.isfinite(v)]
    return {
        "rel_l2_global": float(np.linalg.norm(err) / denom) if denom > 0 else float("nan"),
        "rel_l2_per_field": per_field,
        "rel_l2_median": float(np.median(finite)) if finite else float("nan"),
        "max_abs_error": float(np.max(np.abs(err))),
    }


def keff_error(Y_true: np.ndarray, Y_pred: np.ndarray, index: dict) -> float:
    """Erreur relative moyenne sur keff (champ scalaire)."""
    c0, w = index["keff"]
    yt, yp = Y_true[:, c0:c0 + w], Y_pred[:, c0:c0 + w]
    return float(np.mean(np.abs(yp - yt) / np.abs(yt)))


def power_conservation(theta: np.ndarray, Y_pred: np.ndarray, index: dict, dz: float) -> np.ndarray:
    """Erreur relative de Σ q·dz ≈ P pour chaque cas (bilan de puissance)."""
    q = _block(Y_pred, index, "linear_power_w_m")
    p_calc = q.sum(axis=1) * dz
    return np.abs(p_calc - theta[:, 0]) / theta[:, 0]


def enthalpy_balance(theta: np.ndarray, Y_pred: np.ndarray, index: dict,
                     pressure_mpa: float = 15.5) -> np.ndarray:
    """Erreur relative de ṁ·(h_out − h_in) ≈ P (h_in issue d'IAPWS-97)."""
    from iapws import IAPWS97

    h_out = _block(Y_pred, index, "enthalpy_outlet_kj_kg")[:, 0]
    h_in = np.array([float(IAPWS97(P=pressure_mpa, T=float(t)).h) for t in theta[:, 2]])
    p_calc = theta[:, 1] * (h_out - h_in) * 1e3
    return np.abs(p_calc - theta[:, 0]) / theta[:, 0]


def picard_metrics(results: list) -> dict:
    """Statistiques de convergence de la boucle de Picard sur les cas de test."""
    flags = np.array([bool(r.converged) for r in results])
    iters = np.array([int(r.iterations) for r in results])
    return {
        "picard_converged_fraction": float(flags.mean()),
        "picard_iterations_mean": float(iters.mean()),
        "picard_iterations_max": int(iters.max()),
    }


def state_row(state: dict, layout) -> np.ndarray:
    """État de Picard {champ → scalaire/tableau} → ligne de la matrice converge."""
    total = sum(w for _, _, w in layout)
    row = np.zeros(total)
    for name, c0, w in layout:
        row[c0:c0 + w] = np.asarray(state[name], dtype=float).ravel()
    return row


def summarize(Y_true: np.ndarray, Y_pred: np.ndarray, theta_eval: np.ndarray,
              index: dict, dz: float, layout) -> dict:
    """Bloc complet de métriques (champs + keff + bilans physiques)."""
    out = field_metrics(Y_true, Y_pred, layout)
    out["keff_rel_error"] = keff_error(Y_true, Y_pred, index)
    pw = power_conservation(theta_eval, Y_pred, index, dz)
    out["power_conservation_max_rel"] = float(np.max(pw))
    out["power_conservation_mean_rel"] = float(np.mean(pw))
    hb = enthalpy_balance(theta_eval, Y_pred, index)
    out["enthalpy_balance_max_rel"] = float(np.max(hb))
    out["enthalpy_balance_mean_rel"] = float(np.mean(hb))
    return out


# ------------------------------------------------------------------ évaluateurs
def fit_predict_multiphysics(ds, base: str, spec: dict, theta_fit, Y_fit, theta_eval):
    """Entraîne un métamodèle multiphysique et prédit sur `theta_eval`.

    Retourne (Y_pred, secondes d'entraînement, secondes d'inférence, variance
    expliquée par l'ACP ou None).
    """
    mm = MultiphysicsMetamodel.from_dataset(
        ds, base=base, n_components=spec.get("n_components"),
        regressor_kwargs=spec.get("regressor_kwargs"),
    )
    t0 = time.perf_counter()
    mm.fit(theta_fit, Y_fit)
    train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    Y_pred = mm.predict(theta_eval)
    return Y_pred, train_s, time.perf_counter() - t0, mm.explained_variance


def fit_predict_chain(ds, family: str, theta_fit, theta_eval, max_pairs: int | None = None):
    """Entraîne une chaîne mono-physique (même famille pour tous les solveurs)
    et l'insère dans la boucle de Picard sur `theta_eval`.

    `family == "pinn"` : le PINN remplace le solveur thermique, les autres
    solveurs restent en ridge. `max_pairs` : sous-échantillonnage des paires
    d'entraînement par solveur (GP : coût O(n³) en nombre de paires).

    Retourne (liste des CoupledResult, secondes d'entraînement, secondes
    d'inférence).
    """
    models: dict = {}
    t0 = time.perf_counter()
    for solver in ds.solver_names:
        kind = family
        if family == "pinn":
            kind = "pinn" if solver in THERMAL_NAMES else "ridge"
        mm = _factory(kind)
        configure(mm, ds, solver)
        X, Y = pairs_subset(ds, solver, theta_fit)
        if max_pairs is not None and X.shape[0] > max_pairs:
            sel = np.random.default_rng(0).choice(X.shape[0], max_pairs, replace=False)
            X, Y = X[sel], Y[sel]
        mm.fit(X, Y)
        models[solver] = mm
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    results = [run_chain(models, OperatingPoint.from_vector(t)) for t in theta_eval]
    return results, train_s, time.perf_counter() - t0


def evaluate(label: str, ds, M_all: np.ndarray, theta_fit, theta_eval,
             index: dict, dz: float, layout) -> dict:
    """Évalue un candidat étiqueté (`M:gp`, `C:ridge`, `M:physique`, `reference`).

    `theta_fit` : cas d'entraînement (peut être un sous-ensemble pour les
    courbes d'apprentissage) ; `theta_eval` : cas de test. Retourne un diction
    d'entrées/métriques sérialisable en JSON.
    """
    Y_true = M_all[theta_eval]
    entry: dict = {"label": label}

    if label == "reference":
        # chaîne analytique déterministe : l'état stocké EST la référence
        Y_pred = Y_true
        entry.update(kind="reference (état stocké)", train_seconds=0.0,
                     infer_seconds_per_case=0.0)
    else:
        kind, fam = label.split(":")
        if kind == "M":
            if fam == "physique":
                t0 = time.perf_counter()
                phys = CalibratedPhysics(**_physics_kwargs(ds))
                calib_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                Y_pred = phys.predict(ds.theta[theta_eval])
                infer_s = time.perf_counter() - t0
                entry.update(kind="physique calibré (sans entraînement)",
                             train_seconds=0.0, calibration_seconds=calib_s,
                             infer_seconds_per_case=infer_s / len(theta_eval))
            else:
                spec = M_CANDIDATES[fam]
                Y_pred, train_s, infer_s, ev = fit_predict_multiphysics(
                    ds, fam, spec, ds.theta[theta_fit], M_all[theta_fit],
                    ds.theta[theta_eval])
                entry.update(kind="multiphysique", train_seconds=train_s,
                             infer_seconds_per_case=infer_s / len(theta_eval),
                             explained_variance=ev)
        elif kind == "C":
            max_pairs = 1024 if fam == "gp" else None  # GP : O(n³) par sortie
            results, train_s, infer_s = fit_predict_chain(
                ds, fam, theta_fit, ds.theta[theta_eval], max_pairs=max_pairs)
            Y_pred = np.array([state_row(r.state, layout) for r in results])
            entry.update(kind="chaîne mono-physiques", train_seconds=train_s,
                         infer_seconds_per_case=infer_s / len(theta_eval),
                         **picard_metrics(results))
        else:
            raise ValueError(f"étiquette inconnue : {label!r}")

    if Y_pred.shape[1] != Y_true.shape[1]:
        raise ValueError(
            f"{label} : prédiction de largeur {Y_pred.shape[1]}, le jeu en "
            f"attend {Y_true.shape[1]} (candidat non applicable à la "
            f"neutronique {ds.neutronique!r})")
    entry.update(summarize(Y_true, Y_pred, ds.theta[theta_eval], index, dz, layout))
    return entry


# ------------------------------------------------- courbes d'apprentissage
LC_SIZES = (64, 128, 256, 400)


def learning_curves(ds, M_all, theta_tr, theta_te, index, dz, layout,
                    candidates) -> dict:
    """rel-L2 en fonction de la taille de l'échantillon d'entraînement.

    Pour chaque candidat et chaque taille, sous-échantillonnage aléatoire des
    cas d'entraînement (graine fixe), évaluation sur le même jeu de test.
    """
    curves: dict[str, list] = {}
    for label in candidates:
        rows = []
        for n in LC_SIZES:
            if n > len(theta_tr):
                continue
            sub = np.sort(np.random.default_rng(0).choice(theta_tr, n, replace=False))
            entry = evaluate(label, ds, M_all, sub, theta_te, index, dz, layout)
            rows.append({
                "n_train": n,
                "rel_l2_global": entry["rel_l2_global"],
                "rel_l2_median": entry["rel_l2_median"],
                "train_seconds": entry["train_seconds"],
            })
        curves[label] = rows
        resume = ", ".join(f"n={r['n_train']} : {r['rel_l2_global']:.2e}" for r in rows)
        print(f"  courbe {label:<10} : {resume}", flush=True)
    return curves


# ---------------------------------------------------------------- extrapolation
def extrapolation_points(n: int, seed: int) -> np.ndarray:
    """n points θ hors de la boîte : chaque borne élargie de 50 % de l'étendue."""
    rng = np.random.default_rng(seed)
    bounds = np.array(THETA_BOUNDS, dtype=float)  # (4, 2) : une paire par paramètre
    lo, hi = bounds[:, 0], bounds[:, 1]
    span = hi - lo
    return rng.uniform(lo - 0.5 * span, hi + 0.5 * span, size=(n, 4))


def _run_ref_case(job: tuple) -> dict | None:
    """Un point de référence (niveau module, pour le parallélisme).

    `job` = (i, θ, neutronique, work_dir, openmc_kwargs, thermal, n_rings,
    dragon_kwargs). Retourne le cas, ou None si le point est diphasique
    (garde-fou du solveur de canal).
    """
    from emnuke.datasets import run_case

    i, t, neutronique, work_dir, openmc_kwargs, thermal, n_rings, \
        dragon_kwargs = job
    wd = None
    if neutronique in ("openmc", "dragon"):
        wd = str(Path(work_dir) / f"extrap_{i:06d}")
    try:
        return run_case(OperatingPoint.from_vector(t), neutronique=neutronique,
                        work_dir=wd, openmc_kwargs=openmc_kwargs,
                        dragon_kwargs=dragon_kwargs, thermal=thermal,
                        n_rings=n_rings)
    except ValueError as exc:
        if "diphasique" in str(exc):
            return None
        raise


def analytical_reference(theta_points: np.ndarray, layout,
                         neutronique: str = "toy", work_dir: str | None = None,
                         workers: int = 1, openmc_kwargs: dict | None = None,
                         dragon_kwargs: dict | None = None,
                         thermal: str = "analytique", n_rings: int = 1):
    """Référence sur des points arbitraires (chaîne sans entraînement).

    `neutronique` : "toy" (instantané, gratuit), "openmc" (référence coûteuse ;
    `work_dir` obligatoire, un sous-dossier par appel OpenMC) ou "dragon"
    (déterministe, ~10 s/point, idem work_dir). `workers` > 1 parallélise les
    points (OpenMC/DRAGON : chaque point est indépendant). `thermal`/`n_rings`
    doivent correspondre au jeu de données (traçabilité HDF5).

    Les points non physiques (régime diphasique, refusé par le solveur de canal)
    sont comptés et exclus : la référence n'existe que sur le domaine valide.
    Les cas non convergés (plafond `max_iter`) sont inclus tels quels mais
    comptés et signalés (état tronqué). Retourne
    (θ_valides, Y_valides, n_diphasiques_exclus, n_nonconvergés).
    """
    jobs = [(i, t, neutronique, work_dir, openmc_kwargs or {}, thermal, n_rings,
             dragon_kwargs or {})
            for i, t in enumerate(theta_points)]
    if workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as ex:
            cases = list(ex.map(_run_ref_case, jobs))
    else:
        cases = [_run_ref_case(j) for j in jobs]

    valid, rows, excluded, nonconv = [], [], 0, 0
    for t, case in zip(theta_points, cases):
        if case is None:
            excluded += 1
            continue
        if not case["converged_flag"]:
            nonconv += 1
        valid.append(t)
        rows.append(state_row(case["converged"], layout))
    if nonconv:
        print(f"  avertissement : {nonconv}/{len(valid)} cas de référence non "
              f"convergés (plafond max_iter) — état tronqué inclus", flush=True)
    return np.array(valid), np.array(rows), excluded, nonconv


def extrapolation(ds, M_all, theta_tr, layout, candidates, n_points, seed,
                  neutronique: str = "toy", work_dir: str | None = None,
                  workers: int = 1, openmc_kwargs: dict | None = None,
                  dragon_kwargs: dict | None = None,
                  thermal: str = "analytique", n_rings: int = 1) -> dict:
    """Compare les candidats à la chaîne de référence hors de la boîte θ."""
    pts = extrapolation_points(n_points, seed)
    theta_ref, Y_ref, excluded, nonconv = analytical_reference(
        pts, layout, neutronique=neutronique, work_dir=work_dir,
        workers=workers, openmc_kwargs=openmc_kwargs,
        dragon_kwargs=dragon_kwargs, thermal=thermal, n_rings=n_rings)
    out: dict = {
        "n_points": int(len(pts)),
        "excluded_two_phase": int(excluded),
        "nonconverged": int(nonconv),
        "candidates": {},
    }
    note = f", {nonconv} non convergés inclus" if nonconv else ""
    print(f"  extrapolation : {len(theta_ref)}/{len(pts)} points valides "
          f"({excluded} diphasiques exclus{note})", flush=True)
    for label in candidates:
        kind, fam = label.split(":")
        if label == "M:physique":
            Y_pred = CalibratedPhysics(**_physics_kwargs(ds)).predict(theta_ref)
        elif kind == "M":
            spec = M_CANDIDATES[fam]
            Y_pred, _, _, _ = fit_predict_multiphysics(
                ds, fam, spec, ds.theta[theta_tr], M_all[theta_tr], theta_ref)
        elif kind == "C":
            max_pairs = 1024 if fam == "gp" else None
            results, _, _ = fit_predict_chain(ds, fam, theta_tr, theta_ref,
                                              max_pairs=max_pairs)
            Y_pred = np.array([state_row(r.state, layout) for r in results])
        else:
            raise ValueError(f"candidat non supporté en extrapolation : {label!r}")
        m = field_metrics(Y_ref, Y_pred, layout)
        out["candidates"][label] = {
            "rel_l2_global": m["rel_l2_global"],
            "rel_l2_median": m["rel_l2_median"],
            "max_abs_error": m["max_abs_error"],
        }
        print(f"  {label:<12} : rel-L2 = {m['rel_l2_global']:.3e}", flush=True)
    return out


# -------------------------------------------------------------------------- main
def _parse_labels(only: str | None, with_pinn: bool) -> list[str]:
    """Étiquettes évaluées : --only, ou la liste par défaut (+ C:pinn)."""
    if only:
        return [s.strip() for s in only.split(",") if s.strip()]
    labels = list(DEFAULT_CANDIDATES)
    if with_pinn and "C:pinn" not in labels:
        labels.append("C:pinn")
    return labels


def _drop_toy_only(labels: list[str], neutronique: str) -> tuple[list[str], list[str]]:
    """Sépare (conservés, exclus) les candidats réservés au jouet.

    `M:physique` (CalibratedPhysics) reproduit la neutronique du jouet ; sur un
    jeu OpenMC il ne peut pas produire les 163 colonnes attendues (grandeurs
    statistiques MC absentes) et n'aurait pas de sens physique.
    """
    kept = [l for l in labels if l not in TOY_ONLY or neutronique == "toy"]
    dropped = [l for l in labels if l not in kept]
    return kept, dropped


def _print_table(results: dict) -> None:
    header = (f"{'label':<12} {'rel-L2 global':>14} {'médiane':>10} {'keff':>10} "
              f"{'Picard conv.':>13} {'entraîn. (s)':>13} {'infér. (ms/cas)':>16}")
    print(header)
    print("-" * len(header))
    for r in results.values():
        pic = r.get("picard_converged_fraction")
        pic_s = f"{pic:.2f}" if pic is not None else "—"
        print(f"{r['label']:<12} {r['rel_l2_global']:>14.3e} "
              f"{r['rel_l2_median']:>10.2e} {r['keff_rel_error']:>10.2e} "
              f"{pic_s:>13} {r['train_seconds']:>13.1f} "
              f"{1e3 * r['infer_seconds_per_case']:>16.2f}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=Path("runs/doe_toy.h5"))
    ap.add_argument("--out", type=Path, default=Path("runs/benchmark_toy.json"))
    ap.add_argument("--n-train", type=int, default=400, help="nombre de cas d'entraînement")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default=None,
                    help="étiquettes séparées par des virgules (ex. M:gp,C:ridge)")
    ap.add_argument("--pinn", action="store_true",
                    help="ajoute C:pinn (PINN thermique, entraînement coûteux)")
    ap.add_argument("--learning-curves", action="store_true",
                    help=f"tailles {LC_SIZES} sur {LC_DEFAULT} (ou --only)")
    ap.add_argument("--extrapolation", action="store_true",
                    help="évaluation hors de la boîte θ (référence recalculée)")
    ap.add_argument("--n-extrap", type=int, default=32, help="points d'extrapolation")
    ap.add_argument("--neutronique", choices=["toy", "openmc", "dragon"],
                    default="toy",
                    help="neutronique de la référence d'extrapolation "
                         "(doit correspondre au jeu de données)")
    ap.add_argument("--extrap-workers", type=int, default=1,
                    help="workers pour la référence d'extrapolation "
                         "(OpenMC : les points sont indépendants, paralléliser)")
    args = ap.parse_args(argv)

    ds = Dataset(args.dataset)
    # traçabilité HDF5 du jeu : réglages thermiques/neutroniques utilisés à la
    # génération — la référence d'extrapolation et CalibratedPhysics doivent
    # rester cohérents avec les données entraînées (défauts : jeux historiques)
    attrs = ds.extra_attrs or {}
    thermal = attrs.get("thermal", "analytique")
    n_rings = int(attrs.get("n_rings", 1))
    theta_tr, theta_te = split_cases(ds, args.n_train, args.seed)
    M_all, _ = ds.converged_matrix()
    layout = field_layout(ds)
    index = {name: (c0, w) for name, c0, w in layout}
    dz = OperatingPoint().height_m / OperatingPoint().n_nodes

    labels, dropped = _drop_toy_only(
        ["reference"] + _parse_labels(args.only, args.pinn), ds.neutronique)
    if dropped:
        print(f"  {', '.join(dropped)} exclu(s) : modèle physique calibré "
              f"réservé au jouet (neutronique {ds.neutronique!r})", flush=True)
    print(f"jeu : {args.dataset} ({ds.n_cases} cas) — "
          f"entraînement {len(theta_tr)} / test {len(theta_te)} (graine {args.seed})")
    print(f"candidats : {', '.join(labels)}\n", flush=True)

    results: dict[str, dict] = {}
    for label in labels:
        t0 = time.perf_counter()
        results[label] = evaluate(label, ds, M_all, theta_tr, theta_te, index, dz, layout)
        r = results[label]
        print(f"  {label:<12} rel-L2 = {r['rel_l2_global']:.3e} "
              f"(médiane {r['rel_l2_median']:.2e}) [{time.perf_counter() - t0:.0f} s]",
              flush=True)

    print()
    _print_table(results)

    payload: dict = {
        "meta": {
            "dataset": str(args.dataset),
            "n_cases": int(ds.n_cases),
            "n_train": int(len(theta_tr)),
            "n_test": int(len(theta_te)),
            "seed": int(args.seed),
            "neutronique": args.neutronique,
            "thermal": thermal,
            "n_rings": n_rings,
            "dz_m": float(dz),
            "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "results": results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)

    def _dump():
        args.out.write_text(
            json.dumps(_to_py(payload), indent=2, ensure_ascii=False),
            encoding="utf-8")

    # sauvegarde intermédiaire : les candidats sont conservés même si la suite
    # (courbes, extrapolation Monte Carlo longue) échoue ensuite
    _dump()

    if args.learning_curves:
        lc = ([s.strip() for s in args.only.split(",")] if args.only
              else list(LC_DEFAULT))
        lc = [s for s in lc if s not in ("reference", "M:physique")]
        print("\ncourbes d'apprentissage :", flush=True)
        payload["learning_curves"] = learning_curves(
            ds, M_all, theta_tr, theta_te, index, dz, layout, lc)
        _dump()

    if args.extrapolation:
        ex = ([s.strip() for s in args.only.split(",")] if args.only
              else list(EXTRAP_DEFAULT))
        ex = [s for s in ex if s != "reference"]
        ex, ex_dropped = _drop_toy_only(ex, ds.neutronique)
        if ex_dropped:
            print(f"  {', '.join(ex_dropped)} exclu(s) en extrapolation : "
                  f"modèle physique calibré réservé au jouet", flush=True)
        wd = None
        if args.neutronique in ("openmc", "dragon"):
            wd = str(args.dataset.with_suffix("") / "extrap_runs")
        # réutilise les réglages du jeu (traçabilité HDF5), sinon défauts
        openmc_kwargs = attrs.get("openmc_kwargs")
        if args.neutronique == "openmc" and not openmc_kwargs:
            print("  attention : réglages Monte Carlo inconnus pour ce jeu ; "
                  "défauts OpenMC utilisés (référence lente)", flush=True)
        print("\nextrapolation hors boîte :", flush=True)
        payload["extrapolation"] = extrapolation(
            ds, M_all, theta_tr, layout, ex, args.n_extrap, args.seed,
            neutronique=args.neutronique, work_dir=wd,
            workers=args.extrap_workers, openmc_kwargs=openmc_kwargs,
            dragon_kwargs=attrs.get("dragon_kwargs"),
            thermal=thermal, n_rings=n_rings)
        _dump()

    print(f"\nrésultats écrits dans {args.out}")


if __name__ == "__main__":
    main()
