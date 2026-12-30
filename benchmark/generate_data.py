"""Génération du jeu de données couplé de référence sur l'étude paramétrique.

Pour chaque θ du plan d'expériences, exécute la boucle couplée complète
(canal → thermique → neutronique), enregistre les paires (entrées → sorties)
de chaque solveur à chaque itération de Picard, et l'état convergé final.
Tout est écrit dans un fichier HDF5 (voir `emnuke.datasets.store`).

Exemples :

    python benchmark/generate_data.py --neutronique toy --n-cases 512 \
        --out runs/doe_toy.h5 --workers 8

    python benchmark/generate_data.py --neutronique openmc --n-cases 64 \
        --out runs/doe_openmc.h5 --workers 6 --threads 2 \
        --particles 6000 --batches 160 --inactive 60

La statistique OpenMC par défaut (10 000 × 250) est coûteuse (~90 s/appel sur
12 cœurs) ; les valeurs ci-dessus divisent le coût par ~4 pour un keff à
~10 pcm — compromis acceptable pour une première campagne DOE.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "emnuke" / "src"))

from emnuke.datasets import CaseStore, run_case, sample_theta
from emnuke.operating import OperatingPoint


def _run_one(job: tuple) -> dict:
    """Un cas complet (fonction de niveau module pour le parallélisme).

    `job` = (idx, θ, neutronique, work_dir, openmc_kwargs).
    """
    idx, theta_vec, neutronique, work_dir, openmc_kwargs = job
    theta = OperatingPoint.from_vector(theta_vec)
    wd = None
    if neutronique == "openmc":
        wd = str(Path(work_dir) / f"case_{idx:06d}")
    return run_case(theta, neutronique=neutronique, work_dir=wd,
                    openmc_kwargs=openmc_kwargs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-cases", type=int, default=512)
    ap.add_argument("--neutronique", choices=["toy", "openmc"], default="toy")
    ap.add_argument("--method", choices=["latin", "sobol"], default="latin")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("runs/doe.h5"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--resume", action="store_true",
                    help="reprend un fichier existant (les cas déjà présents sont ignorés)")
    # --- statistique Monte Carlo (neutronique openmc uniquement)
    ap.add_argument("--particles", type=int, default=None,
                    help="particules par batch OpenMC (défaut : 10 000)")
    ap.add_argument("--batches", type=int, default=None,
                    help="batches OpenMC (défaut : 250)")
    ap.add_argument("--inactive", type=int, default=None,
                    help="batches inactives OpenMC (défaut : 100)")
    ap.add_argument("--threads", type=int, default=None,
                    help="threads OpenMP par appel OpenMC (défaut : tout le nœud)")
    args = ap.parse_args()

    openmc_kwargs: dict = {}
    for key in ("particles", "batches", "inactive", "threads"):
        val = getattr(args, key)
        if val is not None:
            openmc_kwargs[key] = val

    thetas = sample_theta(args.n_cases, method=args.method, seed=args.seed)

    # traçabilité : les réglages OpenMC utilisés sont écrits dans le HDF5,
    # pour que le benchmark puisse les réutiliser (référence d'extrapolation)
    extra_attrs = {"openmc_kwargs": openmc_kwargs} if openmc_kwargs else None
    start_done = 0
    store = CaseStore(theta_names=("power_w", "mdot_kg_s", "t_inlet_k", "enrichment_pct"),
                      neutronique=args.neutronique, extra_attrs=extra_attrs)
    if args.resume and args.out.exists():
        from emnuke.datasets import Dataset

        old = Dataset(args.out)
        start_done = old.n_cases
        # on recharge les cas existants dans le store
        for i in range(start_done):
            store.cases.append(_case_from_dataset(old, i))
        print(f"reprise : {start_done} cas déjà présents, {args.n_cases - start_done} à venir")

    work_dir = args.out.with_suffix("")  # runs/doe_toy/case_000001/...
    jobs = [(i, thetas[i], args.neutronique, str(work_dir), openmc_kwargs)
            for i in range(start_done, args.n_cases)]

    t0 = time.time()
    failures: list[tuple[int, str]] = []  # un cas en exception n'interrompt pas le run
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(_run_one, j): j[0] for j in jobs}
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    store.cases.append(fut.result())
                except Exception as exc:  # noqa: BLE001
                    failures.append((idx, f"{type(exc).__name__}: {exc}"))
                    print(f"  cas {idx:06d} en exception : {exc}",
                          file=sys.stderr, flush=True)
                done = len(store)
                # point de contrôle fréquent : un cas OpenMC coûte ~7 min,
                # on ne doit pas tout perdre si le run est interrompu
                if done % 8 == 0 or done == args.n_cases:
                    print(f"  {done}/{args.n_cases} cas "
                          f"({time.time() - t0:.0f} s)", flush=True)
                    store.save(args.out)
    else:
        for j in jobs:
            try:
                store.cases.append(_run_one(j))
            except Exception as exc:  # noqa: BLE001
                failures.append((j[0], f"{type(exc).__name__}: {exc}"))
                print(f"  cas {j[0]:06d} en exception : {exc}",
                      file=sys.stderr, flush=True)
            if len(store) % 32 == 0:
                print(f"  {len(store)}/{args.n_cases} cas "
                      f"({time.time() - t0:.0f} s)", flush=True)
    store.save(args.out)

    if not store.cases:
        print("aucun cas n'a pu être calculé", file=sys.stderr)
        sys.exit(1)

    flags = np.array([c["converged_flag"] for c in store.cases])
    iters = np.array([c["iterations"] for c in store.cases])
    print(f"\n{len(store)} cas écrits dans {args.out}")
    print(f"convergés : {flags.sum()}/{len(flags)}  "
          f"(itérations : min {iters.min()}, médiane {int(np.median(iters))}, max {iters.max()})")
    if not flags.all():
        print("ATTENTION : certains cas n'ont pas convergé — vérifier les résidus",
              file=sys.stderr)

    if failures:
        print(f"\n{len(failures)} cas en exception — le fichier est sauvegardé ; "
              f"relancer avec --resume pour ne calculer que les manquants :",
              file=sys.stderr)
        for idx, msg in failures:
            print(f"  cas {idx:06d} : {msg}", file=sys.stderr)
        sys.exit(1)


def _case_from_dataset(ds, i: int) -> dict:
    """Reconstruit un cas (dict) depuis un Dataset existant (pour --resume)."""
    from emnuke.datasets import Dataset  # noqa: F401

    converged = {name: ds.converged(name)[i] for name in ds.converged_names}
    trajectories = {}
    for sname in ds.solver_names:
        offsets = ds._traj[sname]["offsets"]
        n = offsets[i + 1] - offsets[i]
        calls = []
        for k in range(n):
            sl = slice(offsets[i] + k, offsets[i] + k + 1)
            calls.append(
                {
                    "inputs": {f: ds.trajectory(sname, "in", f)[sl][0]
                               for f in sorted(ds._traj[sname]["in"])},
                    "outputs": {f: ds.trajectory(sname, "out", f)[sl][0]
                                for f in sorted(ds._traj[sname]["out"])},
                }
            )
        trajectories[sname] = calls
    residuals = ds.residuals(i)
    return {
        "theta": ds.theta[i],
        "converged": converged,
        "converged_flag": bool(ds.converged_flag[i]),
        "iterations": int(ds.iterations[i]),
        "residuals": [float(r) for r in residuals],
        "n_samples": int(ds.n_samples[i]),
        "standard_error": None if np.isnan(ds.standard_error[i]) else float(ds.standard_error[i]),
        "trajectories": trajectories,
    }


if __name__ == "__main__":
    main()
