"""Génération du jeu de données couplé de référence sur l'étude paramétrique.

Pour chaque θ du plan d'expériences, exécute la boucle couplée complète
(canal → thermique → neutronique), enregistre les paires (entrées → sorties)
de chaque solveur à chaque itération de Picard, et l'état convergé final.
Tout est écrit dans un fichier HDF5 (voir `emnuke.datasets.store`).

Exemples :

    python benchmark/generate_data.py --neutronique toy --n-cases 512 \
        --out runs/doe_toy_fv4.h5 --workers 8 --thermal fv --n-rings 4

    python benchmark/generate_data.py --neutronique openmc --n-cases 64 \
        --out runs/doe_openmc_fv4.h5 --workers 6 --threads 2 \
        --particles 6000 --batches 160 --inactive 60 \
        --thermal fv --n-rings 4

    python benchmark/generate_data.py --neutronique dragon --n-cases 64 \
        --out runs/doe_dragon.h5 --workers 6 --dragon-threads 2 \
        --thermal fv --n-rings 4

La statistique OpenMC par défaut (10 000 × 250) est coûteuse (~90 s/appel sur
12 cœurs) ; les valeurs ci-dessus divisent le coût par ~4 pour un keff à
~10 pcm — compromis acceptable pour une première campagne DOE. Un cas couplé
OpenMC fv/4 anneaux (~16 itérations de Picard) coûte ~1 h : le run complet de
64 cas tient donc dans la journée et doit être lancé en arrière-plan.

Le réglage thermique (`--thermal`, `--n-rings`) est consigné dans le HDF5
(traçabilité) : le benchmark le relit pour rester cohérent (référence
d'extrapolation, modèle physique calibré).

Chaque cas terminé est immédiatement sauvegardé (écriture atomique) et porte
son indice DOE (`meta/case_index`) : un run interrompu (timeout, SIGTERM...)
se reprend avec `--resume`, qui ne recalcule que les indices manquants.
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

    `job` = (idx, θ, neutronique, work_dir, openmc_kwargs, thermal, n_rings,
    dragon_kwargs).

    Le cas retourné porte son indice DOE sous la clé `index` (indépendant de
    l'ordre de complétion) : c'est ce qui rend `--resume` correct même si les
    cas se terminent dans le désordre.
    """
    idx, theta_vec, neutronique, work_dir, openmc_kwargs, thermal, n_rings, \
        dragon_kwargs = job
    theta = OperatingPoint.from_vector(theta_vec)
    wd = None
    if neutronique in ("openmc", "dragon"):
        wd = str(Path(work_dir) / f"case_{idx:06d}")
    case = run_case(theta, neutronique=neutronique, work_dir=wd,
                    openmc_kwargs=openmc_kwargs, dragon_kwargs=dragon_kwargs,
                    thermal=thermal, n_rings=n_rings)
    case["index"] = idx
    return case


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-cases", type=int, default=512)
    ap.add_argument("--neutronique", choices=["toy", "openmc", "dragon"],
                    default="toy")
    ap.add_argument("--thermal", choices=["analytique", "fv"],
                    default="analytique",
                    help="solveur thermique du couplage (consigné dans le HDF5)")
    ap.add_argument("--n-rings", type=int, default=1,
                    help="anneaux radiaux de combustible (champ ring_temperatures)")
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
    ap.add_argument("--dragon-threads", type=int, default=None,
                    help="threads OpenMP par appel DRAGON (neutronique dragon ; "
                         "à réduire quand --workers parallélise les cas)")
    args = ap.parse_args()

    openmc_kwargs: dict = {}
    for key in ("particles", "batches", "inactive", "threads"):
        val = getattr(args, key)
        if val is not None:
            openmc_kwargs[key] = val
    dragon_kwargs: dict = {}
    if args.dragon_threads is not None:
        dragon_kwargs["threads"] = args.dragon_threads

    thetas = sample_theta(args.n_cases, method=args.method, seed=args.seed)

    # traçabilité : réglages utilisés écrits dans le HDF5, pour que le benchmark
    # puisse les réutiliser (référence d'extrapolation, modèle physique calibré)
    extra_attrs: dict = {"thermal": args.thermal, "n_rings": args.n_rings}
    if openmc_kwargs:
        extra_attrs["openmc_kwargs"] = openmc_kwargs
    if dragon_kwargs:
        extra_attrs["dragon_kwargs"] = dragon_kwargs
    store = CaseStore(theta_names=("power_w", "mdot_kg_s", "t_inlet_k", "enrichment_pct"),
                      neutronique=args.neutronique, extra_attrs=extra_attrs)
    todo = list(range(args.n_cases))  # indices DOE à calculer (mis à jour par --resume)
    if args.resume and args.out.exists():
        from emnuke.datasets import Dataset

        old = Dataset(args.out)
        # la reprise n'a de sens que si la configuration thermique/neutronique
        # est identique à celle du fichier existant
        old_attrs = old.extra_attrs or {}
        if (old_attrs.get("thermal", "analytique") != args.thermal
                or int(old_attrs.get("n_rings", 1)) != args.n_rings
                or old.neutronique != args.neutronique):
            sys.exit(
                "incohérence --resume : le fichier existant a été généré avec "
                f"neutronique={old.neutronique!r}, thermal="
                f"{old_attrs.get('thermal', 'analytique')!r}, n_rings="
                f"{old_attrs.get('n_rings', 1)} ; demandé : "
                f"{args.neutronique!r}, {args.thermal!r}, {args.n_rings}")
        if old.n_cases > args.n_cases:
            sys.exit("incohérence --resume : le fichier existant contient "
                     f"{old.n_cases} cas, --n-cases {args.n_cases} demandé")
        # les cas sont stockés dans l'ordre de complétion, pas l'ordre du plan :
        # on repère les indices déjà calculés via meta/case_index. Un fichier
        # historique sans index est supposé contenir les cas 0..n-1 dans l'ordre.
        if old.case_index is not None:
            done = {int(i) for i in old.case_index}
            # garde-fou : le plan régénéré (même méthode et graine) doit
            # correspondre aux θ déjà enregistrés. Attention : les cas sont
            # stockés dans l'ordre de complétion — on compare la position p
            # dans le fichier à l'indice DOE old.case_index[p] du plan.
            for p in range(old.n_cases):
                i = int(old.case_index[p])
                if not np.array_equal(old.theta[p], thetas[i]):
                    sys.exit("incohérence --resume : θ du plan différent de celui "
                             "du fichier (--method ou --seed changés ?)")
        else:
            done = set(range(old.n_cases))
        # on recharge les cas existants dans le store
        for i in range(old.n_cases):
            store.cases.append(_case_from_dataset(old, i))
        todo = [i for i in range(args.n_cases) if i not in done]
        print(f"reprise : {len(done)} cas déjà présents, {len(todo)} à venir")

    work_dir = args.out.with_suffix("")  # runs/doe_toy/case_000001/...
    jobs = [(i, thetas[i], args.neutronique, str(work_dir), openmc_kwargs,
             args.thermal, args.n_rings, dragon_kwargs)
            for i in todo]

    t0 = time.time()
    failures: list[tuple[int, str]] = []  # un cas en exception n'interrompt pas le run
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {ex.submit(_run_one, j): j[0] for j in jobs}
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    case = fut.result()
                except Exception as exc:  # noqa: BLE001
                    failures.append((idx, f"{type(exc).__name__}: {exc}"))
                    print(f"  cas {idx:06d} en exception : {exc}",
                          file=sys.stderr, flush=True)
                    continue
                store.cases.append(case)
                # point de contrôle après CHAQUE cas : un cas OpenMC fv/4
                # anneaux coûte ~1 h, on ne doit rien perdre si le run est
                # interrompu (SIGTERM/timeout). L'écriture est atomique et le
                # fichier reste petit (quelques Mo) : coût négligeable.
                store.save(args.out)
                print(f"  {len(store)}/{args.n_cases} cas "
                      f"(indice {idx:06d}, {time.time() - t0:.0f} s)",
                      flush=True)
    else:
        for j in jobs:
            try:
                case = _run_one(j)
            except Exception as exc:  # noqa: BLE001
                failures.append((j[0], f"{type(exc).__name__}: {exc}"))
                print(f"  cas {j[0]:06d} en exception : {exc}",
                      file=sys.stderr, flush=True)
                continue
            store.cases.append(case)
            store.save(args.out)  # point de contrôle atomique après chaque cas
            if len(store) % 32 == 0:
                print(f"  {len(store)}/{args.n_cases} cas "
                      f"({time.time() - t0:.0f} s)", flush=True)
    if not store.cases:
        print("aucun cas n'a pu être calculé", file=sys.stderr)
        sys.exit(1)

    store.save(args.out)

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
    """Reconstruit un cas (dict) depuis un Dataset existant (pour --resume).

    Le cas porte son indice DOE : celui lu dans `meta/case_index`, ou la
    position `i` pour un fichier historique sans index (cas stockés dans
    l'ordre du plan). Le réenregistrer est ainsi préservé.
    """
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
    index = int(ds.case_index[i]) if ds.case_index is not None else i
    return {
        "index": index,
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
