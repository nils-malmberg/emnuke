# emnuke

[![CI](https://github.com/nils-malmberg/emnuke/actions/workflows/ci.yml/badge.svg)](https://github.com/nils-malmberg/emnuke/actions/workflows/ci.yml)
[![Documentation](https://github.com/nils-malmberg/emnuke/actions/workflows/pages.yml/badge.svg)](https://github.com/nils-malmberg/emnuke/actions/workflows/pages.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

**Enriched Metamodels for Nuke simulations** — couplage multiphysique
nucléaire (neutronique / thermique / thermohydraulique) et métamodèles pour
le remplacer, avec benchmark comparatif.

## Question du projet

Un seul **métamodèle multiphysique (M)** apprenant directement
conditions d'exploitation θ → état convergé peut-il remplacer la **chaîne de
métamodèles mono-physiques (C)** (un par solveur, rejouée en Picard) — en
précision, coût d'inférence et robustesse ?

## Contenu

| Répertoire | Rôle |
|---|---|
| `emnuke/` | projet Python : solveurs, boucle de Picard, jeux de données, métamodèles, tests |
| `benchmark/` | `generate_data.py` (DOE → HDF5) et `run_benchmark.py` (M vs C → JSON) |
| `docs/` + `mkdocs.yml` | documentation (méthode, données, métamodèles, benchmark, API) |
| `runs/` | jeux HDF5 et résultats (gitignorés) |

## Démarrage rapide

```bash
conda create -n emnuke -c conda-forge openmc && conda activate emnuke
cd emnuke && pip install -e ".[metamodels,pinn,docs]"

# données (jouet, quelques minutes)
cd .. && python benchmark/generate_data.py --neutronique toy \
    --n-cases 512 --out runs/doe_toy.h5 --workers 8

# benchmark complet
python benchmark/run_benchmark.py --dataset runs/doe_toy.h5 \
    --n-train 400 --pinn --learning-curves --extrapolation
```

## Résultats clés

- **Jouet analytique** (512 cas, rel-L2 global) : modèle physique calibré
  2.5e-04 < M:pce 1.2e-03 ≈ M:gp 1.2e-03 < M:ridge 1.5e-03 ≪ C:ridge
  8.4e-03 — la chaîne C paie le couplage itératif (Picard non convergent).
- **OpenMC** (64 cas, référence Monte Carlo ~190 s/appel) : M:mlp 2.8e-02 <
  M:ridge 3.3e-02 < C:ridge 5.9e-02, avec une inférence **~2000–50 000× plus
  rapide** (0.06 ms vs 156–3424 ms/cas) ; l'écart est plafonné par le
  plancher statistique MC de la référence.
- **Extrapolation ±50 % hors boîte** : M:mlp dégrade gracieusement
  (5.5e-02 vs 8.2e-02 pour C:ridge sur OpenMC) ; les GP retombent vers leur
  moyenne a priori.
- **Transport déterministe** : solveur DRAGON 5.1 (pincell UO₂ 2D,
  sous-processus CLE-2000) validé contre OpenMC — sensibilités différentielles
  reproduites à quelques % (enrichissement, Doppler, densité modérateur), ~10 s
  par appel sans bruit statistique.
- **Phase 3 (fv / 4 anneaux)** : thermique volumes finis avec k(T) Fink et
  champ radial de 4 anneaux ; jeux DOE `doe_toy_fv4` (512), `doe_openmc_fv4`
  (64) et `doe_dragon` (64, référence déterministe) ; rejeu M vs C terminé
  sur les trois jeux — M gagne en précision (OpenMC fv4 : M:ridge 2.9e-02
  contre C:ridge 5.1e-02 ; jouet fv4 : 1.6e-03 contre 9.0e-03), C:ridge
  tient le mieux l'extrapolation.

Détail complet : [benchmark](docs/benchmark.md),
[DRAGON](docs/dragon.md).

Documentation : `mkdocs serve` (voir `docs/`). Détails :
[données](docs/donnees.md), [benchmark](docs/benchmark.md).
