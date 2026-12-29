# emnuke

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

Documentation : `mkdocs serve` (voir `docs/`). Détails :
[données](docs/donnees.md), [benchmark](docs/benchmark.md).
