# Installation

## Environnement

Machine Linux ; OpenMC est disponible via conda-forge :

```bash
conda create -n emnuke -c conda-forge openmc
conda activate emnuke
```

## Paquet

```bash
cd emnuke
uv pip install -e . --python "$(which python)"   # ou : pip install -e .
```

Extras facultatifs (voir `pyproject.toml`) :

| Extra | Contenu | Usage |
|---|---|---|
| `metamodels` | scikit-learn ≥ 1.4 | GP, PCE, MLP, baselines |
| `pinn` | torch ≥ 2.2 | PINN de conduction |
| `docs` | mkdocs-material, mkdocstrings | ce site |

```bash
uv pip install -e ".[metamodels,pinn,docs]" --python "$(which python)"
```

Dépendances de base : numpy, scipy, iapws (propriétés de l'eau), h5py,
jinja2.

## Sections efficaces OpenMC

Télécharger une bibliothèque HDF5 sur [openmc.org/data](https://openmc.org/data),
la décompresser, puis :

```bash
export OPENMC_CROSS_SECTIONS=/chemin/vers/cross_sections.xml
```

(ou le passer via `OpenMCConfig.cross_sections`). Changer de bibliothèque
(ENDF/B, JEFF...) revient à changer ce chemin.

## Tests

```bash
cd emnuke
python -m pytest tests/ -q
```

La suite couvre les solveurs, la boucle de Picard, les jeux de données, les
métamodèles et le benchmark (16 tests qui chargent `run_benchmark.py` via
importlib, sur un petit jeu construit en tmp).

## Site de documentation

```bash
cd ..                    # racine du dépôt
mkdocs serve             # http://127.0.0.1:8000
mkdocs build -d site     # build statique
```
