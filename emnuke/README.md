# emnuke — Enriched Metamodels for Nuke simulations

Boucle de couplage de référence neutronique / thermique / thermohydraulique,
base pour générer des données et entraîner des métamodèles.

## Installation (machine Linux, OpenMC via conda)

```bash
conda create -n emnuke -c conda-forge openmc
conda activate emnuke
uv pip install -e . pytest --python "$(which python)"   # ou : pip install -e . pytest
pytest
```

Sections efficaces : télécharger une bibliothèque HDF5 sur openmc.org/data, la
décompresser, puis `export OPENMC_CROSS_SECTIONS=/chemin/vers/cross_sections.xml`
(ou le passer via `OpenMCConfig.cross_sections`). Changer de bibliothèque
(ENDF/B, JEFF...) revient à changer ce chemin.

## Exemples

```bash
python examples/run_pin.py          # boucle couplée avec neutronique jouet (instantané)
python examples/run_pin_openmc.py   # boucle couplée avec OpenMC (nécessite les sections efficaces)
python examples/seed_dispersion.py  # dispersion réelle entre graines vs incertitude annoncée
```

## Principe

Tout solveur (code de calcul ou métamodèle) implémente `Solver.run(inputs) -> outputs`
(voir `src/emnuke/solvers/base.py`). La boucle `CoupledLoop` les enchaîne en point fixe
avec relaxation sur la puissance. Remplacer un solveur par son métamodèle ne change
rien au reste.

| Solveur | Rôle |
|---|---|
| `ChannelSolver` | canal thermohydraulique 1D (IAPWS-IF97, Dittus-Boelter) |
| `ThermalRodSolver` | conduction radiale du crayon (analytique, k constant) |
| `OpenMCSolver` | neutronique Monte Carlo, crayon 3D en mailles axiales |
| `ToyNeutronics` | neutronique JOUET, uniquement pour tester le couplage |

## Entrées générées par templates

Les fichiers d'entrée d'OpenMC sont rendus par Jinja depuis
`src/emnuke/templates/openmc_pin/*.xml.j2`. On peut fournir ses propres templates
avec `OpenMCConfig.template_dir`. Le mécanisme (`emnuke.templating`) est indépendant
du code de calcul et servira aussi pour DRAGON ou OpenMC avec d'autres géométries.

## Statistique Monte Carlo : à lire avant de générer des données

Sur un crayon de 3,66 m, la source de fission converge lentement (rapport de
dominance proche de 1) et les cycles successifs sont corrélés. Mesuré sur 5
graines : la dispersion réelle de la puissance par maille est de 2 à 10 %, alors
qu'OpenMC annonce 1 à 3 %. L'incertitude affichée n'est donc pas fiable ici.

Mesures prises : source initiale pilotée par la puissance courante, entropie de
Shannon (maillage axial) pour vérifier la convergence, plus de cycles inactifs,
et moyennage des itérations de couplage (`CoupledLoop(averaging_threshold=...)`),
avec arrêt sur l'erreur-type estimée à partir de la dispersion réelle entre
itérations. Le moyennage réduit le bruit mais ne diminue pas le coût en
histoires : pour un plan d'expériences de milliers de cas, le déterministe
(OpenMOC, DRAGON) est mieux adapté, OpenMC servant de référence.

## Limites connues de l'OpenMCSolver

- jeu pastille-gaine traité comme du vide ; gaine à la température de sa paroi externe ;
- compositions simplifiées (O16 seul, H1 seul, U234/U236 ignorés) ;
- pas de bore, pas de réflecteur axial (fuite en haut et en bas) ;
- le bruit Monte Carlo reste de plusieurs % par maille sans très grand nombre de particules.
