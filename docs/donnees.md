# Données

## Espace paramétrique θ

Quatre conditions d'exploitation (la géométrie et le maillage sont figés) :

| # | Nom HDF5 | Grandeur | Bornes |
|---|---|---|---|
| 0 | `power_w` | puissance par crayon (W) | 40 000 – 70 000 |
| 1 | `mdot_kg_s` | débit massique par canal (kg/s) | 0.25 – 0.45 |
| 2 | `t_inlet_k` | température d'entrée eau (K) | 555 – 570 |
| 3 | `enrichment_pct` | enrichissement U-235 (% mass.) | 3 – 5 |

### Contrainte de validité : régime sous-refroidi

Le solveur de canal est **monophasique liquide** avec Dittus-Boelter ; il
lève une erreur si un nœud atteint la qualité vapeur. À 15.5 MPa l'eau sature
à $h_f \approx 1629.9$ kJ/kg ($T_{\text{sat}} \approx 617.9$ K). Le **pire
coin** de la boîte (70 kW, 0.25 kg/s, 570 K) donne une enthalpie de sortie
d'environ 1600.6 kJ/kg, soit une marge d'environ 3.4 K de
sous-refroidissement. Toute la boîte $[40, 70] \times [0.25, 0.45] \times
[555, 570] \times [3, 5]$ reste donc valide ; au-delà, il faudrait un modèle
diphasique (critique de Burnell, etc.).

## Plan d'expériences (`datasets.doe`)

- **hypercube latin** (`scipy.stats.qmc.LatinHypercube`, strength=1) :
  projection uniforme sur chaque axe ;
- **Sobol** (`scipy.stats.qmc.Sobol`, scramble=True) : meilleure couverture.

Les points sont tirés dans le cube unité puis mis à l'échelle vers
`THETA_BOUNDS` : le couple (seed, n, méthode) redonne exactement le même
plan.

## Enregistrement (`datasets.recording`)

Pour chaque θ, `run_case` exécute la boucle de Picard complète avec des
`LoggingSolver` qui journalisent **chaque appel** (entrées → sorties) :

- les paires de tous les appels = données d'entraînement des **MVs
  mono-physiques** (chaque solveur doit rester valide à chaque itération) ;
- l'état final convergé = donnée du **MV multiphysique**.

Avec le jouet (512 cas, ~12 appels/solveur/cas) : 6144 paires par solveur.

## Structure HDF5 (`datasets.store`)

`CaseStore` (écriture) / `Dataset` (lecture) — exemple ci-dessous, jeu jouet :

```text
attrs:  theta_names, solver_names, converged_fields
case_000000/
  theta            (4,)
  converged/       état final : keff, enthalpy_outlet_kj_kg (scalaires),
                  linear_power_w_m, rho_coolant_kg_m3, t_clad_outer_k,
                  t_coolant_k, t_fuel_avg_k, t_fuel_center_k (20 nœuds)
  converged_flag, iterations, residuals, n_samples, standard_error
  trajectories/
    channel_1d/iteration_XXX/{inputs,outputs}/...
    thermal_rod_1d/...
    toy_neutronics/...
```

API utile :

| Méthode | Retourne |
|---|---|
| `ds.theta` | matrice (n_cases, 4) |
| `ds.converged_names` | 8 (jouet) / 10 (OpenMC) noms de champs, ordre alphabétique |
| `ds.converged_matrix()` | (n, 122) jouet / (n, 143) OpenMC + noms — largeurs 20 pour les champs axiaux |
| `ds.training_pairs(solver)` | (X, Y, noms d'entrées, noms de sorties) concaténés |
| `ds.trajectory_case_index(solver)` | index de cas de chaque appel |
| `ds.residuals(case)` | historique des résidus de Picard |

Jouet : largeur 122 = 2 scalaires (`keff`, `enthalpy_outlet_kj_kg`) + 6 champs
× 20 nœuds ; `solver_names` = `['channel_1d', 'thermal_rod_1d',
'toy_neutronics']`. OpenMC : largeur 143 = 3 scalaires (+ `keff_std`) + 7
champs × 20 nœuds (+ `linear_power_std_w_m`, écart-type du tally de puissance
linéaire) ; `solver_names` = `['channel_1d', 'openmc_pin_3d',
'thermal_rod_1d']`. Avec `--n-rings n` (champs `ring_temperatures`,
`rho_coolant_kg_m3` par anneau… : 5 champs radiaux × n anneaux), la largeur
devient 122 + 20·n (jouet) / 143 + 20·n (OpenMC) — 202/223 à n = 4 ; le champ
`ring_temperatures` (nœuds × anneaux) se range entre `rho_coolant_kg_m3` et
`t_clad_outer_k` (ordre alphabétique). Si le jeu a été généré avec le code
récent, l'attr `extra_attrs` (JSON) trace les réglages (`thermal`, `n_rings`,
kwargs Monte Carlo/DRAGON).

## Génération (`benchmark/generate_data.py`)

```bash
# jeu jouet complet (rapide : quelques minutes à 8 workers)
python benchmark/generate_data.py --neutronique toy --n-cases 512 \
    --out runs/doe_toy.h5 --workers 8

# jeu OpenMC (référence coûteuse, 64–128 cas) : statistique réduite
# (~4× moins cher que le défaut, keff à ~10 pcm — compromis acceptable)
python benchmark/generate_data.py --neutronique openmc --n-cases 64 \
    --out runs/doe_openmc.h5 --workers 6 --threads 2 \
    --particles 6000 --batches 160 --inactive 60

# campagne fv multi-anneaux (Phase 3) : thermique volumes finis k(T) Fink,
# 4 anneaux radiaux de combustible (champ ring_temperatures)
python benchmark/generate_data.py --neutronique toy --n-cases 512 \
    --out runs/doe_toy_fv4.h5 --workers 8 --thermal fv --n-rings 4
python benchmark/generate_data.py --neutronique openmc --n-cases 64 \
    --out runs/doe_openmc_fv4.h5 --workers 6 --threads 2 \
    --particles 6000 --batches 160 --inactive 60 --thermal fv --n-rings 4
python benchmark/generate_data.py --neutronique dragon --n-cases 64 \
    --out runs/doe_dragon.h5 --workers 6 --dragon-threads 2 \
    --thermal fv --n-rings 4
```

Les jeux `_fv4` sont distincts des jeux historiques (`doe_toy.h5`,
`doe_openmc.h5`, analytique/1 anneau) : ceux-ci restent reproductibles tels
quels par rapport à [benchmark.md](benchmark.md).

Options : `--method latin|sobol`, `--seed`, `--resume` (reprend un fichier
existant en ne calculant que les cas manquants ; point de contrôle sauvegardé
tous les 8 cas — un cas OpenMC coûtant ~7 min, l'interruption ne coûte pas
toute la progression ; un garde-fou refuse la reprise si le réglage
neutronique/thermique/n_rings diffère du fichier existant), `--thermal
{analytique,fv}`, `--n-rings`, et pour OpenMC `--particles`, `--batches`,
`--inactive`, `--threads` (surcharges de `OpenMCConfig`) ; pour DRAGON
`--dragon-threads` (surcharge de `DragonConfig`). Les réglages utilisés sont
tracés dans le HDF5 (`extra_attrs` : `thermal`, `n_rings`, et les kwargs
Monte Carlo/DRAGON le cas échéant) pour que le benchmark les réutilise ;
`benchmark/patch_extra_attrs.py` les ajoute a posteriori à un jeu plus ancien.

Prérequis OpenMC : l'exécutable `openmc` doit être sur le `PATH` (env conda
`emnuke`) et `OPENMC_CROSS_SECTIONS` doit pointer vers le XML des sections
efficaces (cf. [installation](installation.md)).

!!! note "OpenMC : coût et dispersion"

    OpenMC est un solveur Monte Carlo : chaque cas demande des dizaines
    d'appels (boucle de Picard × moyennage), et la dispersion inter-graines
    (2–10 %) est moyennée par Robbins-Monro dans `CoupledLoop`. Mesuré sur
    12 cœurs : ~90 s/appel avec le défaut (10 000 particules × 250 batches,
    keff à ~6 pcm par appel) ; la statistique réduite ci-dessus (2 threads,
    6 000 × 160) divise le coût par ~4. Pour des milliers de cas, un solveur
    déterministe (OpenMOC/DRAGON) serait préférable ; OpenMC sert ici de
    **référence de validation**.

!!! warning "OpenMC : convergence de la source de fission"

    Pour une barre de combustible de 3,66 m le rapport de dominance vaut ~1 :
    la source de fission converge lentement. Avec 60 batches inactifs, la
    mémoire de la source initiale n'est que ~0,99⁶⁰ ≈ 0,55 et la forme de
    puissance de chaque appel diffère de la précédente de 2–4 % (L2 sur le
    profil normalisé), **sans décroissance** — keff se stabilise, lui, après
    ~3 appels (±130 pcm). La boucle de Picard moyenne alors ~11–13 instantanés
    (critère d'erreur-type < 2 %, plafond 30 itérations) : l'état « convergé »
    est une moyenne sur un état dérivant, avec une incertitude de forme
    résiduelle d'environ 1 % — le plancher des métriques du benchmark OpenMC.
    Augmenter `--inactive` réduirait ce biais au prix d'un coût par appel plus
    élevé.
