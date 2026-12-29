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

`CaseStore` (écriture) / `Dataset` (lecture) :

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
| `ds.converged_names` | 8 noms de champs (ordre alphabétique) |
| `ds.converged_matrix()` | (n, 122) + noms — largeurs 20 pour les champs axiaux |
| `ds.training_pairs(solver)` | (X, Y, noms d'entrées, noms de sorties) concaténés |
| `ds.trajectory_case_index(solver)` | index de cas de chaque appel |
| `ds.residuals(case)` | historique des résidus de Picard |

La largeur 122 = 2 scalaires + 6 champs × 20 nœuds.

## Génération (`benchmark/generate_data.py`)

```bash
# jeu jouet complet (rapide : quelques minutes à 8 workers)
python benchmark/generate_data.py --neutronique toy --n-cases 512 \
    --out runs/doe_toy.h5 --workers 8

# jeu OpenMC (référence coûteuse, 64–128 cas)
python benchmark/generate_data.py --neutronique openmc --n-cases 64 \
    --out runs/doe_openmc.h5 --workers 4
```

Options : `--method latin|sobol`, `--seed`, `--resume` (reprend un fichier
existant en ne calculant que les cas manquants — utile pour OpenMC, interrompu
sans perte).

!!! note "OpenMC : coût et dispersion"

    OpenMC est un solveur Monte Carlo : chaque cas demande des dizaines
    d'appels (boucle de Picard × moyennage), et la dispersion inter-graines
    (2–10 %) est moyennée par Robbins-Monro dans `CoupledLoop`. Pour des
    milliers de cas, un solveur déterministe (OpenMOC/DRAGON) serait
    préférable ; OpenMC sert ici de **référence de validation**.
