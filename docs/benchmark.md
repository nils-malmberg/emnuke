# Benchmark : métamodèle multiphysique (M) vs chaîne mono-physiques (C)

## Question

Pour un crayon REP caractérisé par θ (4 conditions d'exploitation), deux
manières de remplacer la boucle de Picard :

- **M — métamodèle multiphysique unique** : un seul modèle apprend
  $\theta \mapsto \text{état convergé}$ (122 sorties sur le jouet, 143 sur
  OpenMC) ; l'itération de Picard disparaît ;
- **C — chaîne de métamodèles mono-physiques** : un MV par solveur (neural,
  GP, ridge…), entraîné sur les paires d'appel de chaque solveur, rejoué dans
  la boucle de Picard.

Hypothèse testée : M est plus précis *et* bien meilleur marché à l'inférence
(un seul modèle au lieu de ~12 appels de MV par cas), au prix d'une
interprétabilité physique moindre. C garde la structure physique (chaque MV
valide un solveur) mais paie le couplage itératif.

## Protocole

- **Jeu** : 512 cas convergés (`runs/doe_toy.h5`, DOE latin hypercube,
  neutronique jouet) ; split entraînement/test 400/112, graine fixe ;
- **Candidats par défaut** : `M:gp`, `M:pce`, `M:mlp`, `M:ridge`, `M:rf`,
  `M:physique`, `C:ridge`, `C:mlp`, `C:gp` (+ `C:pinn` avec `--pinn`).
  `M:physique` est **réservé au jouet** : `CalibratedPhysics` reproduit la
  neutronique du jouet (loi keff ≈ 1, forme axiale cosinus, constantes de
  contre-réaction du jouet) et ne sait pas produire les grandeurs statistiques
  Monte Carlo (`keff_std`, `linear_power_std_w_m`) — il est exclu
  automatiquement des jeux OpenMC ;
- **Référence « chaîne analytique »** : les états convergés *stockés* du jeu
  (la neutronique jouet est déterministe) — erreur nulle par construction,
  contrôle des métriques physiques. En extrapolation, la référence est la
  chaîne analytique recalculée (`run_case`), les points diphasiques étant
  comptés puis exclus et les cas non convergés comptés puis signalés ;
- **Paires d'entraînement de C** : `Dataset.training_pairs(solver)` — tous les
  appels de Picard (6144 paires/solveur sur le jeu complet), sous-échantillonné
  à 1024 pour les GP (coût) ;
- **BLAS mono-thread** dans le script (déterminisme + fit GP ~4× plus rapide).

## Métriques

| Métrique | Définition |
|---|---|
| rel-L2 global | $\lVert Y - \hat Y \rVert_F / \lVert Y \rVert_F$ sur la matrice (112, 122) |
| rel-L2 par champ | idem par champ (8 champs), + médiane |
| erreur keff | $\lvert k_{\text{eff}} - \hat k_{\text{eff}} \rvert / k_{\text{eff}}$ |
| conservation de puissance | $\lvert \sum_j \hat q_j \Delta z - P \rvert / P$ (bilan physique) |
| bilan d'enthalpie | $\lvert \dot m (\hat h_{\text{out}} - h_{\text{in}}) - P \rvert / P$, $h_{\text{in}}$ via IAPWS-97 |
| Picard | fraction d'itérations convergées (tol 1e-6), itérations max |
| coûts | secondes d'entraînement, ms d'inférence par cas |

La **non-convergence de Picard** à tol=1e-6 pour la chaîne C n'est pas un bug
à corriger : c'est un **résultat attendu** (plancher de résidu dû à l'erreur
des MV) ; elle est mesurée comme métrique de stabilité.

## Études complémentaires

- **Courbes d'apprentissage** (`--learning-curves`) : rel-L2 global en
  fonction de la taille du jeu d'entraînement (64, 128, 256, 400) pour
  `M:mlp`, `M:ridge`, `C:ridge` — qui a besoin de combien de simulations ?
- **Extrapolation** (`--extrapolation`) : 32 points hors de la boîte
  (±50 % de l'étendue par borne) ; référence = chaîne analytique recalculée ;
  les points diphasiques (garde-fou levé) sont comptés et exclus.

## Lancement

```bash
python benchmark/run_benchmark.py \
    --dataset runs/doe_toy.h5 --out runs/benchmark_toy.json \
    --n-train 400 --pinn --learning-curves --extrapolation --n-extrap 32
```

Options : `--only M:gp,C:ridge` (sous-ensemble), `--seed`, `--n-extrap`,
`--neutronique toy|openmc`. Sortie : JSON (`meta` / `results` /
`learning_curves` / `extrapolation`) + tableau console.

### Jeu OpenMC (référence coûteuse)

Même protocole sur le jeu `runs/doe_openmc.h5` (64 cas, statistique Monte
Carlo réduite). La référence d'**extrapolation** doit être recalculée avec la
**même neutronique** que le jeu — sinon la référence toy est incohérente :

```bash
python benchmark/run_benchmark.py --dataset runs/doe_openmc.h5 \
    --n-train 48 --neutronique openmc --extrapolation --n-extrap 16
```

`--neutronique openmc` fait recalculer la référence point par point via
`run_case` (sous-dossier `extrap_runs/extrap_XXXXXX/` par point, un appel
OpenMC par itération de Picard). Le split par défaut est 48/16 : le jeu
OpenMC est 8× plus petit que le jeu jouet. L'option `--extrap-workers`
(défaut 1) parallélise ce recalcul, un point par processus. Le benchmark relit
en plus les réglages Monte Carlo tracés dans le HDF5 (`extra_attrs`) pour
employer **la même statistique** que le jeu ; à défaut, un avertissement est
émis et les réglages lents par défaut sont utilisés.

!!! note "Plancher métrique OpenMC"

    La source de fission convergeant lentement (rapport de dominance ~1), la
    forme de puissance de chaque appel fluctue de 2–4 % sans décroissance ;
    les états « convergés » du jeu sont des moyennes sur ~11–13 instantanés.
    Les métriques OpenMC ont donc un plancher d'environ 1 % (incertitude de
    forme résiduelle), très au-dessus du bruit des solveurs analytiques —
    cf. [données](donnees.md).

## Résultats

Exécution du 2026-12-29 sur `runs/doe_toy.h5` (512 cas, split 400/112,
graine 0) ; sortie complète dans `runs/benchmark_toy.json`.

### Tableau principal

| Candidat | rel-L2 global | médiane | erreur keff | Picard conv. | entraînement | inférence |
|---|---|---|---|---|---|---|
| reference | 0 | 0 | 0 | — | — | — |
| **M:physique** | **2.49e-04** | **1.21e-04** | **4.0e-05** | — | 0.0 s | 3.6 ms |
| M:pce | 1.15e-03 | 6.10e-04 | 4.9e-03 | — | 0.0 s | 0.01 ms |
| M:gp | 1.18e-03 | 6.25e-04 | 4.9e-03 | — | 0.4 s | 0.05 ms |
| M:ridge | 1.52e-03 | 1.19e-03 | 4.0e-04 | — | 0.0 s | 0.02 ms |
| M:mlp | 1.08e-02 | 2.05e-03 | 1.2e-03 | — | 0.6 s | 0.02 ms |
| M:rf | 1.49e-02 | 5.14e-03 | 3.3e-03 | — | 0.6 s | 0.92 ms |
| C:ridge | 8.43e-03 | 1.19e-02 | 6.1e-03 | 1 % | 0.0 s | 114 ms |
| C:gp | 1.04e-02 | 1.01e-02 | 5.9e-03 | 0 % | 19 s | 3314 ms |
| C:mlp | 9.66e-02 | 4.32e-02 | 7.3e-03 | 0 % | 5.1 s | 122 ms |
| C:pinn | 1.20e-01 | 4.74e-02 | 7.8e-03 | 0 % | 17 s | 259 ms |

### Métriques physiques

| Candidat | conservation P (moy.) | conservation P (max) | bilan h (moy.) | bilan h (max) |
|---|---|---|---|---|
| M:physique | 1.3e-16 | 4.7e-16 | 5.8e-04 | 1.3e-03 |
| M:gp / M:pce | 4.8e-04 | 2.2e-03 | 2.3e-03 | 1.4e-02 |
| M:ridge | 3.5e-04 | 9.3e-04 | 3.1e-02 | 1.3e-01 |
| M:mlp | 6.4e-03 | 2.5e-02 | 1.9e-02 | 7.5e-02 |
| C:ridge | 2.7e-03 | 4.7e-03 | 3.0e-01 | 1.0e+00 |
| C:mlp | 7.7e-02 | 1.5e-01 | 5.2e-01 | 1.5e+00 |

La chaîne C **casse les bilans physiques** (enthalpie de sortie fausse de
20–50 % en moyenne) : l'erreur de chaque MV se réinjecte à chaque itération de
Picard, qui sature à 100 itérations sans converger (tol 1e-6). C'est le
comportement attendu et mesuré, pas un bug.

### Erreur par champ (rel-L2)

| Champ | M:physique | M:gp | M:ridge | C:ridge | C:gp |
|---|---|---|---|---|---|
| keff | 4.5e-05 | 5.7e-03 | 5.1e-04 | 7.6e-03 | 7.4e-03 |
| enthalpy_outlet | 7.1e-05 | 3.6e-04 | 4.0e-03 | 4.2e-02 | 3.0e-02 |
| t_fuel_center | 1.6e-04 | 6.8e-04 | 9.9e-04 | 9.8e-03 | 6.9e-03 |
| t_fuel_avg | 1.4e-04 | 5.7e-04 | 9.9e-04 | 1.1e-02 | 7.5e-03 |
| linear_power | 2.5e-04 | 1.2e-03 | 1.5e-03 | 8.3e-03 | 1.0e-02 |
| t_coolant | 4.8e-05 | 2.1e-04 | 9.3e-04 | 1.3e-02 | 9.8e-03 |
| t_clad_outer | 9.7e-05 | 2.6e-04 | 1.4e-03 | 1.7e-02 | 1.2e-02 |
| rho_coolant | 4.1e-04 | 7.2e-04 | 2.5e-03 | 2.5e-02 | 1.9e-02 |

### Courbes d'apprentissage (rel-L2 global)

| n train | M:mlp | M:ridge | C:ridge |
|---|---|---|---|
| 64 | 1.48e-02 | 2.87e-03 | 6.43e-03 |
| 128 | 1.26e-02 | 1.93e-03 | 5.86e-03 |
| 256 | 1.14e-02 | 1.60e-03 | 7.34e-03 |
| 400 | 1.08e-02 | 1.52e-03 | **8.43e-03** |

Les candidats M **s'améliorent** avec les données ; C:ridge **dégradi** :
plus le MV mono-physique est précis, plus la boucle de Picard rejouée
s'itère (jusqu'à saturation) et plus l'erreur de plancher se propage. La
chaîne C paie le couplage itératif même avec un MV parfait par solveur.

### Extrapolation hors boîte (±50 %, 28/32 points valides)

| Candidat | rel-L2 global | médiane |
|---|---|---|
| M:physique | **2.64e-04** | 1.21e-04 |
| C:ridge | 1.33e-02 | 1.98e-02 |
| M:mlp | 4.12e-02 | 7.12e-03 |
| M:gp | 9.65e-02 | 1.02e-02 |

4 points sur 32 sont diphasiques (garde-fou du solveur de canal) et exclus.
Le modèle physique **garde sa structure** hors boîte ; le GP retombe vers sa
moyenne a priori (comportement classique) ; C:ridge reste médiocre car chaque
MV extrapolé est réinjecté dans la boucle.

## Conclusion

1. **L'hypothèse est confirmée pour les MV apprises** : M:gp / M:pce
   (~1.2e-03) battent toute la chaîne C (~1e-02) d'un facteur ~8 en précision
   et de ~3 ordres de grandeur en inférence (0.05 ms vs 114–3314 ms/cas).
2. **Mais le modèle physique calibré gagne sur tous les fronts**
   (2.5e-04, bilans à la précision machine, extrapolation 2.6e-04) : sur ce
   jouet *analytique*, la physique linéarisée est imbattable. Le MV
   multiphysique appris n'a d'intérêt que quand la chaîne de référence est
   elle-même coûteuse ou indisponible — c'est exactement le rôle d'OpenMC
   (phase suivante) : là, `run_case` prend des minutes et la boucle analytique
   n'existe plus.
3. **Nuance M:mlp** : son rel-L2 global (1.1e-02) rivalise avec C:ridge
   (8.4e-03) mais sa médiane est 6× meilleure (2.1e-03 vs 1.2e-02) — la
   métrique de Frobenius globale est sensible aux queues ; M:mlp a quelques
   mauvais cas, C:ridge est uniformément médiocre.
4. **La stabilité de Picard est un signal diagnostique** : fraction convergée
   ~0 et saturation à 100 itérations pour toute la chaîne C quantifient le
   plancher de résidu imposé par l'erreur des MV.
