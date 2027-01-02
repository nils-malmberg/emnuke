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
  neutronique jouet) ; split entraînement/test 400/112, graine fixe.
  La Phase 3 ajoute des jeux `_fv4` (thermique volumes finis k(T) Fink,
  4 anneaux radiaux) : jouet 512 cas (`runs/doe_toy_fv4.h5`), OpenMC 64 cas
  (`runs/doe_openmc_fv4.h5`) et DRAGON 64 cas (`runs/doe_dragon.h5`) ;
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

Rejeu Phase 3 (jeux `_fv4`, 4 anneaux) :

```bash
python benchmark/run_benchmark.py \
    --dataset runs/doe_toy_fv4.h5 --out runs/benchmark_toy_fv4.json \
    --n-train 400 --pinn --learning-curves --extrapolation --n-extrap 32
```

Options : `--only M:gp,C:ridge` (sous-ensemble), `--seed`, `--n-extrap`,
`--neutronique toy|openmc|dragon`. Sortie : JSON (`meta` / `results` /
`learning_curves` / `extrapolation`) + tableau console.

### Jeux OpenMC et DRAGON (références coûteuses)

Même protocole sur les jeux 64 cas. La référence d'**extrapolation** doit être
recalculée avec la **même neutronique** que le jeu — sinon la référence toy est
incohérente :

```bash
python benchmark/run_benchmark.py --dataset runs/doe_openmc_fv4.h5 \
    --n-train 48 --neutronique openmc --extrapolation --n-extrap 16 \
    --extrap-workers 6 --pinn --out runs/benchmark_openmc_fv4.json

python benchmark/run_benchmark.py --dataset runs/doe_dragon.h5 \
    --n-train 48 --neutronique dragon --extrapolation --n-extrap 16 \
    --extrap-workers 6 --pinn --out runs/benchmark_dragon_fv4.json
```

(l'environnement doit fournir `openmc` sur le PATH et `OPENMC_CROSS_SECTIONS`
vers les sections efficaces ; DRAGON exige le binaire compilé — chemin via
`DragonConfig.executable` — et la bibliothèque SHEM-295 `DLIB_295`.)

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

## Résultats jouet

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

## Résultats OpenMC

Exécution du 2026-12-30 sur `runs/doe_openmc.h5` (64 cas, split 48/16,
graine 0, statistique MC tracée dans le HDF5 : 6000 particules × 160
batches × 60 inactives) ; sortie dans `runs/benchmark_openmc.json`.
`M:physique` est exclu (réservé au jouet). Tous les candidats sont mesurés
contre **la même référence** (états convergés OpenMC du jeu) : le plancher
métrique ~1 % et la dispersion 2–10 % entre graines de Monte Carlo
(cf. [données](donnees.md)) s'appliquent uniformément — la comparaison
M vs C reste valide, mais la précision absolue est plafonnée par la
statistique de la référence.

### Tableau principal

| Candidat | rel-L2 global | médiane | erreur keff | Picard conv. | entraînement | inférence |
|---|---|---|---|---|---|---|
| reference | 0 | 0 | 0 | — | — | — |
| **M:mlp** | **2.84e-02** | **8.77e-03** | 3.7e-03 | — | 0.2 s | 0.07 ms |
| M:ridge | 3.26e-02 | 8.90e-03 | **1.8e-03** | — | 0.0 s | 0.06 ms |
| M:pce | 5.82e-02 | 1.37e-02 | 2.7e-03 | — | 0.0 s | 0.06 ms |
| M:rf | 6.82e-02 | 2.44e-02 | 1.1e-02 | — | 0.5 s | 7.0 ms |
| M:gp | 7.24e-02 | 1.56e-02 | 2.9e-03 | — | 0.3 s | 0.32 ms |
| C:ridge | 5.90e-02 | 2.84e-02 | 1.5e-02 | 6 % | 0.0 s | 156 ms |
| C:pinn | 6.05e-02 | 2.90e-02 | 1.5e-02 | 0 % | 17 s | 197 ms |
| C:mlp | 1.70e-01 | 5.15e-02 | 1.4e-02 | 12.5 % | 5.4 s | 161 ms |
| C:gp | 1.32e+00 | 1.85e-01 | 1.0e-01 | 0 % | 9.6 s | 3424 ms |

### Métriques physiques

| Candidat | conservation P (moy.) | conservation P (max) | bilan h (moy.) | bilan h (max) |
|---|---|---|---|---|
| M:pce | 2.1e-03 | 5.0e-03 | 6.4e-03 | 2.2e-02 |
| M:ridge | 4.0e-03 | 8.0e-03 | 4.3e-02 | 1.4e-01 |
| M:mlp | 9.6e-03 | 2.2e-02 | 5.0e-02 | 1.6e-01 |
| M:gp | 1.9e-02 | 6.9e-02 | 4.7e-02 | 1.7e-01 |
| M:rf | 5.4e-02 | 1.3e-01 | 1.8e-01 | 4.0e-01 |
| C:ridge | 2.8e-03 | 5.4e-03 | 3.1e-01 | 5.4e-01 |
| C:pinn | 1.9e-02 | 4.2e-02 | 3.2e-01 | 5.8e-01 |
| C:mlp | 1.5e-01 | 3.3e-01 | 3.5e-01 | 8.6e-01 |
| C:gp | 1.9e-01 | 3.6e-01 | 1.5e+00 | 6.7e+00 |

Mêmes conclusions que sur le jouet : la chaîne C **casse les bilans
d'enthalpie** (~30 % en moyenne pour C:ridge/C:pinn) et ne converge que sur
6 % des cas (12.5 % pour C:mlp) ; les autres saturent à 100 itérations — ici
la tolérance 1e-6 est inatteignable *par construction*, la référence même
portant un bruit Monte Carlo ~1 %.

### Erreur par champ (rel-L2)

| Champ | M:mlp | M:ridge | M:pce | C:ridge |
|---|---|---|---|---|
| t_coolant | 1.9e-03 | 1.3e-03 | 9.7e-04 | 1.3e-02 |
| t_clad_outer | 2.3e-03 | 2.0e-03 | 1.6e-03 | 1.5e-02 |
| rho_coolant | 3.0e-03 | 4.1e-03 | 1.7e-03 | 2.3e-02 |
| keff | 5.2e-03 | 2.4e-03 | 3.3e-03 | 1.7e-02 |
| enthalpy_outlet | 5.7e-03 | 4.8e-03 | 9.8e-04 | 3.5e-02 |
| t_fuel_avg | 1.2e-02 | 1.3e-02 | 2.4e-02 | 2.5e-02 |
| t_fuel_center | 1.6e-02 | 1.7e-02 | 3.1e-02 | 3.2e-02 |
| linear_power | 2.9e-02 | 3.3e-02 | 5.8e-02 | 5.9e-02 |
| keff_std | 6.1e-02 | 5.8e-02 | 2.2e-01 | 5.7e-02 |
| linear_power_std | 1.5e-01 | 1.5e-01 | 4.1e-01 | 1.5e-01 |

Le budget d'erreur est **dominé par les deux champs statistiques Monte
Carlo** : `linear_power_std_w_m` (~1.5e-01) et `keff_std` (~6e-02) ont des
erreurs quasi identiques entre candidats — ce sont des variances de tally
essentiellement imprévisibles, pas des erreurs de modèle. Sur les champs
physiques déterministes (températures, densité), M est **5–10× plus précis**
que C:ridge (1.3e-03–4.1e-03 vs 1.3e-02–2.3e-02), au contact du plancher MC.
L'erreur keff de M:ridge (1.8e-03) est 8× meilleure que celle de C:ridge :
la loi enrichment → keff est bien capturée par une ridge linéaire sur 48 cas.

### Extrapolation hors boîte (±50 %, 14/16 points valides)

| Candidat | rel-L2 global | médiane |
|---|---|---|
| **M:mlp** | **5.55e-02** | **2.55e-02** |
| C:ridge | 8.19e-02 | 4.17e-02 |
| M:gp | 1.95e-01 | 5.70e-02 |

2 points sur 16 sont diphasiques (garde-fou du solveur de canal) et exclus ;
0 cas non convergé. `M:physique` exclu (réservé au jouet). M:mlp dégrade
**gracieusement** (2.8e-02 → 5.5e-02) ; C:ridge régresse davantage (chaque MV
extrapolé est réinjecté dans la boucle de Picard) ; M:gp retombe vers sa
moyenne a priori (comportement classique, déjà observé sur le jouet).

## Rejeu Phase 3 : fv multi-anneaux et DRAGON

Trois jeux `_fv4` (thermique volumes finis avec k(T) Fink, 4 anneaux
radiaux de combustible, champ `ring_temperatures`) :

| Jeu | Cas | Neutronique | Largeur |
|---|---|---|---|
| `runs/doe_toy_fv4.h5` | 512 (split 400/112) | jouet | 202 |
| `runs/doe_openmc_fv4.h5` | 64 (split 48/16) | OpenMC 6000 × 160 × 60 | 223 |
| `runs/doe_dragon.h5` | 64 (split 48/16) | DRAGON SHEM-295, ~10 s/cas | 202 |

Le benchmark relit les réglages tracés dans le HDF5 (`extra_attrs` :
`thermal`, `n_rings`, kwargs Monte Carlo/DRAGON) et instancie
`CalibratedPhysics(fuel_k_model="fink")` en conséquence ; les jeux
historiques (`analytique`, 1 anneau) gardent le défaut `fuel_k_model="const"`.
Sur DRAGON, `DragonSolver` ne sort que `("keff",)` : le résidu de Picard est
nul dès l'itération 1 (convergence triviale) — le keff est évalué sur le
champ de températures du champ de puissance prescrit par θ.

### Résultats

#### Jouet fv4 (512 cas, split 400/112)

Run du 2027-01-01 (`runs/benchmark_toy_fv4.json`) :

| Candidat | rel-L2 global | médiane | keff | Picard conv. | infér. (ms/cas) |
|---|---|---|---|---|---|
| M:ridge | **1.558e-03** | 2.27e-03 | 4.09e-04 | — | 0.03 |
| M:pce | 3.055e-03 | 8.68e-04 | 4.72e-03 | — | 0.03 |
| M:gp | 3.085e-03 | 8.72e-04 | 4.72e-03 | — | 0.11 |
| M:mlp | 1.037e-02 | 3.16e-03 | 2.67e-03 | — | 0.04 |
| M:rf | 1.306e-02 | 5.71e-03 | 3.24e-03 | — | 3.21 |
| M:physique | 1.475e-02 | 3.95e-04 | 3.56e-04 | — | 20.76 |
| C:ridge | 8.975e-03 | 1.69e-02 | 6.36e-03 | 0.01 | 502 |
| C:gp | 1.425e-02 | 1.05e-02 | 6.32e-03 | 0.00 | 20548 |
| C:mlp | 8.267e-02 | 3.12e-02 | 5.86e-03 | 0.25 | 499 |
| C:pinn | 7.376e-01 | 2.51e-01 | 3.98e-02 | 1.00 | 775 |

Extrapolation hors boîte (32 points, 28 valides — 4 diphasiques exclus par le
garde-fou) : C:ridge **1.392e-02** ≈ M:physique 1.478e-02 ≪ M:mlp 3.987e-02
≪ M:gp 9.664e-02. Courbes d'apprentissage : M:ridge 2.72e-03 (n=64) →
1.56e-03 (n=400) ; C:ridge plate (~9e-03 dès n=64).

Lecture :

1. **M:ridge domine** (1.56e-03), un facteur ~6 devant C:ridge (8.98e-03) ;
   M:pce/M:gp (~3.1e-03) suivent. La chaîne C reste freinée par le plancher
   de résidu de ses MV (fraction convergée ≈ 0 pour C:ridge/C:gp).
2. **M:physique s'effondre relativement** (2.5e-04 sur le jouet analytique
   historique → 1.48e-02 ici) : `CalibratedPhysics(fuel_k_model="fink")`
   linéarise autour du point de calibration du jouet *analytique* et ne
   capture ni la loi k(T) Fink ni le couplage radial 4 anneaux. Sa médiane
   reste excellente (3.95e-04) : quelques cas hors-la-loi dominent la
   moyenne. C'est la contrepartie attendue du jeu plus « physique ».
3. **C:pinn échoue** (7.4e-01) : Picard converge nominativement (1.00) vers
   un état faux — le PINN thermique ne discrimine pas assez le champ de
   températures. À relire avec le PINN M-side (non concerné : M ne passe pas
   par Picard).
4. **Extrapolation** : le modèle physique et C:ridge tiennent la boîte
   (~1.4e-02), les M apprises dégradent (M:gp retombe vers sa moyenne
   a priori, comportement classique déjà observé).

#### DRAGON fv4 (64 cas, split 48/16)

Run du 2027-01-01 (`runs/benchmark_dragon_fv4.json`). Référence
déterministe : pas de plancher de bruit MC — les erreurs ci-dessous sont
de l'erreur de substitut pur. `M:physique` est exclu (il reproduit le
jouet, pas DRAGON).

| Candidat | rel-L2 global | médiane | keff | Picard conv. | infér. (ms/cas) |
|---|---|---|---|---|---|
| C:gp | **1.806e-03** | 1.03e-02 | 6.13e-02 | 1.00 | 164.6 |
| C:ridge | 2.007e-03 | 1.10e-02 | 1.55e-02 | 1.00 | 9.6 |
| C:mlp | 2.142e-03 | 1.19e-02 | 2.90e-02 | 1.00 | 4.9 |
| M:pce | 3.297e-03 | **5.03e-04** | **8.51e-05** | — | 0.14 |
| M:ridge | 3.478e-03 | 2.81e-03 | 1.49e-03 | — | 0.14 |
| M:gp | 6.376e-03 | 1.46e-03 | 9.78e-04 | — | 0.30 |
| M:mlp | 1.281e-02 | 5.65e-03 | 7.57e-03 | — | 0.18 |
| C:pinn | 1.392e-02 | 3.33e-02 | 1.44e-01 | 1.00 | 14.9 |
| M:rf | 3.659e-02 | 1.25e-02 | 9.70e-03 | — | 20.9 |

Extrapolation hors boîte (16 points, 14 valides — 2 diphasiques exclus
par le garde-fou) : C:ridge **2.663e-03** ≪ M:mlp 4.420e-02 ≪ M:gp
1.269e-01 ; erreur absolue max : C:ridge 105 contre M:mlp 1820 K et
M:gp 4584 K.

Lecture — **la métrique globale ne se lit pas au premier abord** :

1. **`linear_power_w_m` domine la norme de Frobenius** (~98,7 % de
   ‖Y‖_F sur le split test : ~1,8e4 W/m contre ~1e3 K) et ce champ est
   plat axialement, prescrit par θ : la chaîne C démarre de la puissance
   uniforme `P/H` et Picard converge en 1 itération (résidu nul,
   `DragonSolver` ne sort que keff) — **la puissance est structurellement
   exacte pour C** (bilan ~1e-16), quand M doit l'apprendre. Le rel-L2
   global (1,8–2,1e-03 pour C) est donc flatteur pour C par construction ;
   il se lit avec la médiane et keff.
2. **Cas par cas, M écrase C** : médiane des rel-L2 par champ — M:pce
   5,0e-04 contre ~1,1e-02 pour C (facteur 20) ; keff — M:pce 8,5e-05
   (~10 pcm) contre C:ridge 1,5e-02 (~2000 pcm, soit ~85 % de l'écart-type
   du keff du jeu, 0,025 : à peine mieux qu'un prédicteur moyen) et C:gp
   6,1e-02 (~8000 pcm, *plus mauvais que la moyenne*). Chaque MV
   mono-physique de C est entraîné sur **48 paires** (une itération de
   Picard par cas) en entrée 20–140 dimensionnelle, et les erreurs
   s'accumulent le long de la chaîne ; M:pce apprend θ → état convergé
   directement, sur une variété lisse de faible dimension.
3. **Picard est trivial sur DRAGON** : fraction convergée 1,00 en 1
   itération pour toute chaîne C — le couplage itératif disparaît (ni
   coût, ni retour physique : keff évalué sur le champ de températures
   de la puissance prescrite par θ).
4. **Inférence** : M 0,14–0,30 ms (M:rf 20,9) contre C 4,9–164,6 ms/cas ;
   entraînement négligeable partout (< 2,6 s) sauf C:pinn (74 s).
5. **Extrapolation** : C:ridge tient la boîte (2,7e-03, erreur max 105),
   M:mlp/M:gp dérivent (max 1820/4584 K) — même comportement que sur le
   jouet fv4 : la structure couplée ancre l'extrapolation, les modèles
   appris dégradent hors boîte.
6. **C:pinn** (PINN thermique dans la chaîne) dégrade la chaîne
   (1,4e-02, keff 1,4e-01) : même diagnostic que sur le jouet fv4.

#### OpenMC fv4 (64 cas, split 48/16)

Run du 2027-01-02 (`runs/benchmark_openmc_fv4.json`). Référence Monte Carlo
(6000 particules × 160 batches, 60 inactives, ~4 min/appel, ~15 itérations de
Picard par cas au DOE) : contrairement à DRAGON, la référence porte un
**plancher de bruit statistique** — `keff_std` médian 1,2e-03 (~120 pcm,
plage 9,8e-04 à 1,4e-03). `M:physique` est exclu (réservé au jouet).

| Candidat | rel-L2 global | médiane | keff | Picard conv. | infér. (ms/cas) |
|---|---|---|---|---|---|
| M:ridge | **2.895e-02** | 1.31e-02 | 1.83e-03 | — | 0.06 |
| M:mlp | 2.964e-02 | 1.41e-02 | 6.90e-03 | — | 0.08 |
| M:rf | 4.164e-02 | 1.75e-02 | 1.05e-02 | — | 5.33 |
| M:pce | 5.005e-02 | 2.22e-02 | 2.97e-03 | — | 0.05 |
| C:ridge | 5.051e-02 | 2.76e-02 | 1.30e-02 | 0.00 | 152.6 |
| M:gp | 6.106e-02 | 3.18e-02 | 3.17e-03 | — | 0.28 |
| C:mlp | 7.141e-02 | 3.18e-02 | 1.73e-02 | 0.19 | 101.2 |
| C:gp | 1.465e+00 | 1.81e-01 | 7.17e-02 | 0.00 | 6054.3 |
| C:pinn | 6.043e+06 | 2.060e+06 | 3.298e+06 | 0.00 | 191.8 |

Extrapolation hors boîte (16 points, 14 valides — 2 diphasiques exclus par le
garde-fou, 0 non convergé) : M:mlp **6.286e-02** (médiane 3.27e-02, erreur max
3838) < C:ridge 7.415e-02 (médiane 4.18e-02, erreur max 3469) ≪ M:gp
1.586e-01 (médiane 7.36e-02, erreur max 10 153).

Lecture :

1. **Mordant serré, même ordre que l'OpenMC historique** (1 anneau, thermique
   analytique) : M:ridge (2.90e-02) et M:mlp (2.96e-02) mènent, C:ridge
   troisième (5.05e-02) — l'écart M/C se resserre à ~1,7 (contre ~2 avant)
   car le plancher de bruit écrase tout le monde : l'erreur keff de M:ridge
   (1.83e-03 ≈ 183 pcm) ne fait que ~1,5× le plancher (~120 pcm), et les
   deux champs les plus mauvais pour *tous* les candidats sont les variances
   MC (`linear_power_std_w_m` ~1.5e-01, `keff_std` ~7.2e-02) — de la variance
   de tally, pas de l'erreur de modèle.
2. **Ici Picard itère réellement** : `OpenMCSolver` sort `linear_power_w_m`,
   la chaîne C couple donc pour de vrai (contrairement à DRAGON). Le bruit MC
   des paires d'entraînement (forme de puissance variable de 2 à 4 % par
   appel, état stocké = moyenne de Robbins-Monro) rend la tolérance 1e-6
   inatteignable : C:ridge/C:gp satures à 100 itérations (fraction convergée
   0.00), C:mlp atteint 0.19. La métrique globale flatte encore C
   (`linear_power_w_m` ≈ 98,8 % de ‖Y‖_F, plat axialement et prescrit par θ ;
   C démarre de `P/H`), mais la médiane et keff racontent l'inverse :
   M:ridge médiane 1.31e-02 contre C:ridge 2.76e-02, keff 1.83e-03 contre
   1.30e-02.
3. **C:gp diverge** (1.465e+00, keff 7.17e-02) : même diagnostic que sur
   l'OpenMC historique — les GP mono-physiques extrapolent mal hors des
   paires d'entraînement et Picard amplifie l'erreur sur 100 itérations.
4. **C:pinn diverge brutalement** (6.0e+06, erreur absolue max 3e11) : le
   PINN thermique remplace le solveur thermique dans une chaîne qui itère
   réellement — l'erreur de température se réinjecte à chaque itération. Sur
   DRAGON (Picard trivial, 1 itération) il se contentait de dégrader ; ici il
   explose.
5. **Inférence** : M 0.05–5.33 ms contre C 101–6054 ms/cas ; entraînement
   négligeable partout (< 5 s) sauf C:gp (13 s) et C:pinn (21 s).
6. **Extrapolation** : M:mlp dégrade gracieusement (2.96e-02 → 6.29e-02),
   C:ridge suit de près (5.05e-02 → 7.42e-02, la structure Picard l'ancre),
   M:gp retombe vers sa moyenne a priori (1.59e-01) — même hiérarchie que sur
   le jouet fv4 et DRAGON fv4.

## Conclusion

### Sur le jouet analytique

1. **L'hypothèse est confirmée pour les MV apprises** : M:gp / M:pce
   (~1.2e-03) battent toute la chaîne C (~1e-02) d'un facteur ~8 en précision
   et de ~3 ordres de grandeur en inférence (0.05 ms vs 114–3314 ms/cas).
2. **Mais le modèle physique calibré gagne sur tous les fronts**
   (2.5e-04, bilans à la précision machine, extrapolation 2.6e-04) : sur ce
   jouet *analytique*, la physique linéarisée est imbattable. Le MV
   multiphysique appris n'a d'intérêt que quand la chaîne de référence est
   elle-même coûteuse ou indisponible — c'est exactement le rôle d'OpenMC.
3. **Nuance M:mlp** : son rel-L2 global (1.1e-02) rivalise avec C:ridge
   (8.4e-03) mais sa médiane est 6× meilleure (2.1e-03 vs 1.2e-02) — la
   métrique de Frobenius globale est sensible aux queues ; M:mlp a quelques
   mauvais cas, C:ridge est uniformément médiocre.
4. **La stabilité de Picard est un signal diagnostique** : fraction convergée
   ~0 et saturation à 100 itérations pour toute la chaîne C quantifient le
   plancher de résidu imposé par l'erreur des MV.

### Sur OpenMC (référence coûteuse)

5. **L'hypothèse M ≪ C se confirme quand la chaîne de référence disparaît** :
   M:mlp (2.8e-02) et M:ridge (3.3e-02) battent la meilleure chaîne
   (C:ridge 5.9e-02) d'un facteur ~2 en précision et de **~2000–50 000×** en
   inférence (0.06–0.07 ms vs 156–3424 ms/cas). L'écart est plus serré que
   sur le jouet (facteur ~8) car la référence porte un plancher statistique
   MC ~1 % qui écrase une partie de l'avantage des MVs — la comparaison
   M vs C reste valide (même référence pour tous).
6. **Le modèle physique calibré n'existe plus** (réservé au jouet) : c'est le
   scénario cible du dépôt — un métamodèle appris remplace une neutronique
   Monte Carlo qui prend ~190 s par appel.
7. **Les grandeurs statistiques MC bornent la précision** : `keff_std` et
   `linear_power_std_w_m` ont des erreurs identiques entre candidats
   (~6e-02 et ~1.5e-01) — ce sont des variances de tally, pas des erreurs de
   modèle. Sur les champs déterministes, M est 5–10× plus précis que C.
8. **C:gp diverge** (rel-L2 > 1, erreur keff 10 %) : les GP mono-physiques
   extrapolent mal hors des paires d'entraînement et la boucle de Picard
   amplifie l'erreur — la chaîne C est fragile, pas seulement moins précise.
9. **Extrapolation ±50 %** : M:mlp dégrade gracieusement (5.5e-02) contre
   C:ridge (8.2e-02) et M:gp (1.9e-01, retour à la moyenne a priori) ;
   2 points diphasiques sur 16 exclus par le garde-fou du solveur de canal.
