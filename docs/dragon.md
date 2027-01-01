# Transport neutronique déterministe : DRAGON 5.1

## Pourquoi un solveur déterministe

La chaîne « C » du benchmark s'appuie sur OpenMC (Monte Carlo) : chaque appel
coûte ~190 s et laisse un plancher statistique d'environ 1 % sur k. Pour un
DOE de 64 cas c'est acceptable, mais pour un balayage dense ou pour servir de
référence « physique » aux métamodèles, un solveur déterministe est plus
adapté : pas de bruit statistique, reproductibilité bit à bit, ~10 s par appel.

**DRAGON 5.1** (LGPL, École de technologie supérieure de Montréal) résout le
problème de valeur propre 2D par la méthode des probabilités de collision,
avec auto-écrantage par la méthode des sous-groupes. Il est intégré comme
**sous-processus** : le binaire `Dragon` lit un script CLE-2000 (`.x2m`) sur
son *stdin* et rend le listing sur *stdout* ; `DragonSolver` extrait
`FINAL KEFF=` du listing.

## Méthode

Problème de valeur propre en géométrie 2D mono-maille à frontières
réfléchissantes (maille infinie) :

$$
k_{\mathrm{eff}} = \frac{1}{\lambda}\quad\text{telle que le flux satisfasse }
L\,\phi = \frac{1}{k}\,F\,\phi ,
$$

où $F$ (fission) et $L$ (transport + capture) sont construites par probabilités
de collision entre régions. L'auto-écrantage des résonances du $^{238}$U
s'applique par projection sur des **sous-groupes** (méthode `PT` de CALENDF)
à partir du groupe `GRMIN`.

La chaîne de modules CLE-2000, validée bout en bout :

| Objet | Module | Rôle |
|---|---|---|
| `GEOM` | `GEO` | géométrie `CARCEL 3` : 4 régions (combustible, gap, gaine, eau) définies par `RADIUS` et `MIX` |
| `TRACK_SS` | `SYBILT` | tracé de caractéristiques, flux d'auto-écrantage |
| `UOX_TBH` | `G2S` | géométrie → structure en régions plates (`SALT`) |
| `LIBRARY` | `LIB` | bibliothèque `DLIB_295` (JEFF-3.1.1, structure SHEM-295), tables de probabilités `CALENDF 3 PT`, correction de transport `CTRA APOL` |
| `LIBRARY2` | `USS` | auto-écrantage par sous-groupes, `TRAN PASS 3 NOCO GRMIN 52` |
| `CP` | `ASM` | probabilités de collision (`EDIT 1 PIJ`) |
| `CALC` | `FLU` | résolution du problème de valeur propre, `TYPE K` |

## Entrée : template Jinja `.x2m`

Le fichier d'entrée est rendu par `templates/dragon_pin/pin.x2m.j2` avec des
**valeurs littérales** (pas de `REDEFINE` ni de procédures utilisateur) — même
pattern que `templates/openmc_pin/`. Les compositions sont calculées en Python
(unités DRAGON : $10^{24}$ atomes/cm³ = atomes/barn·cm) :

$$
N_i = \frac{\rho\, N_A\, x_i}{M} \times 10^{-24},
$$

avec, pour le UO₂ enrichi à $w_5$ % massique en $^{235}$U :

$$
x_5 = \frac{w_5/A_{235}}{w_5/A_{235} + (1-w_5)/A_{238}},\qquad
M(\mathrm{UO_2}) = x_5 A_{235} + (1-x_5) A_{238} + 2 A_{16}.
$$

Ces formules sont validées contre le banc Rowland *et* recalculées à la main
contre les densités du run de cohérence (5 chiffres significatifs reproduits).

Points de syntaxe CLE-2000 (validés par exécution, pas par documentation) :

- `TSPC <<an2d>> <<densur>>` est du **déréférencement CLE-2000**
  (`<<nom>>`), pas Jinja — les variables `INTEGER`/`REAL` sont déclarées en
  tête de script ;
- `GRMIN` est lu par `USS.f` sous la forme tronquée `GRMI` (Fortran, 4
  caractères) ; la valeur 52 est validée empiriquement pour `DLIB_295`
  (le cas ECCO 1962 295 g utilise `GRMIN 355`) ;
- l'eau est saisie par entrées **explicites** `H1` et `O16` en ratio 2:1
  (densités calculées en Python) plutôt que par `H1_H2O` ;
- le gap quasi-vide porte `O16 = 3.76439E-6`, valeur reprise du cas de
  référence APOLLO/ASSBLY (`Mix_UOX.c2m`) ; il ne joue aucun rôle dans k ;
- `NOCO` (pas d'isotopes corrélés) sur `USS` : en multi-anneaux, le $^{238}$U
  porte 4 enregistrements résonants corrélés que `DLIB_295` ne contient pas —
  sans `NOCO`, DRAGON abandonne avec `UNABLE TO FIND CORRELATED ISOTOPE U238
  0002` (`USSIST.f`). C'est la pratique standard des cas Rowland
  (`uo2_295_kec5.c2m` : `TRAN PASS 4 NOCO GRMIN 52`, assertS 1,301334) ;
  validé : 4 anneaux keff = 1,31085 (échec avant), 1 anneau inchangé
  (keff = 1,307246).

## Solveur `emnuke`

`emnuke.solvers.DragonSolver` suit le contrat `Solver` existant (même pattern
que `OpenMCSolver`) : entrées `ring_temperatures` (forme `(n_mailles,
n_rings)`, une température par anneau de combustible), `t_clad_outer_k`,
`t_coolant_k`, `rho_coolant_kg_m3` — ces trois derniers acceptent un scalaire
ou un **champ axial** `(n_mailles,)` produit par les solveurs thermiques, que
le solveur moyenne (homogénéisation légitime pour le modèle 2D mono-maille) ;
une sortie (`keff`). `DragonConfig` (dataclass figée) porte la géométrie
(`n_rings` inclus), les matériaux, la bibliothèque et les chemins
d'installation.

### Couplage 2D : `build_solvers(neutronique="dragon")`

L'option `"dragon"` de `build_solvers` assemble la chaîne
`[channel_1d, thermal_rod_*, dragon_pin_2d]` (comme `"openmc"`, `work_dir` est
obligatoire ; `dragon_kwargs` surcharge `DragonConfig` : `executable`,
`threads`, `timeout_s`…). Avec `thermal="fv"` et `n_rings > 1`, le solveur
thermique fournit la température moyenne de chaque anneau et le template
DRAGON place un matériau à cette température par anneau
(`CARCEL n_rings+2`, `RADIUS` aux interfaces, un `MIX` par région).

**Sémantique de convergence** : `DragonSolver` ne produit que `keff` — rien ne
met `linear_power_w_m` à jour, donc le résidu de Picard est nul dès
l'itération 1 (convergence triviale). C'est la sémantique attendue d'un
évaluateur déterministe 2D sans dimension axiale : keff est évalué sur le
champ de températures induit par la puissance prescrite par θ.

Run de cohérence du câblage (θ par défaut : 65 kW, 0,30 kg/s, 565 K, e3.0) :
combustible à 996 K en moyenne axiale, eau à 584 K / 700 kg/m³ →
keff = **1,307246**, soit −1 873 pcm vs la référence 600 K — cohérent avec
l'effet Doppler du $^{238}$U sur ~400 K d'écart de température.

Contrat d'exécution par sous-processus :

1. répertoire de run `call_NNNNN/` : symlink `DLIB_295` (400 Mo, non copiée),
   copies de `assertS.c2m`/`assertV.c2m`, script `.x2m` ;
2. **nettoyage préalable intégral** : `_prepare_run_dir` vide le répertoire
   (symlink bibliothèque, modules d'assertion et script `.x2m` rendu
   conservés). Deux pièges CLE-2000 motivent ce choix :
   - un run échoué laisse un `_DUMMY` obsolète et `kdiop_c` refuse alors
     d'écraser un fichier existant (`open error 0`) ;
   - DRAGON ouvre ses intermédiaires (`UOX_TBH`, `TF_EXC`, ...) en création
     exclusive (`KDROPN`, `IERCOD=2`) et ne les supprime qu'en terminaison
     normale : un run abandonné (`XABORT`) les laisse et le run suivant
     échoue dès G2S (`dramod: unable to open file 'UOX_TBH'`). Les deux
     pièges sont couverts par un test de régression ;
3. script sur stdin, listing sur stdout, `NO_STOP_MESSAGE=1` ;
4. succès = code retour nul **et** marqueur `normal end of execution` ;
   `keff` = dernière occurrence de `FINAL KEFF=` dans le listing.

## Validation

1. **Plomberie sous-processus** — banc Rowland ECCO 1962 (`uo2_295_kec1`,
   295 g) rejoué tel quel : keff 1,388335 contre 1,388390 en référence
   (DELTA 3,98·10⁻⁵) ;
2. **Géométrie emnuke** — run de cohérence à paramètres figés : keff =
   1,325976 (3 %w, 600 K, eau 0,715 g/cm³) ; les volumes SALT du listing
   correspondent exactement aux valeurs analytiques
   (0,8787782 / 0,1599102 / 0,0208099 / 0,5281017 cm², somme = pitch²) ;
3. **Solveur de production** — même cas via `DragonSolver.run()` : keff =
   1,325985 (Δ ≈ 1 pcm, arrondi des densités à 5 chiffres significatifs) ;
4. **Balayage paramétrique** (mêmes points que la comparaison OpenMC) :

| Cas | keff DRAGON | Δ vs référence |
|---|---|---|
| 3 %w, 600 K, eau 715 kg/m³ (référence) | 1,325985 | — |
| 5 %w, 600 K, eau 715 kg/m³ | 1,415158 | +8 917 pcm |
| 3 %w, Doppler 900 K, eau 715 kg/m³ | 1,314239 | −1 175 pcm |
| 3 %w, 600 K, eau 690 kg/m³ | 1,319519 | −647 pcm |

Les trois tendances sont physiquement correctes : l'enrichissement augmente k,
l'effet Doppler du $^{238}$U le diminue, la densification du modérateur
(maille sous-modérée) le diminue aussi.

## Comparaison avec OpenMC

Même géométrie radiale que le solveur OpenMC d'emnuke (pitch 1,26 cm ;
r_combustible 0,41 ; gaine 0,418–0,475 ; gap vide), mêmes formules de
composition (réutilisées depuis `dragon_solver`), eau avec S(α,β)
(`c_H_in_H2O`). OpenMC 0.16.0, bibliothèque ENDF/B-VIII.0 (HDF5), 100 batches
× 100 000 particules (30 inactives), σ ≈ 30–40 pcm par point ; DRAGON :
JEFF-3.1.1 / SHEM-295. Script : `benchmark/compare_dragon_openmc.py`
(résultats : `benchmark/results_dragon_openmc.json`).

| Cas | keff DRAGON | keff OpenMC ± σ | Δ = DRAGON − OpenMC |
|---|---|---|---|
| 3 %w, 600 K, eau 715 kg/m³ (référence) | 1,325985 | 1,323782 ± 0,000314 | +220 pcm |
| 5 %w, 600 K, eau 715 kg/m³ | 1,415158 | 1,410613 ± 0,000361 | +455 pcm |
| 3 %w, Doppler 900 K, eau 715 kg/m³ | 1,314239 | 1,312784 ± 0,000275 | +146 pcm |
| 3 %w, 600 K, eau 690 kg/m³ | 1,319519 | 1,317507 ± 0,000396 | +201 pcm |

L'écart est systématique (+150 à +450 pcm) et s'explique par la différence de
bibliothèque (JEFF-3.1.1/SHEM-295 contre ENDF/B-VIII.0) et de traitement des
résonances — il ne dit rien de la justesse relative du solveur. L'analyse en
**sensibilités différentielles** (chaque écart par rapport à sa propre
référence) est la vraie mesure de validation :

| Sensibilité | DRAGON | OpenMC | Écart relatif |
|---|---|---|---|
| Enrichissement 3 → 5 %w | +8 917 pcm | +8 683 pcm | 234 pcm (2,7 %) |
| Doppler 600 → 900 K | −1 175 pcm | −1 100 pcm | 75 pcm (6 %) |
| Eau 715 → 690 kg/m³ | −647 pcm | −628 pcm | 19 pcm (3 %) |

Les trois tendances sont reproduites à quelques pourcents près, sans aucun
bruit statistique et à ~10 s par point contre ~260 s pour OpenMC. Le solveur
déterministe est donc validé comme substitut « physique » pour les balayages
paramétriques ; l'écart absolu aux bibliothèques doit être recalibré si une
valeur absolute est requise.

## Limites et perspectives

- une température par anneau (pas de profil radial *interne* à l'anneau ; le
  profil EF k(T) dans le combustible reste une perspective) ;
- densités imposées par l'utilisateur : pas de combustion (pas d'évolution des
  isotopes) ni de retour thermohydraulique ;
- mono-maille 2D (X-Y) : la dimension axiale est moyennée (pas de couplage
  axial ni de maille multiple) ;
- perspectives : profil EF k(T), remplacement d'OpenMC par DRAGON dans la
  chaîne « C » du benchmark (suppression du plancher statistique).

L'option `"dragon"` dans les choix `--neutronique` du DOE est réalisée
(Phase 3) : campagne de 64 cas fv/4 anneaux (`runs/doe_dragon.h5`, ~15 s/cas,
keff 1,314–1,408), réutilisée par `benchmark/run_benchmark.py` comme
référence physique déterministe des métamodèles.
