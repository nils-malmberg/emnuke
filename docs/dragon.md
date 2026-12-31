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
| `LIBRARY2` | `USS` | auto-écrantage par sous-groupes, `TRAN PASS 3 GRMIN 52` |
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
  référence APOLLO/ASSBLY (`Mix_UOX.c2m`) ; il ne joue aucun rôle dans k.

## Solveur `emnuke`

`emnuke.solvers.DragonSolver` suit le contrat `Solver` existant (même pattern
que `OpenMCSolver`) : 4 entrées scalaires (`t_fuel_avg_k`,
`t_clad_outer_k`, `t_coolant_k`, `rho_coolant_kg_m3`), une sortie (`keff`).
`DragonConfig` (dataclass figée) porte la géométrie, les matériaux, la
bibliothèque et les chemins d'installation.

Contrat d'exécution par sous-processus :

1. répertoire de run `call_NNNNN/` : symlink `DLIB_295` (400 Mo, non copiée),
   copies de `assertS.c2m`/`assertV.c2m`, script `.x2m` ;
2. **nettoyage préalable** des résidus CLE (`*_DUMMY`, `_main*`, `*.o2m`) :
   un run échoué laisse un `_DUMMY` obsolète et `kdiop_c` refuse alors
   d'écraser un fichier existant (`open error 0`) — piège résolu ;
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
