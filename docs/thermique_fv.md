# Thermique radiale à k(T) : volumes finis (`thermal_rod_fv`)

## Motivation

La conduction radiale analytique ([Méthode](methode.md)) suppose des
conductivités **constantes** ($k_{\text{carburant}} = 3{,}0\ \text{W·m}^{-1}\text{·K}^{-1}$).
Or celle de l'UO₂ varie d'un facteur ≈ 3,7 sur la plage d'exploitation
(≈ 7,6 W·m⁻¹·K⁻¹ à 300 K → ≈ 2,1 vers 2000 K). Le solveur
`ThermalFVSolver` (nom `thermal_rod_fv`) résout le même problème en
**volumes finis** avec la conductivité $k(T)$ de la corrélation de Fink
(2002), et fournit en bonus les **températures par anneaux concentriques** —
entrée du couplage 2D neutronique ↔ thermique (Phase 2).

## Conductivité de l'UO₂ — corrélation de Fink (2002)

Référence : J. K. Fink, « Thermophysical Properties of LWR Fuel Materials »
(rapport INSC) — corrélation recommandée par ORNL/TM-2000-351, IAEA
TECDOC-1496 et MATPRO. Plage de validité 298–3120 K, incertitude ± 10 %
(298–2000 K), ± 20 % au-delà.

Pour l'UO₂ à **100 % de densité théorique** (TD), $t = T/1000$ :

$$
k_0(T) = \frac{115{,}8}{7{,}5408 + 17{,}692\,t + 3{,}6142\,t^2}
+ 7410{,}5\, t^{-5/2} e^{-16{,}35/t}
\qquad [\text{W·m}^{-1}\text{·K}^{-1}]
$$

(terme réticulaire + terme ambipolaire petit-polaron). Le combustible emnuke
($\rho = 10{,}4\ \text{g·cm}^{-3}$, $\rho_{\text{TD}} \approx 10{,}97$) est à
≈ 94,8 % TD : la courbe **95 % TD** s'applique directement (écart < 1 %),
obtenu en divisant les coefficients par 1,158 :

$$
k_{95}(T) = \frac{100}{7{,}5408 + 17{,}692\,t + 3{,}6142\,t^2}
+ 6400\, t^{-5/2} e^{-16{,}35/t}
$$

Le minimum (≈ 2,06 W·m⁻¹·K⁻¹ vers 2000 K) est suivi d'une **remontée** sous
l'effet du terme ambipolaire. Valeurs de contrôle (tableau IAEA TECDOC-1496,
95 % TD) et écarts de la corrélation implantée (`solvers/uoh2.py`) :

| $T$ [K] | 298,15 | 600 | 900 | 1200 | 1500 | 1800 | 2000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $k_{\text{IAEA}}$ | 7,61 | 5,14 | 3,79 | 2,95 | 2,41 | 2,12 | 2,06 |
| écart | +0,03 % | −0,01 % | −0,02 % | −0,06 % | +0,08 % | +0,20 % | +0,06 % |

## Discrétisation en volumes finis

Coordonnées cylindriques, maillage **centré sur cellule** (24 cellules
combustible + 6 cellules gaine par défaut), génération volumique uniforme
$q''' = P'/(\pi r_{\text{fuel}}^2)$ dans la pastille :

$$
\frac{1}{r} \frac{d}{dr}\left( r\, k(T) \frac{dT}{dr} \right)
+ \frac{q'''}{k} = 0 \quad \text{(combustible)}, \qquad
\frac{1}{r} \frac{d}{dr}\left( r\, k \frac{dT}{dr} \right) = 0
\quad \text{(jeu, gaine)}
$$

- conductances de face $G = 2\pi r_{\text{face}}\, \bar k / \Delta r$ avec
  $\bar k$ moyenne des conductivités des deux cellules voisines ;
- **jeu** : conductance de surface $h_{\text{gap}} = 5000\ \text{W·m}^{-2}\text{·K}^{-1}$
  entre la surface du combustible et l'âme interne de gaine ;
- **Dirichlet** en surface externe de gaine : $T = T_{\text{gaine,ext}}$ ;
- $k_{\text{gaine}} = 17\ \text{W·m}^{-1}\text{·K}^{-1}$ (zircaloy, constante).

$k$ dépendant de $T$, le système non linéaire est résolu par **substitution
successive** (Picard sur $T$) : on linéarise avec le $k$ de l'itération
courante, on résout le système tridiagonal (assemblé densement — quelques
dizaines d'inconnues), on met à jour jusqu'à $\lVert \Delta T \rVert_\infty <
10^{-6}$ K. La conductivité est toujours évaluée en la température **résolue**
(cohérence $k \leftrightarrow T$).

Température au centre : correction parabolique du premier intervalle,

$$
T_{\text{centre}} = T(\Delta r/2) + \frac{q''' \Delta r^2}{16\, k(T_0)}
$$

Le schéma est **conservatif par construction** (forme flux) : la puissance
linéique entrante égale le flux conductif franchissant la surface externe de
gaine au niveau machine (test `test_conversation_energie`).

## Validations

1. **Points IAEA** : corrélation reproduite à ± 0,2 % (tableau ci-dessus) ;
2. **Conformité analytique** : à $k = 3{,}0$ constant (monkeypatch), le FV
   récupère `ThermalRodSolver` — erreur relative max sur
   $T_{\text{avg}}$ : $4{,}3\times10^{-4}$ (24 cellules),
   $1{,}1\times10^{-4}$ (48), $2{,}7\times10^{-5}$ (96) ;
3. **Monotonie radiale** : $T$ strictement décroissante du centre vers la
   paroi (génération uniforme, $k > 0$) ;
4. **Conservation de l'énergie** : solde $< 10^{-10}$ sur $P'$ ;
5. **Convergence de Picard** : doubler `max_iter` ne change pas la solution
   ($< 10^{-10}$).

Aux conditions nominales (65 kW, 0,30 kg/s, 565 K), le combustible est plus
frais qu'avec $k = 3{,}0$ constant — $k(T) \approx 3{,}5$–$3{,}8$ aux
températures atteintes :

| solveur | $\bar T_{\text{carburant}}$ | $T_{\text{centre}}$ |
| --- | --- | --- |
| analytique ($k = 3{,}0$) | 984,7 K | 1220,2 K |
| volumes finis ($k(T)$ Fink) | 930,5 K | 1133,3 K |

## Températures par anneaux (entrée du couplage 2D)

`ring_temperatures(inputs, n_rings)` retourne `(n_nœuds, n_anneaux)` : la
moyenne volumique de $T$ dans chaque anneau
$[i\, r_{\text{fuel}}/n,\ (i{+}1)\, r_{\text{fuel}}/n]$. Propriétés vérifiées
par les tests : $n = 1$ redonne $\bar T_{\text{carburant}}$ ; la moyenne
pondérée par les volumes d'anneaux redonne $\bar T_{\text{carburant}}$ ;
profil décroissant vers l'axe. C'est l'entrée du couplage 2D (Phase 2) : un
matériau UO₂ **par anneau** dans OpenMC/DRAGON, avec la température de
l'anneau.

```python
from emnuke.solvers import ThermalFVSolver

fv = ThermalFVSolver()
anneaux = fv.ring_temperatures(
    {"linear_power_w_m": q, "t_clad_outer_k": t_co}, n_rings=4
)  # (n_nœuds, 4) : T moyenne par anneau, du centre vers l'extérieur
```

## Intégration dans la chaîne

- `build_solvers(theta, thermal="fv")` (défaut `"analytique"` conservé —
  rétrocompatibilité des jeux de données commités) ; `run_case(...,
  thermal="fv")` idem ;
- `build_chain` accepte indifféremment `thermal_rod_1d` ou `thermal_rod_fv`
  (un seul des deux dans le jeu) ;
- `CalibratedPhysics(fuel_k_model="fink")` : la baseline physique réduit peut
  elle aussi utiliser $k(T)$ (évaluée en la température moyenne du pas
  précédent — point fixe retardé) ; le défaut `"const"` reproduit les
  résultats jouet commités.

Coût : ≈ 0,03 s pour 20 nœuds axial × boucle de Picard complète (≈ 30 appels)
— négligeable devant la neutronique.