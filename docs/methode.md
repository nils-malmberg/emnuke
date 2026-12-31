# Méthode : couplage multiphysique de référence

## Vue d'ensemble

Un crayon chauffé dans un canal réfrigéré à l'eau sous 15.5 MPa. Trois
solveurs sont couplés en point fixe (Picard) avec relaxation sur la puissance
linéaire :

$$
\text{neutronique} \;\longrightarrow\; q(z) \;\longrightarrow\;
\text{canal (TH)} \;\longrightarrow\; T_{\text{gaine}}(z) \;\longrightarrow\;
\text{thermique (radiale)} \;\longrightarrow\; \bar T_{\text{carburant}}(z)
\;\longrightarrow\; \text{retour neutronique}
$$

```python
from emnuke.coupling import CoupledLoop
from emnuke.operating import OperatingPoint, build_solvers

theta = OperatingPoint(power_w=65e3, mdot_kg_s=0.30, t_inlet_k=565.0,
                       enrichment_pct=3.0)
result = CoupledLoop(build_solvers(theta)).run(initial_state(theta))
```

## Boucle de Picard

À chaque itération $i$, les solveurs sont exécutés dans l'ordre et la
puissance linéaire est mise à jour par relaxation :

$$
q^{(i+1)} = (1 - w)\, q^{(i)} + w\, q_{\text{neutronique}}^{(i)},
\qquad w = 0.7
$$

Le résidu relatif et l'arrêt :

$$
r^{(i)} = \frac{\lVert q^{(i)} - q^{(i-1)} \rVert}{\lVert q^{(i-1)} \rVert}
< \varepsilon, \qquad \varepsilon = 10^{-6}
$$

Pour les solveurs **stochastiques** (OpenMC, Monte Carlo), un second régime
s'active : dès que le résidu passe sous un seuil, la puissance est moyennée
(Robbins-Monro / Welford) et l'arrêt se fait sur l'erreur-type relative
estimée sur la dispersion *réelle* des échantillons, et non sur l'incertitude
annoncée par le code de calcul :

$$
\text{SE} = \frac{s / \sqrt{n}}{\lVert \bar q \rVert} < 10^{-2}
$$

## Canal thermohydraulique 1D (`ChannelSolver`)

Bilan d'enthalpie axial (monophasique liquide, échauffement uniforme par
maille) :

$$
h_{\text{out}}(z_j) = h_{\text{in}} + \sum_{i \le j}
\frac{q_i \, \Delta z}{\dot m}, \qquad \Delta z = \frac{H}{N} = 0.183\ \text{m}
$$

Propriétés de l'eau par **IAPWS-97** à $P = 15.5$ MPa. Coefficient d'échange
par corrélation de **Dittus-Boelter** (chauffage, $Pr^{0.4}$) :

$$
\mathrm{Nu} = 0.023\, \mathrm{Re}^{0.8}\, Pr^{0.4}, \qquad
h_{\text{tc}} = \frac{\mathrm{Nu}\, k}{D_h}, \qquad
T_{\text{gaine}} = T_{\text{eau}} + \frac{q / (\pi d)}{h_{\text{tc}}}
$$

**Garde-fou de validité** : si un nœud atteint la qualité vapeur $x > 0$
(régime diphasique), le solveur lève une `ValueError` — Dittus-Boelter et le
bilan d'enthalpie monophasé n'y sont pas valides. C'est ce qui borne la boîte
d'exploitation (cf. [Données](donnees.md)).

## Conduction radiale (`ThermalRodSolver`)

Résolution **analytique** en régime permanent, conductivités constantes,
pastille / jeu / gaine :

$$
\Delta T_{\text{gaine}} = \frac{q}{2\pi k_{\text{clad}}}
\ln\frac{r_{\text{clad,out}}}{r_{\text{clad,in}}}, \qquad
\Delta T_{\text{jeu}} = \frac{q}{2\pi r_{\text{fuel}}\, h_{\text{gap}}}
$$

$$
T_{\text{centre}} = T_{\text{surf}} + \frac{q}{4\pi k_{\text{fuel}}},
\qquad
\bar T = T_{\text{surf}} + \frac{q}{8\pi k_{\text{fuel}}}
$$

où $T_{\text{surf}} = T_{\text{gaine,ext}} + \Delta T_{\text{gaine}} +
\Delta T_{\text{jeu}}$. La moyenne $\bar T$ est la **moyenne surfacique**
($T_{\text{surf}} + q/(8\pi k)$), pas la moyenne volumique — c'est elle qui
nourrit la contre-réaction Doppler du retour neutronique.

Une variante **volumes finis** avec conductivité $k(T)$ de l'UO₂ (Fink 2002,
95 % TD) et températures par anneaux est disponible
(`build_solvers(theta, thermal="fv")`) : voir
[Thermique radiale k(T)](thermique_fv.md).

## Neutronique

### Jouet (`ToyNeutronics`) — pour le pipeline complet

Forme axiale en cosinus modulée par la densité du modérateur :

$$
q(z_j) = P \cdot \frac{\phi(z_j)}{\sum_i \phi(z_i)\, \Delta z}, \qquad
\phi(z) = \cos\big(\pi (z - \tfrac12)\big)
\left(\frac{\rho}{\rho_{\text{ref}}}\right)^{\alpha_\rho}
$$

Facteur de multiplication effectif linéaire (coefficients illustratifs) :

$$
k_{\text{eff}} = 1 + \alpha_D (\bar T_{\text{carburant}} - 900)
+ \alpha_\rho \frac{\bar \rho - \rho_{\text{ref}}}{\rho_{\text{ref}}}
+ 0.01\,(\epsilon - 3)
$$

avec $\alpha_D = -3\times10^{-5}\ \text{K}^{-1}$ (Doppler) et
$\alpha_\rho = 0.25$ (modérateur). L'enrichissement $\epsilon$ ne pilote que
$c_{\text{eff}}$ dans le jouet ; dans OpenMC il change réellement la
composition du combustible.

### OpenMC (`OpenMCSolver`) — référence coûteuse

Transport de neutrons par Monte Carlo (géométrie pastille + eau, bibliothèque
de sections efficaces). Simplifications assumées : pas de bore/réflecteur
axial, O-16/H-1 seuls. La dispersion inter-graines (2–10 %) est traitée par
le moyennage de Robbins-Monro décrit ci-dessus.

### DRAGON (`DragonSolver`) — référence déterministe

Transport déterministe 2D mono-maille (probabilités de collision, sous-groupes,
JEFF-3.1.1/SHEM-295) via sous-processus CLE-2000 : ~10 s par appel sans bruit
statistique, mais écart systématique de +150 à +450 pcm vs OpenMC (bibliothèques
différentes), avec des sensibilités différentielles concordantes à 2,7–6 %.
Entrées radiales : `ring_temperatures` (une température par anneau de
combustible) ; les champs axiaux des solveurs thermique/canal sont moyennés.
`build_solvers(theta, neutronique="dragon", work_dir=...)` ; comme il ne
produit que $k_{\text{eff}}$, la boucle de Picard converge dès l'itération 1.
Détails : [DRAGON 5.1](dragon.md).

## Modèle physique réduit calibré (`CalibratedPhysics`)

Baseline « modèle physique simple vs métamodèle multiphysique » : **mêmes
équations** (bilan d'enthalpie, Dittus-Boelter, conduction radiale, jouet
neutronique), mais les propriétés de l'eau sont **linéarisées une fois pour
toutes** sur la boîte d'exploitation — $\rho(T)$, $c_p(T)$, $\mu(T)$,
$h(T)$ approchées par polynômes ajustés sur IAPWS-97. Le modèle tient alors
dans quelques itérations de point fixe, sans appel IAPWS ni apprentissage sur
les simulations. L'option `fuel_k_model="fink"` remplace la conductivité de
l'UO₂ constante par la corrélation $k(T)$ de Fink (évaluée en la température
moyenne du pas précédent) ; le défaut `"const"` reproduit les résultats
commités (voir [Thermique radiale k(T)](thermique_fv.md)).
