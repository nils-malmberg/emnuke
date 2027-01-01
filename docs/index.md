# emnuke

**Enriched Metamodels for Nuke simulations** — couplage multiphysique
neutronique / thermique / thermohydraulique et métamodèles pour le remplacer,
avec un benchmark comparatif.

## Le projet en une phrase

Un crayon de réacteur est simulé par une boucle de Picard entre trois solveurs
(neutronique, conduction radiale, canal thermohydraulique). La question du
projet : **un seul métamodèle multiphysique** apprenant directement
« conditions d'exploitation → état convergé » (**M**) peut-il remplacer la
**chaîne de métamodèles mono-physiques** (un par solveur, rejouée en Picard)
(**C**) — en précision, en coût et en robustesse ?

## Espace paramétrique

Seules des *conditions d'exploitation* varient ; la géométrie et le maillage
sont figés :

| Paramètre | Symbole | Bornes | Unité |
|---|---|---|---|
| Puissance par crayon | $P$ | 40 – 70 | kW |
| Débit massique par canal | $\dot m$ | 0.25 – 0.45 | kg/s |
| Température d'entrée eau | $T_{\text{in}}$ | 555 – 570 | K |
| Enrichissement U-235 | $\epsilon$ | 3 – 5 | % massique |

Les bornes sont contraintes par la physique : le solveur de canal est
**monophasique liquide** (Dittus-Boelter), donc toute la boîte doit rester en
régime sous-refroidi à 15.5 MPa (le pire coin donne une enthalpie de sortie
d'environ 1600 kJ/kg pour une saturation à ≈ 1630 kJ/kg).

## Sorties du métamodèle multiphysique

L'état convergé compte **122 grandeurs** sur le jeu jouet : 2 scalaires
($k_{\text{eff}}$, enthalpie de sortie) + 6 champs axiaux × 20 nœuds
(puissance linéaire, températures combustible/gaine/eau, densité du
réfrigérant) ; le jeu de référence OpenMC ajoute 2 grandeurs d'incertitude
(écart-type de $k_{\text{eff}}$ et de la puissance linéaire), soit 143.
Avec la thermique multi-anneaux (`thermal="fv", n_rings > 1`) s'ajoute le
champ `ring_temperatures` ($n_{\text{rings}} \times 20$), qui alimente le
profil radial de température transmis à OpenMC et à DRAGON.

## Familles de métamodèles comparées

- **M** : GP (+ ACP), chaos polynomial (+ ACP), MLP, ridge, forêts, modèle
  physique calibré, PINN (expérimental) ;
- **C** : les mêmes familles, une par solveur, rejouées dans la boucle de
  Picard ;
- Référence : la chaîne **analytique** (solveurs de référence, sans
  entraînement).

## Sommaire rapide

```bash
# générer le jeu de données (DOE latin hypercube, 512 cas)
python benchmark/generate_data.py --neutronique toy --n-cases 512 \
    --out runs/doe_toy.h5 --workers 8

# lancer le benchmark complet
python benchmark/run_benchmark.py --dataset runs/doe_toy.h5 \
    --n-train 400 --pinn --learning-curves --extrapolation
```

La Phase 3 ajoute des jeux `_fv4` (thermique volumes finis k(T) Fink, 4
anneaux radiaux) : `--thermal fv --n-rings 4` au générateur, avec comme
troisième neutronique `--neutronique dragon` (DRAGON 5.1, déterministe,
~10 s/appel). Voir [Benchmark](benchmark.md) et
[Données](donnees.md).

Aller à [Méthode](methode.md) pour les équations, [Benchmark](benchmark.md)
pour la méthodologie et les résultats.
