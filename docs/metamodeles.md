# Métamodèles

Tous les métamodèles respectent l'interface `Solver` (attributs `inputs` /
`outputs`, méthode `run(inputs)`), donc **la boucle de Picard ne change pas**
qu'on l'utilise avec des solveurs ou des métamodèles. Ils exposent en plus
`fit(X, Y)` / `predict(X)` et `save` / `load`.

Deux usages, d'où les deux candidats du benchmark :

- **chaîne « C »** : un métamodèle *mono-physique* par solveur, entraîné sur
  les paires (entrées → sorties) de **tous ses appels de Picard**
  (`Dataset.training_pairs`) ; à l'inférence, la boucle de Picard est rejouée
  avec les métamodèles à la place des solveurs ;
- **métamodèle « M »** : un seul modèle *multiphysique*,
  $\theta \mapsto \text{état convergé}$ (122 sorties), entraîné sur les états
  convergés du jeu (`Dataset.converged_matrix`).

## Familles

### Processus gaussien (`gp.GaussianProcess`)

Kriging : un GP par sortie, noyau

$$
k(x, x') = \sigma_f^2 \exp\!\left(-\frac{\lVert x - x' \rVert^2}{2\ell^2}\right)
+ \sigma_n^2 \delta_{xx'}
$$

Hyperparamètres **fixés** (pas d'optimisation de la vraisemblance marginale) :
$\ell = \sqrt{d}$ en espace standardisé (en $d = 40$ pour les solveurs
mono-physiques, $\ell = 1$ rendrait le noyau nul hors diagonal),
$\sigma_n = 10^{-6}$, $\sigma_f = 1$. Le fit est une décomposition de Cholesky
par sortie — reproductible et bon marché, utilisable dans la boucle.

Pour le candidat **M**, les 122 sorties sont d'abord réduites par **ACP**
(`multiphysics.MultiphysicsMetamodel`, scores à 99.5 % de variance) : le GP
apprenant 122 sorties indépendantes coûterait trop cher.

### Chaos polynomial (`pce.PolynomialChaos`)

$$
Y \approx \sum_{|\alpha| \le p} c_\alpha\, \Psi_\alpha(\theta)
$$

Base `PolynomialFeatures` (Legendre sous mesure uniforme) sur des entrées
recentrées/réduites dans $[-1, 1]$, degré $p = 3$ par défaut (35 termes en
$d = 4$), régularisation ridge $\alpha = 10^{-8}$. Même réduction ACP que le
GP pour le candidat M.

### MLP (`mlp.MLP`)

Perceptron multi-sorties direct (une tête par colonne de $Y$), Adam,
2 couches cachées de 64 unités, régularisation L2 $\alpha = 10^{-4}$,
2000 itérations. Entrées/sorties standardisées. Adapté au M (122 sorties) ;
utilisé aussi en C (chaque solveur a ses propres entrées/sorties).

### Baselines (`baselines`)

- `Ridge` (régression ridge $\alpha = 1$ sur entrées/sorties standardisées) —
  baseline linéaire ;
- `LinearRegression`, `RandomForest` et `ExtraTrees`
  (200 arbres, `max_features=0.5`) — baselines non linéaires sans réglage.

### Modèle physique calibré (`physics.CalibratedPhysics`)

Pas d'apprentissage : structure identique aux solveurs analytiques, mais
propriétés de l'eau linéarisées par polynômes ajustés une fois sur IAPWS-97
(cf. [Méthode](methode.md)). Répond en quelques itérations de point fixe.
C'est la référence « modèle physique simple vs métamodèle multiphysique ».

### PINN (`pinn.ConductionPINN`) — expérimental

Remplace `ThermalRodSolver` dans la chaîne C. Le réseau apprend le profil
radial **sans dimension** $u(\rho)$ :

$$
T(r) = T_{\text{surf}} + \Delta T \cdot u(\rho), \qquad
\Delta T = \frac{q}{4\pi k_{\text{fuel}}}, \quad \rho = r / r_{\text{fuel}}
$$

En substituant dans la conduction radiale on obtient une EDP à termes tous
O(1) (la non-dimensionalisation est **indispensable** : le résidu
dimensionnel vaut $O(q''') \sim 10^8$ W/m³ et fait diverger l'optimisation) :

$$
\rho\, u''(\rho) + u'(\rho) + 4\rho = 0, \qquad u(1) = 0,\; u'(0) = 0
$$

Perte = résidu PDE (pondération $w_{\text{pde}} = 1$) + données
($w_{\text{data}} = 0$ par défaut : PINN *pur*, la solution exacte
$u = 1 - \rho^2$ existant ici, l'intérêt est méthodologique). torch,
réseau 3 couches × 64, 128 points de collocation, 3000 pas Adam.

## Pipeline (`pipeline`)

| Fonction | Rôle |
|---|---|
| `configure(mm, ds, solver)` | branche le métamodèle sur un solveur (champs, formes) |
| `train_monophysics(ds, solver, kind)` | entraîne un MM sur `training_pairs(solver)` |
| `train_chain(ds, kind)` | dictionnaire {solveur → MM entraîné} |
| `build_chain(models)` | liste de solveurs/MM dans l'ordre du couplage |
| `run_chain(models, theta, ...)` | boucle de Picard avec les MM (tol 1e-6, 100 itér.) |
| `train_multiphysics(ds, kind, n_components)` | MM « M » : $\theta \mapsto$ état convergé |

`run_chain` **propage** les exceptions des solveurs/MM (dont le garde-fou
diphasique) mais ne lève pas en cas de non-convergence de Picard : il retourne
un `CoupledResult` avec `converged=False`. La non-convergence à tol=1e-6 est
un **résultat attendu du benchmark** pour la chaîne C (plancher de résidu dû
à l'erreur des MM) — elle est mesurée (fraction convergée, itérations) et pas
corrigée.

## API

=== "chaîne C"

    ```python
    from emnuke.datasets import Dataset
    from emnuke.metamodels import train_chain, run_chain
    from emnuke.operating import OperatingPoint

    ds = Dataset("runs/doe_toy.h5")
    models = train_chain(ds, kind="ridge")       # {solveur → MM entraîné}
    res = run_chain(models, OperatingPoint())    # Picard avec les MM
    print(res.converged, res.iterations)
    ```

=== "métamodèle M"

    ```python
    import numpy as np
    from emnuke.datasets import Dataset
    from emnuke.metamodels import train_multiphysics

    ds = Dataset("runs/doe_toy.h5")
    mm = train_multiphysics(ds, kind="gp")       # GP + ACP 99.5 %
    y_hat = mm.predict(np.array([[50e3, 0.40, 560.0, 3.5]]))  # (1, 122)
    ```
