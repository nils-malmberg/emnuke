# Architecture

## Arborescence

```text
emnuke/                        racine git
├── mkdocs.yml                 ce site
├── docs/                      la documentation
├── benchmark/
│   ├── generate_data.py       DOE → boucles couplées → HDF5
│   ├── run_benchmark.py       benchmark M vs C (candidats, métriques, JSON)
│   └── patch_extra_attrs.py   patche a posteriori les attributs d'un jeu HDF5
├── emnuke/                    projet Python (layout src)
│   ├── pyproject.toml
│   ├── README.md
│   ├── src/emnuke/
│   │   ├── operating.py       θ, THETA_BOUNDS, build_solvers
│   │   ├── solvers/           channel_1d, thermal_1d, toy_neutronics,
│   │   │                      openmc_solver, base (contrat Solver)
│   │   ├── coupling/          picard.py : CoupledLoop, CoupledResult
│   │   ├── datasets/          doe, recording (LoggingSolver, run_case),
│   │   │                      store (CaseStore, Dataset)
│   │   └── metamodels/        gp, pce, mlp, baselines, physics, pinn,
│   │                          multiphysics, pipeline
│   ├── tests/                 pytest (solveurs, couplage, données, MV, bench)
│   └── examples/              run_pin, run_pin_openmc, seed_dispersion
├── runs/                      jeux HDF5 + résultats JSON (gitignorés)
└── tests/openmc/              scratch OpenMC (hors projet)
```

## Flux de données

```text
                 benchmark/generate_data.py
                 ┌──────────────────────────────┐
   DOE (θ) ────▶ │ run_case : Picard journalisé │────▶ runs/doe_*.h5
                 └──────────────────────────────┘         │
                                                          │
        ┌─────────────────────────────────────────────────┤
        │                                                 │
  paires d'appels (X→Y)              états convergés (θ→122/143/202/223)
  par solveur                                          │
        │                                    ┌──────────┴──────────┐
        ▼                                    ▼                     ▼
  chaîne « C » : MV par solveur     MV « M » multiphysique   CalibratedPhysics
  rejouée en Picard                 (θ → état, ACP si GP/PCE)  (sans ML)
        │                                    │                     │
        └────────────────┬───────────────────┘                     │
                         ▼                                         │
              benchmark/run_benchmark.py ◀──────────────────────────┘
              rel-L2 global/par champ, keff, bilans P et h,
              Picard (convergence, itérations), coûts,
              courbes d'apprentissage, extrapolation → JSON
```

## Principes de conception

1. **Contrat unique `Solver`** : `inputs` / `outputs` (noms de champs) +
   `run(inputs) -> outputs`. Un métamodèle *est* un solveur : la boucle de
   Picard (`CoupledLoop`) est indifferent au fait d'appeler de la physique ou
   du ML.
2. **Relaxation sur la puissance** : le point fixe est appliqué sur
   `linear_power_w_m` (seul champ relaxé) ; les autres champs sont réécrits à
   chaque itération.
3. **Journalisation pendant l'entraînement** : les paires d'entraînement des
   MV mono-physiques proviennent des trajectoires de Picard, pas d'un échantillon
   a posteriori — chaque solveur est donc évalué là où la chaîne C l'utilise
   réellement.
4. **Reproductibilité** : graines fixes partout (DOE, splits, modèles) ;
   BLAS mono-thread dans le benchmark (le fit GP est 4× plus rapide et
   déterministe).
5. **Garde-fous physiques** : le domaine de validité est borné par la
   physique (régime sous-refroidi), pas par la commodité numérique ; le
   solveur de canal lève une erreur explicite hors domaine.
