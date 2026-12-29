"""Génération et stockage des données d'entraînement.

- `doe` : plan d'expériences reproductible dans θ ;
- `recording` : `LoggingSolver` (journalise chaque appel) et `run_case`
  (boucle couplée complète pour un θ) ;
- `store` : `CaseStore` (écriture HDF5) et `Dataset` (lecture).
"""
from .doe import sample_theta
from .recording import LoggingSolver, run_case
from .store import CaseStore, Dataset

__all__ = ["sample_theta", "LoggingSolver", "run_case", "CaseStore", "Dataset"]
