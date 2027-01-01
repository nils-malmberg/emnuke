"""Stockage HDF5 des cas couplés (trajectoires + états convergés).

Disposition du fichier :

    attrs        theta_names, neutronique, date, extra_attrs (optionnel)
    /theta       (n_cas, 4) — vecteurs θ
    /converged/  {champ} : (n_cas, ...) — état convergé de la boucle
    /meta/       converged_flag, iterations, n_samples, standard_error,
                 residuals (aplati + offsets), case_index (optionnel :
                 indice DOE d'origine de chaque cas, pour --resume)
    /traj/{s}/   par solveur s : offsets (n_cas+1,), iteration,
                 in/{champ} et out/{champ} (n_appels, ...)

Les champs scalaires (keff, enthalpy_outlet...) sont stockés avec une
dimension en plus (1,) ; la forme d'origine est conservée dans les attrs.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


def _shape_of(arr: np.ndarray) -> list[int]:
    return list(np.asarray(arr).shape)


def _flatten(arr: np.ndarray) -> np.ndarray:
    """Aplatit en une ligne (n=1) : scalaire → (1, 1), (20,) → (1, 20)."""
    return np.asarray(arr, dtype=float).reshape(1, -1)


class CaseStore:
    """Accumulateur de cas en mémoire, écriture HDF5 en une fois.

    Chaque cas peut porter une clé optionnelle `index` : son indice dans le
    plan d'expériences d'origine. Si (et seulement si) tous les cas la
    portent, l'indice est persisté dans `meta/case_index` — les cas peuvent
    alors être stockés dans n'importe quel ordre (p. ex. ordre de complétion
    d'un run parallèle) et une reprise `--resume` reste correcte.
    """

    def __init__(self, theta_names, neutronique: str = "toy",
                 extra_attrs: dict | None = None):
        self.theta_names = tuple(theta_names)
        self.neutronique = neutronique
        self.extra_attrs = dict(extra_attrs or {})
        self.cases: list[dict] = []

    def __len__(self) -> int:
        return len(self.cases)

    def add(self, case: dict) -> None:
        theta = np.asarray(case["theta"], dtype=float).ravel()
        if theta.shape != (len(self.theta_names),):
            raise ValueError(f"theta de forme {theta.shape} inattendu")
        self.cases.append(case)

    # ------------------------------------------------------------------ écriture
    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.cases:
            raise ValueError("aucun cas à enregistrer")

        # écriture atomique : on remplit un fichier temporaire puis on le
        # renomme — un run interrompu en pleine sauvegarde ne corrompt pas
        # le point de contrôle précédent
        tmp = path.with_name(path.name + ".tmp")
        with h5py.File(tmp, "w") as f:
            f.attrs["theta_names"] = json.dumps(list(self.theta_names))
            f.attrs["neutronique"] = self.neutronique
            f.attrs["created"] = datetime.now(timezone.utc).isoformat()
            if self.extra_attrs:
                # traçabilité : réglages de génération (ex. statistique OpenMC)
                f.attrs["extra_attrs"] = json.dumps(self.extra_attrs)

            f.create_dataset("theta", data=np.array([c["theta"] for c in self.cases]))

            # --- états convergés
            conv = f.create_group("converged")
            names = sorted(self.cases[0]["converged"].keys())
            for name in names:
                data = np.stack([_flatten(c["converged"][name]) for c in self.cases])
                ds = conv.create_dataset(name, data=data)
                ds.attrs["shape"] = json.dumps(_shape_of(self.cases[0]["converged"][name]))
            f.attrs["converged_fields"] = json.dumps(names)

            # --- méta
            meta = f.create_group("meta")
            meta.create_dataset("converged_flag", data=[c["converged_flag"] for c in self.cases])
            meta.create_dataset("iterations", data=[c["iterations"] for c in self.cases])
            meta.create_dataset("n_samples", data=[c["n_samples"] for c in self.cases])
            se = [np.nan if c["standard_error"] is None else c["standard_error"] for c in self.cases]
            meta.create_dataset("standard_error", data=se)
            res_flat = [r for c in self.cases for r in c["residuals"]]
            offsets = np.concatenate([[0], np.cumsum([len(c["residuals"]) for c in self.cases])])
            meta.create_dataset("residuals", data=res_flat)
            meta.create_dataset("residuals_offsets", data=offsets)
            if all("index" in c for c in self.cases):
                # indice DOE d'origine de chaque cas (indépendant de l'ordre de
                # stockage) : reprise --resume correcte même après un run
                # parallèle où les cas se terminent dans le désordre
                meta.create_dataset(
                    "case_index",
                    data=np.array([c["index"] for c in self.cases], dtype=np.int64))

            # --- trajectoires (mêmes solveurs et champs pour tous les cas)
            traj = f.create_group("traj")
            solver_names = sorted(self.cases[0]["trajectories"].keys())
            f.attrs["solver_names"] = json.dumps(solver_names)
            for sname in solver_names:
                g = traj.create_group(sname)
                counts = [len(c["trajectories"][sname]) for c in self.cases]
                g.create_dataset("offsets", data=np.concatenate([[0], np.cumsum(counts)]))
                iters = np.concatenate(
                    [np.arange(n, dtype=int) for n in counts]
                ) if sum(counts) else np.zeros(0, dtype=int)
                g.create_dataset("iteration", data=iters)
                side_keys = {"in": "inputs", "out": "outputs"}
                for side in ("in", "out"):
                    key = side_keys[side]
                    fields = sorted(self.cases[0]["trajectories"][sname][0][key].keys())
                    sub = g.create_group(side)
                    for field in fields:
                        data = np.concatenate(
                            [
                                _flatten(call[key][field])
                                for c in self.cases
                                for call in c["trajectories"][sname]
                            ]
                        ) if sum(counts) else np.zeros((0, 1))
                        ds = sub.create_dataset(field, data=data)
                        sample = self.cases[0]["trajectories"][sname][0][key][field]
                        ds.attrs["shape"] = json.dumps(_shape_of(sample))
        # remplace le point de contrôle précédent de façon atomique
        tmp.replace(path)
        return path


class Dataset:
    """Lecture d'un fichier produit par `CaseStore` (tout en mémoire)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        with h5py.File(self.path, "r") as f:
            self.theta_names = tuple(json.loads(f.attrs["theta_names"]))
            self.neutronique = str(f.attrs["neutronique"])
            self.extra_attrs = (json.loads(f.attrs["extra_attrs"])
                                if "extra_attrs" in f.attrs else {})
            self.theta = np.array(f["theta"])
            self.converged_names = json.loads(f.attrs["converged_fields"])
            self.solver_names = json.loads(f.attrs["solver_names"])
            self._converged = {
                name: _unshape(np.array(f["converged"][name]), f["converged"][name].attrs["shape"])
                for name in self.converged_names
            }
            self._traj = {}
            for sname in self.solver_names:
                g = f["traj"][sname]
                entry = {
                    "offsets": np.array(g["offsets"]),
                    "iteration": np.array(g["iteration"]),
                    "in": {
                        k: _unshape(np.array(g["in"][k]), g["in"][k].attrs["shape"])
                        for k in g["in"]
                    },
                    "out": {
                        k: _unshape(np.array(g["out"][k]), g["out"][k].attrs["shape"])
                        for k in g["out"]
                    },
                }
                self._traj[sname] = entry
            meta = f["meta"]
            self.converged_flag = np.array(meta["converged_flag"])
            self.iterations = np.array(meta["iterations"])
            self.n_samples = np.array(meta["n_samples"])
            self.standard_error = np.array(meta["standard_error"])
            self._residuals = np.array(meta["residuals"])
            self._residuals_offsets = np.array(meta["residuals_offsets"])
            # indice DOE d'origine (None si le fichier ne le porte pas)
            self.case_index = (np.array(meta["case_index"], dtype=np.int64)
                               if "case_index" in meta else None)

    @property
    def n_cases(self) -> int:
        return self.theta.shape[0]

    def converged(self, name: str) -> np.ndarray:
        """État convergé d'un champ : (n_cas,) ou (n_cas, ...)."""
        return self._converged[name]

    def converged_matrix(self) -> tuple[np.ndarray, list[str]]:
        """Tous les champs convergés aplatités : (n_cas, D) et noms de colonnes."""
        cols, names = [], []
        for name in self.converged_names:
            arr = self._converged[name].reshape(self.n_cases, -1)
            cols.append(arr)
            names += [f"{name}[{j}]" if arr.shape[1] > 1 else name
                      for j in range(arr.shape[1])]
        return np.concatenate(cols, axis=1), names

    def residuals(self, case: int) -> np.ndarray:
        return self._residuals[self._residuals_offsets[case]:self._residuals_offsets[case + 1]]

    def trajectory_case_index(self, solver: str) -> np.ndarray:
        """Indice du cas pour chaque appel enregistré du solveur."""
        offsets = self._traj[solver]["offsets"]
        return np.repeat(np.arange(self.n_cases), np.diff(offsets))

    def trajectory(self, solver: str, side: str, field: str) -> np.ndarray:
        """Tous les appels du solveur : (n_appels, ...) pour `in` ou `out`."""
        return self._traj[solver][side][field]

    def training_pairs(self, solver: str) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
        """Paires (entrées → sorties) de tous les appels : X (m, d), Y (m, p).

        Les champs sont aplatités et concaténés dans l'ordre alphabétique.
        """
        entry = self._traj[solver]
        in_fields = sorted(entry["in"])
        out_fields = sorted(entry["out"])
        n_calls = entry["offsets"][-1]
        X = np.concatenate([entry["in"][k].reshape(n_calls, -1) for k in in_fields], axis=1)
        Y = np.concatenate([entry["out"][k].reshape(n_calls, -1) for k in out_fields], axis=1)
        return X, Y, in_fields, out_fields


def _unshape(data: np.ndarray, shape_json: str) -> np.ndarray:
    """Restitue la forme d'origine : (n, *shape) ou (n_appels, *shape)."""
    shape = json.loads(shape_json)
    if not shape:  # champ scalaire : stocké (n, 1)
        return data.reshape(data.shape[0])
    return data.reshape(data.shape[0], *shape)
