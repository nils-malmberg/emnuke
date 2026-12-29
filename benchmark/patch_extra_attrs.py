"""Écrit (ou remplace) l'attribut `extra_attrs` d'un fichier de jeu HDF5.

Utile pour les jeux générés avant l'introduction de la traçabilité des
réglages OpenMC : le benchmark relit `extra_attrs["openmc_kwargs"]` afin de
réutiliser la même statistique Monte Carlo pour la référence d'extrapolation.

Exemple :

    python benchmark/patch_extra_attrs.py runs/doe_openmc.h5 \
        '{"openmc_kwargs": {"particles": 6000, "batches": 160,
                            "inactive": 60, "threads": 2}}'
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py


def main() -> None:
    ap = argparse.ArgumentParser(description="Patche les attributs d'un jeu HDF5.")
    ap.add_argument("h5", type=Path, help="fichier HDF5 du jeu (existant)")
    ap.add_argument("attrs", type=json.loads, help="attributs JSON à écrire")
    args = ap.parse_args()

    with h5py.File(args.h5, "a") as f:
        f.attrs["extra_attrs"] = json.dumps(args.attrs)
        print("extra_attrs écrit :", f.attrs["extra_attrs"])


if __name__ == "__main__":
    main()