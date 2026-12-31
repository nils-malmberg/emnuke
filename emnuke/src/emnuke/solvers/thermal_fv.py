"""Conduction radiale 1D dans un crayon — volumes finis avec k(T) UO₂.

Remplace la version analytique à conductivité constante (`thermal_1d.py`,
conservée telle quelle pour les comparaisons) par un solveur en volumes finis
centrés sur cellule, en coordonnées cylindriques :

    (1/r) d/dr ( r k(T) dT/dr ) + q''' / k = 0    dans le combustible
    (1/r) d/dr ( r k dT/dr ) = 0                  dans le jeu et la gaine

Physique identique au solveur analytique :

- génération volumique uniforme q''' = P' / (π r_fuel²) dans la pastille ;
- jeu traité en conductance de surface h_gap (entre la surface du combustible
  et l'âme interne de la gaine) ;
- condition de Dirichlet en surface externe de gaine : T = t_clad_outer_k.

Différences avec l'analytique :

- la conductivité du combustible suit k(T) (corrélation de Fink 2002, UO₂
  95 % TD — voir `uoh2.py`) ; k étant température-dépendant, le système est
  résout par substitution successive (Picard sur T, quelques itérations,
  tolérance `tol_k`) ;
- le maillage radial est explicite (`n_fuel_cells` + `n_clad_cells`
  cellules) ; à conductivité constante et maillage fin, le solveur récupère
  la solution analytique (test de conformité).

Mêmes entrées que `ThermalRodSolver`, plus `ring_temperatures` en sortie :
le solveur s'injecte directement dans la boucle de Picard. Les températures
moyennes par anneaux concentriques (Phase 2 — couplage 2D neutronique ↔
thermique) sont agrégées depuis le profil résolu, sans solve supplémentaire ;
la méthode `ring_temperatures` fournit en outre un nombre d'anneaux quelconque.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import Fields, Solver
from .uoh2 import conductivity_uo2


@dataclass(frozen=True)
class FVRodParams:
    """Géométrie et maillage du crayon pour le solveur volumes finis.

    Rayons identiques à `RodParams` (géométrie emnuke figée) ; la gaine est
    en zircaloy (k ≈ 17 W·m⁻¹·K⁻¹, constante — pas de corrélation k(T) ici).
    """

    r_fuel_m: float = 4.1e-3
    r_clad_in_m: float = 4.18e-3
    r_clad_out_m: float = 4.75e-3
    k_clad_w_m_k: float = 17.0
    h_gap_w_m2_k: float = 5000.0
    #: cellules du maillage radial (combustible, gaine)
    n_fuel_cells: int = 24
    n_clad_cells: int = 6
    #: boucle de substitution successive sur k(T)
    max_iter: int = 60
    tol_k: float = 1e-6
    #: anneaux concentriques du combustible pour `ring_temperatures`
    #: (Phase 2 : un matériau UO₂ par anneau côté neutronique)
    n_rings: int = 1


class ThermalFVSolver(Solver):
    """Conduction radiale stationnaire, volumes finis cylindriques, k(T) Fink.

    Entrées : `linear_power_w_m` (P' [W/m] par nœud axial), `t_clad_outer_k`
    (T en surface externe de gaine [K]). Sorties : `t_fuel_avg_k` (moyenne
    volumique du combustible), `t_fuel_center_k` (axe) et `ring_temperatures`
    (n_nodes, n_rings) — températures moyennes par anneaux concentriques,
    entrée du couplage 2D neutronique ↔ thermique.
    """

    name = "thermal_rod_fv"
    inputs = ("linear_power_w_m", "t_clad_outer_k")
    outputs = ("t_fuel_avg_k", "t_fuel_center_k", "ring_temperatures")

    def __init__(self, params: FVRodParams | None = None):
        self.params = params or FVRodParams()
        if self.params.n_fuel_cells < 2 or self.params.n_clad_cells < 2:
            raise ValueError(
                "n_fuel_cells et n_clad_cells doivent être ≥ 2 "
                "(conductances internes requises)"
            )
        if not 1 <= self.params.n_rings <= self.params.n_fuel_cells:
            raise ValueError(
                f"n_rings doit être dans [1, {self.params.n_fuel_cells}], "
                f"reçu {self.params.n_rings}"
            )
        self._build_mesh()

    # ------------------------------------------------------------------ maillage
    def _build_mesh(self) -> None:
        """Précalcule rayons de faces, centres et volumes par unité de longueur."""
        p = self.params
        nf, nc = p.n_fuel_cells, p.n_clad_cells
        # combustible : faces 0, Δ, …, r_fuel (Δ = r_fuel/nf)
        self._rf = np.linspace(0.0, p.r_fuel_m, nf + 1)
        self._cf = 0.5 * (self._rf[:-1] + self._rf[1:])  # centres cellules
        self._vf = np.pi * (self._rf[1:] ** 2 - self._rf[:-1] ** 2)  # par mètre
        # gaine : faces r_clad_in, …, r_clad_out
        self._rc = np.linspace(p.r_clad_in_m, p.r_clad_out_m, nc + 1)
        self._cc = 0.5 * (self._rc[:-1] + self._rc[1:])
        self._df = self._rf[1] - self._rf[0]  # pas radial combustible
        self._dc = self._rc[1] - self._rc[0]  # pas radial gaine
        # conductances géométriques (sans k) : G = 2π r_face / distance
        self._gf_geo = 2.0 * np.pi * self._rf[1:-1] / self._df
        self._gc_geo = 2.0 * np.pi * self._rc[1:-1] / self._dc
        self._gb_geo = 2.0 * np.pi * p.r_clad_out_m / (0.5 * self._dc)
        # résistances de demi-cellules et du gap, de part et d'autre de
        # l'interface combustible → gaine (entre centres de cellules)
        self._r_half_fuel = 0.5 * self._df / (2.0 * np.pi * p.r_fuel_m)
        self._r_half_clad = 0.5 * self._dc / (2.0 * np.pi * p.r_clad_in_m)
        self._r_gap = 1.0 / (2.0 * np.pi * p.r_fuel_m * p.h_gap_w_m2_k)
        # matrice d'agrégation volumique des anneaux du combustible
        self._ring_w = self._ring_weights(p.n_rings)

    # ---------------------------------------------------- agrégation anneaux
    def _ring_weights(self, n_rings: int) -> np.ndarray:
        """Poids volumiques (n_fuel_cells, n_rings) pour agréger un profil.

        Colonne r : volume des cellules combustibles dont le centre tombe dans
        l'anneau [r·r_fuel/n_rings, (r+1)·r_fuel/n_rings], normalisé (la
        somme d'une colonne vaut 1 → moyenne volumique de l'anneau).
        """
        edges = np.linspace(0.0, self.params.r_fuel_m, n_rings + 1)
        ring_of = np.clip(
            np.searchsorted(edges, self._cf, side="right") - 1, 0, n_rings - 1
        )
        w = np.where(
            ring_of[:, None] == np.arange(n_rings)[None, :],
            self._vf[:, None],
            0.0,
        )
        return w / w.sum(axis=0)

    # ------------------------------------------------------------------- solve
    def _solve_one(self, q_lw_m: float, t_co: float):
        """Un crayon → (t_avg, t_center, profil T par centre de cellule).

        Substitution successive sur k(T) : on linéarise avec le k de
        l'itération courante, on résout le système tridiagonal (assemble
        densement — quelques dizaines d'inconnues), on met à jour T jusqu'à
        `tol_k`.
        """
        p = self.params
        nf, nc = p.n_fuel_cells, p.n_clad_cells
        n = nf + nc
        q3 = q_lw_m / (np.pi * p.r_fuel_m**2)  # génération volumique [W/m³]
        src = q3 * self._vf  # [W/m] par cellule combustible

        t = np.full(n, float(t_co))  # estimateur initial
        kf = conductivity_uo2(t[:nf])
        for _ in range(p.max_iter):
            # conductances aux faces (k̄ arithmétique des deux cellules)
            gf = self._gf_geo * 0.5 * (kf[:-1] + kf[1:])
            gc = np.full(nc - 1, self._gc_geo * p.k_clad_w_m_k)
            # interface combustible → gaine : demi-cellule + gap + demi-cellule
            g_if = 1.0 / (
                self._r_half_fuel / kf[-1]
                + self._r_gap
                + self._r_half_clad / p.k_clad_w_m_k
            )
            gb = self._gb_geo * p.k_clad_w_m_k

            # conductances de la chaîne C[i] entre les inconnues i et i+1 :
            # cellules combustibles, interface, cellules de gaine ; la
            # dernière cellule de gaine est reliée à la paroi par gb.
            c = np.empty(n - 1)
            c[: nf - 1] = gf
            c[nf - 1] = g_if
            c[nf:] = gc

            diag = np.empty(n)
            diag[0] = -c[0]
            diag[1 : n - 1] = -(c[:-1] + c[1:])
            diag[n - 1] = -(c[n - 2] + gb)
            rhs = np.zeros(n)
            rhs[:nf] = -src
            rhs[n - 1] = -gb * float(t_co)

            a = np.diag(diag) + np.diag(c, 1) + np.diag(c, -1)
            t_new = np.linalg.solve(a, rhs)
            kf = conductivity_uo2(t_new[:nf])  # k cohérent avec T résolu
            if np.max(np.abs(t_new - t)) < p.tol_k:
                t = t_new
                break
            t = t_new

        t_avg = float(np.dot(t[:nf], self._vf) / self._vf.sum())
        # axe : profil parabolique près de l'axe, T_c = T(Δ/2) + q'''·Δ²/(16 k)
        t_center = float(t[0] + q3 * self._df**2 / (16.0 * kf[0]))
        return t_avg, t_center, t

    def run(self, inputs: Fields) -> dict[str, np.ndarray]:
        q = np.asarray(inputs["linear_power_w_m"], dtype=float)
        t_co = np.asarray(inputs["t_clad_outer_k"], dtype=float)
        n = q.size
        nf = self.params.n_fuel_cells
        t_avg = np.empty(n)
        t_center = np.empty(n)
        rings = np.empty((n, self.params.n_rings))
        for i in range(n):
            t_avg[i], t_center[i], t = self._solve_one(float(q[i]), float(t_co[i]))
            rings[i] = t[:nf] @ self._ring_w
        return {
            "t_fuel_avg_k": t_avg,
            "t_fuel_center_k": t_center,
            "ring_temperatures": rings,
        }

    # ------------------------------------------------------- profil par anneau
    def ring_temperatures(self, inputs: Fields, n_rings: int) -> np.ndarray:
        """Températures moyennes du combustible par anneaux concentriques.

        Retourne (n_nodes, n_rings) : moyenne volumique de T dans chaque
        anneau [i·r_fuel/n_rings, (i+1)·r_fuel/n_rings]. Nécessite
        `n_rings ≤ n_fuel_cells`. Sert d'entrée au couplage 2D (un matériau
        UO₂ par anneau dans OpenMC/DRAGON, avec la température de l'anneau).
        Un nombre d'anneaux différent de `params.n_rings` est possible ici
        (le solveur est refait par nœud) ; `run` fournit déjà celui des
        paramètres.
        """
        p = self.params
        if not 1 <= n_rings <= p.n_fuel_cells:
            raise ValueError(
                f"n_rings doit être dans [1, {p.n_fuel_cells}], reçu {n_rings}"
            )
        q = np.asarray(inputs["linear_power_w_m"], dtype=float)
        t_co = np.asarray(inputs["t_clad_outer_k"], dtype=float)
        w = self._ring_weights(n_rings)
        out = np.empty((q.size, n_rings))
        for i in range(q.size):
            _, _, t = self._solve_one(float(q[i]), float(t_co[i]))
            out[i] = t[: p.n_fuel_cells] @ w
        return out