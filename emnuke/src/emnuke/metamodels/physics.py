"""Modèle physique réduit calibré (« physics baseline » du benchmark).

Pas d'apprentissage sur les simulations : la structure est celle des solveurs
analytiques (bilan d'enthalpie axial, Dittus-Boelter, conduction radiale),
mais les propriétés de l'eau sont **linéarisées une fois pour toutes** sur la
boîte d'exploitation (rho(T), cp(T), mu(T), h(T) approchés par polynômes
ajustés sur IAPWS-97). Le modèle tient alors dans quelques itérations de point
fixe sans appel IAPWS — utile comme référence « modèle physique simple vs
métamodèle multiphysique ».

Il reproduit le jouet (neutronique toy) : même forme axiale en cosinus, même
loi keff linéaire. Les constantes de contre-réaction sont celles du jouet.

La conductivité du combustible est soit constante (`fuel_k_model="const"`,
k = 3,0 W·m⁻¹·K⁻¹, chaîne historique), soit la courbe k(T) de Fink 2002
(`"fink"`, UO₂ 95 % TD — même corrélation que le solveur volumes finis
`thermal_rod_fv`) ; dans ce dernier cas k est évaluée en la température
moyenne du pas précédent (point fixe retardé dans la boucle externe).
"""
from __future__ import annotations

from math import log, pi

import numpy as np

from .base import Metamodel
from ..operating import THETA_NAMES
from ..solvers.uoh2 import conductivity_uo2


class CalibratedPhysics(Metamodel):
    """θ → état convergé, par modèle réduit calibré sur IAPWS (pas de ML)."""

    def __init__(
        self,
        pressure_mpa: float = 15.5,
        height_m: float = 3.66,
        pitch_m: float = 0.0126,
        rod_diameter_m: float = 0.0095,
        n_nodes: int = 20,
        # anneaux de combustible du champ ring_temperatures (1 = mono-anneau :
        # chaque anneau reproduit la moyenne surfacique, contrat des solveurs)
        n_rings: int = 1,
        # géométrie crayon (identiques à RodParams)
        r_fuel_m: float = 4.1e-3,
        r_clad_in_m: float = 4.18e-3,
        r_clad_out_m: float = 4.75e-3,
        k_fuel_w_m_k: float = 3.0,
        k_clad_w_m_k: float = 17.0,
        h_gap_w_m2_k: float = 5000.0,
        # conductivité combustible : "const" (k_fuel_w_m_k) ou "fink" (k(T))
        fuel_k_model: str = "const",
        # constantes neutroniques du jouet
        rho_ref: float = 720.0,
        t_fuel_ref_k: float = 900.0,
        alpha_rho: float = 0.8,
        doppler_per_k: float = -3e-5,
        moderator_coeff: float = 0.25,
        keff_per_enrichment_pct: float = 0.01,
        enrichment_ref_pct: float = 3.0,
        n_iterations: int = 30,
        **kwargs,
    ):
        self.pressure_mpa = pressure_mpa
        self.height_m = height_m
        self.pitch_m = pitch_m
        self.rod_diameter_m = rod_diameter_m
        self.n_nodes = n_nodes
        self.n_rings = n_rings
        self.r_fuel_m = r_fuel_m
        self.r_clad_in_m = r_clad_in_m
        self.r_clad_out_m = r_clad_out_m
        self.k_fuel_w_m_k = k_fuel_w_m_k
        self.k_clad_w_m_k = k_clad_w_m_k
        self.h_gap_w_m2_k = h_gap_w_m2_k
        if fuel_k_model not in ("const", "fink"):
            raise ValueError(
                f"fuel_k_model inconnu : {fuel_k_model!r} (attendu 'const' ou 'fink')"
            )
        self.fuel_k_model = fuel_k_model
        self.rho_ref = rho_ref
        self.t_fuel_ref_k = t_fuel_ref_k
        self.alpha_rho = alpha_rho
        self.doppler_per_k = doppler_per_k
        self.moderator_coeff = moderator_coeff
        self.keff_per_enrichment_pct = keff_per_enrichment_pct
        self.enrichment_ref_pct = enrichment_ref_pct
        self.n_iterations = n_iterations
        self.input_fields = tuple(THETA_NAMES)
        self._calibrate()
        super().__init__(**kwargs)

    # ------------------------------------------------- calibration eau (IAPWS)
    def _calibrate(self) -> None:
        """Ajuste rho(T), cp(T), mu(T), k(T), h(T) sous la saturation.

        La grille s'arrête juste sous Tsat(P) : au-delà, IAPWS bascule sur la
        branche vapeur et les polynômes seraient hors sujet. La boîte θ reste
        sous-refroidie (marge ≈ 4 K au pire coin), la calibration couvre donc
        tout le domaine d'itération.
        """
        from iapws import IAPWS97

        t_sat = float(IAPWS97(P=self.pressure_mpa, x=0.0).T)
        t_lo, t_hi = 540.0, t_sat - 1.5
        t_grid = np.linspace(t_lo, t_hi, 171)
        rho, cp, mu, h, k = [], [], [], [], []
        for t in t_grid:
            w = IAPWS97(P=self.pressure_mpa, T=t)
            rho.append(w.rho)
            cp.append(w.cp)
            mu.append(w.mu)
            h.append(w.h)
            k.append(w.k)
        self._t_grid = t_grid
        self._rho_poly = np.polyfit(t_grid, rho, 3)
        self._cp_poly = np.polyfit(t_grid, cp, 3)
        self._mu_poly = np.polyfit(t_grid, np.log(mu), 3)  # log(mu) cubique
        self._k_poly = np.polyfit(t_grid, k, 3)
        self._h_poly = np.polyfit(t_grid, h, 4)
        # h(T) strictement croissant → inversion par interpolation
        self._h_grid = np.polyval(self._h_poly, t_grid)
        # erreurs d'approximation (diagnostic)
        self.rho_fit_error = float(
            np.max(np.abs(np.polyval(self._rho_poly, t_grid) - rho) / rho)
        )
        self.h_fit_error_kj_kg = float(
            np.max(np.abs(np.polyval(self._h_poly, t_grid) - h))
        )

    # ------------------------------------------------------------------ prédiction
    def predict(self, X: np.ndarray) -> np.ndarray:
        """X : (n, 4) θ → (n, D) champs convergés aplatifiés (ordre de fit)."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        rows = [self._one(theta) for theta in X]
        return np.array(rows)

    def _one(self, theta: np.ndarray) -> np.ndarray:
        """Un θ → vecteur de sorties, dans l'ordre alphabétique des champs
        convergés (enthalpy, keff, linear_power, rho, ring_temperatures,
        t_clad_outer, t_coolant, t_fuel_avg, t_fuel_center) — même ordre que
        `Dataset.converged_matrix`. `ring_temperatures` : (n, n_rings), chaque
        anneau valant la moyenne surfacique (solveurs mono-anneau par défaut).
        """
        power, mdot, t_in, enrichment = theta[:4]
        n = self.n_nodes
        dz = self.height_m / n
        z = (np.arange(n) + 0.5) / n
        cos_shape = np.cos(np.pi * (z - 0.5))

        area = self.pitch_m**2 - pi * self.rod_diameter_m**2 / 4.0
        d_h = 4.0 * area / (pi * self.rod_diameter_m)
        g = mdot / area  # flux massique (kg/m²/s)

        h_in = float(np.interp(t_in, self._t_grid, np.polyval(self._h_poly, self._t_grid)))
        t_cool = np.full(n, t_in)
        rho = np.full(n, float(np.polyval(self._rho_poly, t_in)))
        q = np.full(n, power / self.height_m)
        # estimateur initial pour k(T) Fink (point fixe retardé)
        t_avg_prev = np.full(n, self.t_fuel_ref_k)

        for _ in range(self.n_iterations):
            # 1) forme axiale de la puissance : cosinus × densité du modérateur
            shape = cos_shape * (rho / self.rho_ref) ** self.alpha_rho
            q = power * shape / (shape.sum() * dz)

            # 2) enthalpie axiale → température eau (inversion h(T))
            dh = q * dz / mdot / 1e3  # kJ/kg par maille
            h_out = h_in + np.cumsum(dh)
            h_mid = h_out - dh / 2.0
            t_cool = np.interp(h_mid, self._h_grid, self._t_grid)
            rho = np.polyval(self._rho_poly, t_cool)

            # 3) paroi : Dittus-Boelter avec mu(T), cp(T), k(T) linéarisés
            mu = np.exp(np.polyval(self._mu_poly, t_cool))
            cp = np.polyval(self._cp_poly, t_cool)
            k_w = np.polyval(self._k_poly, t_cool)
            re = g * d_h / mu
            pr = mu * cp * 1e3 / k_w
            nu = 0.023 * re**0.8 * pr**0.4
            htc = nu * k_w / d_h
            flux = q / (pi * self.rod_diameter_m)  # W/m² local (comme le solveur)
            t_wall = t_cool + flux / htc

            # 4) conduction radiale (formules analytiques du solveur) ;
            #    k combustible constante ou k(T) Fink (95 % TD, plage 298–3120 K)
            dt_clad = q * log(self.r_clad_out_m / self.r_clad_in_m) / (2 * pi * self.k_clad_w_m_k)
            dt_gap = q / (2 * pi * self.r_fuel_m * self.h_gap_w_m2_k)
            t_surf = t_wall + dt_clad + dt_gap
            if self.fuel_k_model == "fink":
                # k(T) évaluée par nœud (tableau), point fixe retardé
                k_f = conductivity_uo2(np.clip(t_avg_prev, 298.15, 3120.0))
            else:
                k_f = self.k_fuel_w_m_k
            t_center = t_surf + q / (4 * pi * k_f)
            t_avg = t_surf + q / (8 * pi * k_f)
            t_avg_prev = t_avg

            # 5) keff : mêmes coefficients que le jouet
            keff = (
                1.0
                + self.doppler_per_k * (t_avg.mean() - self.t_fuel_ref_k)
                + self.moderator_coeff * (rho.mean() - self.rho_ref) / self.rho_ref
                + self.keff_per_enrichment_pct * (enrichment - self.enrichment_ref_pct)
            )

        return np.concatenate(
            [
                [float(h_out[-1])],  # enthalpy_outlet_kj_kg
                [float(keff)],
                q,
                rho,
                np.repeat(t_avg[:, None], self.n_rings, axis=1).ravel(),  # ring_temperatures
                t_wall,
                t_cool,
                t_avg,
                t_center,
            ]
        )

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "CalibratedPhysics":
        """Pas d'apprentissage : la calibration eau a lieu à la construction.

        On vérifie juste la cohérence des dimensions (et on mémorise l'ordre
        des champs si l'utilisateur ne l'a pas fixé).
        """
        Y = np.asarray(Y, dtype=float)
        if self.output_fields:
            expected = sum(int(np.prod(s)) if s else 1 for s in self.output_shapes)
            if Y.shape[1] != expected:
                raise ValueError(f"Y a {Y.shape[1]} colonnes, {expected} attendues")
        return self
