"""PINN expérimental : conduction radiale dans le combustible par réseau.

Remplace `ThermalRodSolver` dans la chaîne couplée. Le réseau apprend le
profil radial **sans dimension** u(ρ) de la température du combustible :

    T(r) = T_surface(q, t_paroi) + ΔT · u(ρ),
    ΔT = q / (4π k_fuel),   ρ = r / r_fuel ∈ [0, 1],

où T_surface (chute dans la gaine puis le jeu) est calculée par formules
analytiques. En substituant dans l'équation de conduction radiale

    k (1/r) d/dr (r dT/dr) + q''' = 0,   q''' = q / (π r_fuel²),

on obtient une EDP sans dimension, à termes tous O(1) :

    ρ u''(ρ) + u'(ρ) + 4ρ = 0,   u(1) = 0,   u'(0) = 0,

dont la solution exacte est u(ρ) = 1 − ρ². La non-dimensionalisation est
indispensable : le résidu dimensional vaut O(q''') ~ 1e8 W/m³ et rend
l'optimisation impossible (testé : perte ~1e16, divergence complète).

Conditions aux limites :
    u(1) = 0     ⇔ T(r_fuel) = T_surface(q, t_paroi)  (gaine + jeu, analytique)
    u'(0) = 0    (symétrie ; le résidu multiplié par ρ l'impose aussi en ρ = 0)

Quelques données peuvent être ajoutées (`w_data > 0`). La solution analytique
existant ici, l'intérêt est méthodologique : la structure PINN est réutilisable
pour k(T), des géométries complexes, ou comme référence « physique += ML ».

Marqué expérimental : exige torch ; entraînement plus long que les autres
familles.
"""
from __future__ import annotations

from math import log, pi

import numpy as np

from .base import Metamodel


class ConductionPINN(Metamodel):
    """(q, t_paroi) nodal → (t_fuel_avg, t_fuel_center) par PINN radial.

    `fit` et `predict` acceptent les paires nodales (n, 2) ou les paires
    aplaties (n, 40 = 20 nœuds × 2 champs) comme produites par le pipeline.

    Le réseau prend (q, t_paroi) recentrées/réduites et la coordonnée radiale
    sans dimension ŝ = 2ρ − 1 ∈ [−1, 1], et renvoie u(ρ). `predict` reconstruit
    T via la chute analytique gaine + jeu, la moyenne surfacique de u (Simpson)
    et u(0). `n_avg_radii` est arrondi à un nombre impair (intervalles pairs)
    pour la quadrature de Simpson.

    Les colonnes de Y sont lues **par nom de champ** (`output_fields`, ordre
    alphabétique) : si le jeu de données contient `ring_temperatures`
    (n_rings = 1 pour ce PINN, qui remplace le solveur mono-anneau), la
    colonne reproduit la moyenne surfacique.
    """

    def __init__(
        self,
        r_fuel_m: float = 4.1e-3,
        r_clad_in_m: float = 4.18e-3,
        r_clad_out_m: float = 4.75e-3,
        k_fuel_w_m_k: float = 3.0,
        k_clad_w_m_k: float = 17.0,
        h_gap_w_m2_k: float = 5000.0,
        hidden: int = 64,
        n_layers: int = 3,
        n_collocation: int = 128,
        n_steps: int = 3000,
        lr: float = 1e-3,
        w_pde: float = 1.0,
        w_bc: float = 1.0,
        w_data: float = 0.0,  # poids des données (0 = PINN pur)
        seed: int = 0,
        n_avg_radii: int = 9,
        max_pairs: int = 512,  # plafond de paires nodales pour la collocation
        **kwargs,
    ):
        self.r_fuel_m = r_fuel_m
        self.r_clad_in_m = r_clad_in_m
        self.r_clad_out_m = r_clad_out_m
        self.k_fuel_w_m_k = k_fuel_w_m_k
        self.k_clad_w_m_k = k_clad_w_m_k
        self.h_gap_w_m2_k = h_gap_w_m2_k
        self.hidden = hidden
        self.n_layers = n_layers
        self.n_collocation = n_collocation
        self.n_steps = n_steps
        self.lr = lr
        self.w_pde = w_pde
        self.w_bc = w_bc
        self.w_data = w_data
        self.seed = seed
        self.n_avg_radii = n_avg_radii if (n_avg_radii - 1) % 2 == 0 else n_avg_radii + 1
        self.max_pairs = max_pairs
        self.input_fields = ("linear_power_w_m", "t_clad_outer_k")
        self.output_fields = ("t_fuel_avg_k", "t_fuel_center_k")
        self.output_shapes = ((20,), (20,))
        self.net = None
        self._x_mu = None
        self._x_sd = None
        super().__init__(**kwargs)

    # ------------------------------------------------------------------ utilitaires
    def _field_offsets(self, n_nodes: int) -> dict[str, tuple[int, int]]:
        """(début, largeur) de chaque champ de sortie dans Y aplati.

        Largeurs depuis `output_shapes` quand il est aligné sur
        `output_fields` (sinon tous les champs valent `n_nodes`, contrat
        historique (t_fuel_avg, t_fuel_center)).
        """
        if len(self.output_shapes) == len(self.output_fields):
            largeurs = [
                int(np.prod(s)) if s else 1 for s in self.output_shapes
            ]
        else:
            largeurs = [n_nodes] * len(self.output_fields)
        out: dict[str, tuple[int, int]] = {}
        col = 0
        for nom, largeur in zip(self.output_fields, largeurs):
            out[nom] = (col, largeur)
            col += largeur
        return out

    def _n_rings(self) -> int:
        """Nombre d'anneaux de `ring_temperatures` (0 si champ absent)."""
        if "ring_temperatures" not in self.output_fields:
            return 0
        i = self.output_fields.index("ring_temperatures")
        forme = self.output_shapes[i] if i < len(self.output_shapes) else ()
        return forme[-1] if len(forme) > 1 else 1

    def _expand(self, X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Aplaties (n, 2·n_nodes) → paires nodales (n·n_nodes, 2) ; (n, 2) inchangées.

        Les colonnes de Y sont sélectionnées par nom de champ : le PINN n'utilise
        que (t_fuel_avg_k, t_fuel_center_k) ; `ring_temperatures` est ignorée
        (elle reproduit la moyenne à n_rings = 1).
        """
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y, dtype=float)
        if X.shape[1] == 2:
            return X, Y
        n_nodes = X.shape[1] // 2  # entrées : q[0..n_nodes], t_co[0..n_nodes]
        q = X[:, :n_nodes]
        t_co = X[:, n_nodes:]
        decalages = self._field_offsets(n_nodes)
        c0, _ = decalages["t_fuel_avg_k"]
        c1, _ = decalages["t_fuel_center_k"]
        avg = Y[:, c0 : c0 + n_nodes]
        cen = Y[:, c1 : c1 + n_nodes]
        return (
            np.column_stack([q.ravel(), t_co.ravel()]),
            np.column_stack([avg.ravel(), cen.ravel()]),
        )

    def _surface(self, q, t_co) -> np.ndarray:
        """T à la surface du combustible : chute gaine + jeu (analytique).

        Fonctionne aussi bien sur des tableaux numpy que sur des tenseurs
        torch (arithmétique pure).
        """
        dt_clad = q * log(self.r_clad_out_m / self.r_clad_in_m) / (2 * pi * self.k_clad_w_m_k)
        dt_gap = q / (2 * pi * self.r_fuel_m * self.h_gap_w_m2_k)
        return t_co + dt_clad + dt_gap

    def _delta_t(self, q):
        """Échelle dimensionnelle ΔT = q / (4π k_fuel) (K)."""
        return q / (4.0 * pi * self.k_fuel_w_m_k)

    def _build(self, torch):
        layers = []
        d = 3  # (q, t_paroi, ŝ)
        for _ in range(self.n_layers):
            layers += [torch.nn.Linear(d, self.hidden), torch.nn.Tanh()]
            d = self.hidden
        layers += [torch.nn.Linear(d, 1)]
        return torch.nn.Sequential(*layers)

    def _rho_grid(self) -> np.ndarray:
        """Grille ρ ∈ [0, 1] (n_avg_radii points, ρ = 0 inclus)."""
        return np.linspace(0.0, 1.0, self.n_avg_radii)

    def _area_weights(self) -> np.ndarray:
        """Poids de quadrature pour ∫₀¹ f(ρ) dρ : Simpson (grille ρ uniforme,
        intervalles pairs — exacte pour l'intégrande cubique du profil
        parabolique ; le biais trapézoïdal vaudrait −ΔT/(2(n−1)²), soit
        ≈ −4 K avec n = 9) ; repli trapézoïdal sinon."""
        n = self.n_avg_radii
        m = n - 1
        if m >= 2 and m % 2 == 0:
            w = np.ones(n)
            w[1:-1:2] = 4.0
            w[2:-1:2] = 2.0
            return w / (3.0 * m)
        w = np.full(n, 1.0 / m)
        w[0] = w[-1] = 0.5 / m
        return w

    # ------------------------------------------------------------------ entraînement
    def fit(self, X: np.ndarray, Y: np.ndarray) -> "ConductionPINN":
        import torch

        torch.manual_seed(self.seed)
        X, Y = self._expand(X, Y)  # (n, 2) paires (q, t_co) ; Y = (t_avg, t_center)
        # plafond : le PINN pur n'utilise X que pour échantillonner la
        # distribution de (q, t_paroi) aux points de collocation ; Y ne sert
        # qu'à normaliser le terme de données (inactif si w_data = 0)
        if X.shape[0] > self.max_pairs:
            sel = np.random.default_rng(self.seed + 1).choice(
                X.shape[0], self.max_pairs, replace=False
            )
            X, Y = X[sel], Y[sel]
        n = X.shape[0]
        sd = X.std(axis=0)
        sd = np.where(sd == 0.0, 1.0, sd)
        self._x_mu = X.mean(axis=0)
        self._x_sd = sd
        mu = torch.tensor(self._x_mu, dtype=torch.float32)
        sdt = torch.tensor(sd, dtype=torch.float32)

        q = torch.tensor(X[:, 0], dtype=torch.float32)
        t_co = torch.tensor(X[:, 1], dtype=torch.float32)
        qn = (q - mu[0]) / sdt[0]
        tn = (t_co - mu[1]) / sdt[1]

        self.net = self._build(torch)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)

        rng = np.random.default_rng(self.seed)
        rho_g = torch.tensor(self._rho_grid(), dtype=torch.float32)
        w_area = torch.tensor(self._area_weights(), dtype=torch.float32)
        if self.w_data > 0:
            y_sd = Y.std(axis=0)
            y_sd = np.where(y_sd == 0.0, 1.0, y_sd)
            y_scale = torch.tensor(y_sd, dtype=torch.float32)
            y_avg = torch.tensor(Y[:, 0], dtype=torch.float32)
            y_cen = torch.tensor(Y[:, 1], dtype=torch.float32)

        for _ in range(self.n_steps):
            opt.zero_grad()
            # --- résidu en collocation : paires (q_i, t_i) × ρ_i ~ U(0, 1)
            idx = torch.from_numpy(rng.integers(0, n, self.n_collocation))
            qq, tt = q[idx], t_co[idx]
            qqn, ttn = qn[idx], tn[idx]
            rho = torch.rand(self.n_collocation, dtype=torch.float32)
            s = 2.0 * rho - 1.0
            x = torch.stack([qqn, ttn, s], dim=1).requires_grad_(True)
            u = self.net(x).squeeze(-1)
            g = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
            h = torch.autograd.grad(g[:, 2].sum(), x, create_graph=True)[0][:, 2]
            # ρ u'' + u' + 4ρ = 0 en ρ ; en ŝ = 2ρ − 1 (d/dρ = 2 d/dŝ) :
            # résidu/2 = (ŝ+1) u_ŝŝ + u_ŝ + (ŝ+1)
            resid = (s + 1.0) * h + g[:, 2] + (s + 1.0)

            # --- CL : u(ρ=1) = 0  (ŝ = +1)
            x_b = torch.stack([qqn, ttn, torch.ones_like(s)], dim=1)
            bc = self.net(x_b).squeeze(-1)

            # --- CL : u'(ρ=0) = 0 ⇔ u_ŝ(ŝ=−1) = 0 (du/dρ = 2 du/dŝ)
            x_0 = torch.stack([qqn, ttn, -torch.ones_like(s)], dim=1).requires_grad_(True)
            u0 = self.net(x_0).squeeze(-1)
            sym = torch.autograd.grad(u0.sum(), x_0, create_graph=True)[0][:, 2]

            loss = self.w_pde * (resid**2).mean() + self.w_bc * (
                (bc**2).mean() + (sym**2).mean()
            )
            if self.w_data > 0:
                # T au centre et moyenne surfacique via le réseau
                u_c = self.net(x_0).squeeze(-1)
                xg = torch.stack(
                    [
                        qqn[:, None].expand(-1, self.n_avg_radii),
                        ttn[:, None].expand(-1, self.n_avg_radii),
                        2.0 * rho_g[None, :] - 1.0,
                    ],
                    dim=-1,
                ).reshape(-1, 3)
                ug = self.net(xg).squeeze(-1).reshape(self.n_collocation, self.n_avg_radii)
                u_area = (ug * (2.0 * rho_g[None, :]) * w_area[None, :]).sum(dim=1)
                t_surf = self._surface(qq, tt)
                dt = self._delta_t(qq)
                loss = loss + self.w_data * (
                    (((t_surf + dt * u_area - y_avg[idx]) / y_scale[0]) ** 2).mean()
                    + (((t_surf + dt * u_c - y_cen[idx]) / y_scale[1]) ** 2).mean()
                )
            loss.backward()
            opt.step()

        self.net.eval()
        return self

    # ------------------------------------------------------------------ prédiction
    def _profile(self, q: np.ndarray, t_co: np.ndarray) -> np.ndarray:
        """Profil sans dimension u(ρ) par cas : (n, n_avg_radii), ρ = 0 inclus."""
        import torch

        rho = self._rho_grid()
        out = np.empty((q.shape[0], self.n_avg_radii))
        with torch.no_grad():
            for j, r in enumerate(rho):
                x = torch.tensor(
                    np.column_stack(
                        [
                            (q - self._x_mu[0]) / self._x_sd[0],
                            (t_co - self._x_mu[1]) / self._x_sd[1],
                            np.full_like(q, 2.0 * r - 1.0),
                        ]
                    ),
                    dtype=torch.float32,
                )
                out[:, j] = self.net(x).squeeze(-1).numpy()
        return out

    def _avg_center(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(moyenne surfacique de u, u au centre ρ = 0).

        Moyenne surfacique = ∫u·2ρ dρ (l'élément de surface vaut 2πr dr) ;
        une moyenne uniforme en ρ sur-pondérerait les rayons externes.
        """
        rho = self._rho_grid()
        w = self._area_weights()
        u_area = np.sum(u * (2.0 * rho[None, :]) * w[None, :], axis=1)
        return u_area, u[:, 0]

    def _assemble(self, t_avg: np.ndarray, t_cen: np.ndarray) -> np.ndarray:
        """Colonnes de Y dans l'ordre de `output_fields`.

        `t_avg` / `t_cen` : (n, n_nodes) ou (n,) selon le mode d'entrée ;
        `ring_temperatures` (n_rings = 1) reproduit la moyenne surfacique.
        """
        n_rings = self._n_rings()
        cols = []
        for nom in self.output_fields:
            if nom == "t_fuel_avg_k":
                v = t_avg
            elif nom == "t_fuel_center_k":
                v = t_cen
            elif nom == "ring_temperatures":
                v = np.repeat(np.asarray(t_avg)[:, :, None], n_rings, axis=2)
            else:
                raise ValueError(f"champ de sortie inconnu pour le PINN : {nom!r}")
            cols.append(np.asarray(v).reshape(v.shape[0], -1))
        return np.concatenate(cols, axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.shape[1] == 2:
            q, t_co = X[:, 0], X[:, 1]
            u_area, u_cen = self._avg_center(self._profile(q, t_co))
            t_surf = self._surface(q, t_co)
            dt = self._delta_t(q)
            return self._assemble(t_surf + dt * u_area, t_surf + dt * u_cen)
        # paires aplaties (n, 2·n_nodes) : q[0..n_nodes], t_co[n_nodes..]
        n_nodes = X.shape[1] // 2
        q = X[:, :n_nodes].ravel()
        t_co = X[:, n_nodes:].ravel()
        u = self._profile(q, t_co).reshape(-1, n_nodes, self.n_avg_radii)
        rho = self._rho_grid()
        w = self._area_weights()
        u_area = np.sum(u * (2.0 * rho) * w, axis=2)
        t_surf = self._surface(q, t_co).reshape(-1, n_nodes)
        dt = self._delta_t(q).reshape(-1, n_nodes)
        return self._assemble(t_surf + dt * u_area, t_surf + dt * u[:, :, 0])
