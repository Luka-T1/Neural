"""Svet čiste geometrije sa proizvoljnim brojem dimenzija, u jedinicama i zakonima našeg sveta.

Jedinice: metar, kilogram, sekunda, njutn (SI). Korak se zadaje u milisekundama (kao mozak), a unutra
se računa u sekundama. Konstante i njihovi izvori su u PHYSICS (dole) i u docs/dimension_life.md.

Zakoni (isti oblik u svakom broju dimenzija; menja se samo broj koordinata):
- drugi Njutnov zakon m a = ΣF za svaku od tri tačke oslonca tela (glava, sredina, rep), poluimplicitni Ojler;
- homogeno gravitaciono polje g = 9,80665 m/s² duž jedne vertikalne ose (koja nije među horizontalnim osama);
  na kosini tlo daje silu niz nagib (mali uglovi: F = -N grad h / sqrt(1 + |grad h|²));
- Kulonovo suvo trenje sa mirovanjem (mu_s) i klizanjem (mu_k), rešeno na nivou impulsa (bez proklizavanja kroz nulu);
- zidovi kao krute opruge sa prigušenjem (kontakt);
- unutrašnje sile tela (mišići i tkivo) su parovi akcije i reakcije: zbir im je nula, pa telo menja
  položaj samo preko trenja (treći Njutnov zakon).

Napomena o višim dimenzijama: oblik zakona kretanja ne zavisi od broja dimenzija. Gravitacija je ovde homogena
(blizu površine), pa ne zavisi od toga što bi u n dimenzija sila tačkaste mase opadala kao 1/r^(n-1).

Reljef: duž svake skrivene ose j = 1..D-1 tlo ima rov (ravno dno širine 2w, kosina nagiba s dužine run_j,
pa ravan plato). Osa 0 je linija u kojoj se organizam rađa. Sve je ograničeno zidovima kutije.
Svet ne daje miris, svetlo, nagradu ni skrivenu silu. Organizam dobija samo ono što telo oseti.
Koordinate, rov i bekstvo vidi samo posmatrač preko probe().
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, replace

import numpy as np


def _seq(entropy):
    """Izvor slučajnosti; None = operativni sistem."""
    return entropy if isinstance(entropy, np.random.SeedSequence) else np.random.SeedSequence(entropy)


PHYSICS = {
    "g_m_s2": {"value": 9.80665, "source": "standardno ubrzanje Zemljine teže (CGPM 1901)"},
    "mu_static": {"value": 0.6, "source": "koža na suvoj hrapavoj podlozi, red veličine 0,5-0,8 (Derler i Gerhardt 2012)"},
    "mu_kinetic": {"value": 0.45, "source": "klizanje je tipično 20-30 % slabije od mirovanja"},
    "slope": {"value": 0.25, "source": "nagib oko 14 stepeni, manji od ugla trenja (31 stepen): na kosini se može stajati"},
}


@dataclass(frozen=True)
class WorldSpec:
    dims: int = 3                 # broj horizontalnih osa; 1 = samo linija
    trench: bool = True           # False = ravan prazan prostor
    g: float = 9.80665            # m/s²
    half_box_m: float = 3.0
    trench_half_width_m: float = 0.15
    trench_run_m: float = 0.25
    slope: float = 0.25
    run_growth: float = 1.3       # svaka sledeća skrivena osa ima dužu kosinu (širi rov)
    mu_static: float = 0.6
    mu_kinetic: float = 0.45
    k_wall_N_m: float = 2.0e4
    c_wall_Ns_m: float = 200.0
    rot_diffusion: float = 4e-4   # pasivno okretanje bočnog pravca od neravnina tla (rad / sqrt(ms))
    escape_hold_ms: float = 2000.0

    def __post_init__(self):
        if int(self.dims) < 1:
            raise ValueError("dims mora biti >= 1")

    def to_dict(self):
        return asdict(self)


PRESETS = {
    "rov": WorldSpec(),
    "ravan": WorldSpec(dims=2, trench=False),
    "linija": WorldSpec(dims=1, trench=False),
}


def make_world(name_or_spec="rov", dims: int | None = None, geometry_seed: int = 0, entropy=None, body=None):
    spec = PRESETS[name_or_spec] if isinstance(name_or_spec, str) else name_or_spec
    if dims is not None:
        spec = replace(spec, dims=int(dims))
    return GeometricWorld(spec, geometry_seed=geometry_seed, entropy=entropy, body=body)


def _unit(v):
    n = math.sqrt(float(v @ v))
    return v / n if n > 1e-12 else v * 0.0


class GeometricWorld:
    def __init__(self, spec: WorldSpec | None = None, geometry_seed: int = 0, entropy=None, body=None):
        self.spec = spec or WorldSpec()
        self.geometry_seed = int(geometry_seed)
        ss = _seq(entropy)
        self.entropy = int(ss.entropy)
        self._rng = np.random.default_rng(ss)
        self.mass_kg = float(body["mass_kg"]) if body else 3.5
        self.length_m = float(body["length_m"]) if body else 0.5
        D = self.spec.dims
        j = np.arange(D)
        self._slope = np.where(j == 0, 0.0, self.spec.slope)
        self._run = self.spec.trench_run_m * self.spec.run_growth ** np.maximum(j - 1, 0)
        if not self.spec.trench:
            self._slope[:] = 0.0
        self.reset()

    def reset(self):
        s, D = self.spec, self.spec.dims
        g = np.random.default_rng(self.geometry_seed)
        L = self.length_m
        x0 = g.uniform(-1.0, 1.0)
        self.P = np.zeros((3, D))
        self.P[:, 0] = x0 + np.array([L / 2, 0.0, -L / 2])
        self.V = np.zeros((3, D))
        self.b1 = np.zeros(D)
        self.c = np.zeros(D)
        if D >= 2:
            v = g.standard_normal(D)
            v[0] = 0.0
            self.b1 = _unit(v)
        if D >= 3:
            v = g.standard_normal(D)
            v[0] = 0.0
            v -= (v @ self.b1) * self.b1
            self.c = _unit(v)
        self.e = _unit(self.P[0] - self.P[2])
        self.t = 0.0
        self._hold = np.zeros(D)
        self.opened_ms = [None] * D
        self.max_reach = np.zeros(D)
        self._yaw = 0.0
        self._roll = 0.0
        self._wall = np.zeros((3, D))
        self._Vh_prev = np.zeros(D)
        self._acc = np.zeros(D)

    # ------------------------------------------------------- geometrija tela
    def geometry(self) -> dict:
        """Veličine u koordinatama tela (metri), bez položaja u prostoru."""
        H, M, T = self.P
        r = H - T
        off = M - 0.5 * (H + T)
        d = float(off @ self.b1) if self.spec.dims >= 2 else 0.0
        vr = self.V[0] - self.V[2]
        return {"L": math.sqrt(float(r @ r)), "d": d,
                "L_dot": float(vr @ self.e),
                "has_side": bool(np.any(self.b1)), "has_twist": bool(np.any(self.c))}

    def _grad_h(self, p):
        s = self.spec
        a = np.abs(p) - s.trench_half_width_m
        on_ramp = (a > 0) & (a < self._run)
        return np.where(on_ramp, np.sign(p) * self._slope, 0.0)
