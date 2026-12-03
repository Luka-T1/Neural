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

Kontrolni svetovi (provera da nema skrivenog znanja, docs/reasoning.md):
- "prazan": isti broj osa, ali bez rova; nema skrivene strukture koju bi trebalo otkriti.
- "lazni": bez rova, ali tlo se sporo i nasumično naginje u skrivenim osama (kao brod ili tlo koje se sleže),
  nezavisno od položaja i od pokreta. Ostatak postoji, ali nije pravac u prostoru: ispravan zaključak je „šum“.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, replace

import numpy as np

from neural.worlds.light import LightWorld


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
    drift_tilt: float = 0.0       # "lazni" svet: std nasumičnog nagiba tla (bez jedinica, tangens ugla)
    drift_tau_s: float = 20.0     # vremenska konstanta tog nagiba
    light: bool = False           # svetlo i predmeti u osvojenom prostoru (F1V, neural/worlds/light.py)

    def __post_init__(self):
        if int(self.dims) < 1:
            raise ValueError("dims mora biti >= 1")

    def to_dict(self):
        return asdict(self)


PRESETS = {
    "rov": WorldSpec(),
    "ravan": WorldSpec(dims=2, trench=False),
    "linija": WorldSpec(dims=1, trench=False),
    "prazan": WorldSpec(trench=False),
    "lazni": WorldSpec(trench=False, drift_tilt=0.12),
    "rov_svetlo": WorldSpec(light=True),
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
        self._eyes = body.get("eyes") if body else None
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
        self._drift = np.zeros(D)
        self.light = LightWorld(D, s.half_box_m, self.geometry_seed, g=s.g) if s.light else None
        self._render_acc = 1e9
        self._radiance = None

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
        return np.where(on_ramp, np.sign(p) * self._slope, 0.0) + self._drift

    # ----------------------------------------------------------------- korak
    def step(self, drive: dict, dt_ms: float) -> dict:
        s, D = self.spec, self.spec.dims
        dt = dt_ms * 1e-3
        if s.drift_tilt > 0 and D >= 2:       # Ornstein-Uhlenbeck nagib tla u skrivenim osama
            a = dt / s.drift_tau_s
            self._drift[1:] += -a * self._drift[1:] + s.drift_tilt * math.sqrt(2 * a) * self._rng.standard_normal(D - 1)
        H, M, T = self.P
        e, b1 = self.e, self.b1
        off = M - 0.5 * (H + T)
        F = np.zeros((3, D))
        F[0] += drive["F_ax"] * e
        F[2] -= drive["F_ax"] * e
        if D >= 2:
            fb = drive["F_bend"] * b1
            F[1] += fb
            F[0] -= 0.5 * fb
            F[2] -= 0.5 * fb
        res = off - (off @ b1) * b1 if D >= 2 else off
        vrel = self.V[1] - 0.5 * (self.V[0] + self.V[2])
        fr = -drive["k_res"] * res - drive["c_tissue"] * vrel
        F[1] += fr
        F[0] -= 0.5 * fr
        F[2] -= 0.5 * fr
        # prigušenje tkiva duž trupa (akcija i reakcija)
        fa = -drive["c_tissue"] * float((self.V[0] - self.V[2]) @ e) * e
        F[0] += 0.5 * fa
        F[2] -= 0.5 * fa
        share = np.asarray(drive["loads"], float)
        W = self.mass_kg * s.g
        G = self._grad_h(self.P)
        gn2 = (G * G).sum(1)
        N = share * W / np.sqrt(1.0 + gn2)                       # normalne sile (N)
        F -= (share * W / (1.0 + gn2))[:, None] * G             # gravitacija niz kosinu
        pen = np.abs(self.P) - s.half_box_m
        Wf = np.where(pen > 0, -(s.k_wall_N_m * pen + s.c_wall_Ns_m * self.V * np.sign(self.P)) * np.sign(self.P), 0.0)
        if self.light is not None:          # predmeti: kontakt kao kod zida, telo ga oseća kožom
            Wf = Wf + self.light.step(self.P, self.V, dt_ms)
        F += Wf
        self._wall = Wf
        m = self.mass_kg / 3.0
        Vt = self.V + dt / m * F                                 # brzina bez trenja
        sp = np.sqrt((Vt * Vt).sum(1))
        stick = sp <= s.mu_static * N * dt / m
        red = np.where(stick, 0.0, np.maximum(0.0, 1.0 - s.mu_kinetic * N * dt / m / np.maximum(sp, 1e-12)))
        self.V = Vt * red[:, None]
        self.P = self.P + dt * self.V
        e_old = e
        self.e = _unit(self.P[0] - self.P[2])
        dphi = float(drive.get("dphi", 0.0))
        b1n, cn = self.b1.copy(), self.c.copy()
        if D >= 3 and dphi != 0.0:
            cp, sn = math.cos(dphi), math.sin(dphi)
            b1n, cn = cp * self.b1 + sn * self.c, -sn * self.b1 + cp * self.c
        if D >= 2:
            sq = math.sqrt(dt_ms) * s.rot_diffusion * float(sp.mean() > 1e-4)   # samo dok se telo kreće po tlu
            if D >= 3 and sq > 0:
                b1n = b1n + sq * self._rng.standard_normal(D)
                cn = cn + sq * self._rng.standard_normal(D)
            b1n -= (b1n @ self.e) * self.e
            b1n = _unit(b1n)
            if not np.any(b1n):
                b1n = self.b1
        if D >= 3:
            cn -= (cn @ self.e) * self.e + (cn @ b1n) * b1n
            cn = _unit(cn)
        self._yaw = float((self.e - e_old) @ b1n) / dt if D >= 2 else 0.0
        self._roll = dphi / dt
        self._acc = (self.V[0] - self._Vh_prev) / dt
        self._Vh_prev = self.V[0].copy()
        self.b1, self.c = b1n, cn
        self.t += dt_ms
        self._observe_escape(dt_ms)
        return self._contact(N, W, dt_ms)

    def _contact(self, N, W, dt_ms=1.0) -> dict:
        """Ono što telo može da oseti, u sopstvenim koordinatama tela (SI)."""
        e, b1 = self.e, self.b1
        g = self._grad_h(self.P[0])
        gn = math.sqrt(float(g @ g))
        k = 1.0 / math.sqrt(1.0 + gn * gn)
        Wf = self._wall
        a = self._acc
        rad = None
        if self.light is not None and self._eyes is not None:
            self._render_acc += dt_ms
            if self._render_acc >= self.light.render_every:
                self._render_acc = 0.0
                o, d = self.light.receptor_rays(self.P, (self.e, self.b1, self.c), self._eyes, self.t, self._rng)
                self._radiance = self.light.render(o, d)
            rad = self._radiance
        return {
            "radiance": rad,
            "slip_m_s": np.sqrt((self.V * self.V).sum(1)),
            "normal_N": N,
            "weight_N": W,
            "side_N": Wf @ b1 if self.spec.dims >= 2 else np.zeros(3),
            "front_N": max(0.0, -float(Wf[0] @ e)),
            "back_N": max(0.0, float(Wf[2] @ e)),
            # otolit: gravitacija + linearno ubrzanje glave, u ravni tela (u jedinicama g)
            "oto_fwd": float(g @ e) * k + float(a @ e) / self.spec.g,
            "oto_side": float(g @ b1) * k + (float(a @ b1) / self.spec.g if self.spec.dims >= 2 else 0.0),
            "oto_vert": 1.0 - k,
            "yaw_rad_s": self._yaw, "roll_rad_s": self._roll,
        }

    # ------------------------------------------------------- samo posmatrač
    def _observe_escape(self, dt_ms):
        s = self.spec
        edge = s.trench_half_width_m + self._run
        self.max_reach = np.maximum(self.max_reach, np.abs(self.P).min(0))
        if not s.trench:
            return
        out = np.all(np.abs(self.P) >= edge, axis=0)
        self._hold = np.where(out, self._hold + dt_ms, 0.0)
        for j in range(1, s.dims):
            if self.opened_ms[j] is None and self._hold[j] >= s.escape_hold_ms:
                self.opened_ms[j] = self.t
                if self.light is not None:     # osvojena osa: svet i vid dobijaju taj pravac
                    self.light.conquer(j, self.t)

    def height(self) -> float:
        """Visina tela iznad dna rova (m), srednja za tri tačke oslonca; samo posmatrač."""
        s = self.spec
        a = np.clip(np.abs(self.P) - s.trench_half_width_m, 0.0, self._run)
        return float((a * self._slope).sum(1).mean())

    def edges(self):
        return [self.spec.trench_half_width_m + float(r) for r in self._run]

    def probe(self) -> dict:
        lvl = 1 + sum(1 for t in self.opened_ms[1:] if t is not None)
        return {"P": self.P.copy(), "t": self.t, "opened_ms": list(self.opened_ms),
                "level": lvl, "b1": self.b1.copy(), "e": self.e.copy(),
                "max_reach": self.max_reach.copy()}
