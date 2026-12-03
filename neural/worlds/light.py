"""Svetlo i predmeti u prostoru koji je organizam osvojio (F1V, docs/reasoning.md, odeljak V).

Pravila:
1. Svetlo, predmeti i vid postoje SAMO u osvojenom potprostoru: na rođenju je to osa 0 (linija, 1D); kad telo
   stvarno izađe preko platoa skrivene ose j (isti kriterijum kao bekstvo), osa j se dodaje i svet dobija predmete
   i u tom pravcu. Zato vid nikad ne nosi informaciju o osi koju telo još nije osvojilo.
   Iskreno: to što svetlo „živi“ samo u osvojenom prostoru je odluka o dizajnu, ne fizika n-dimenzionalnog sveta.
2. Zakoni su naši, svedeni na k osvojenih dimenzija: pravolinijsko širenje, zaklanjanje i senke, Lambertovo
   (difuzno) odbijanje, slabljenje kroz sredinu exp(-r/λ) (Beer-Lambert), a od tačkastog izvora 1/r^(k-1)
   (Gausov zakon u k dimenzija; u 1D nema geometrijskog opadanja).
3. Predmeti (perle, kugle) su tela sa masom i trenjem: telo ih može gurati (Njutn, Kulonovo trenje, kontakt kao
   kruta opruga). Nisu vezani za izlaz i ne pokazuju put.
4. Svet računa samo zračenje (radianciju) koje stiže do receptora; šta receptor od toga napravi je telo
   (neural/soma/eyespots.py). Mozak ne dobija ništa od ovoga direktno.
"""
from __future__ import annotations

import math

import numpy as np

N_BANDS = 6
BANDS_NM = ((300, 430), (430, 520), (520, 600), (600, 700), (700, 850), (850, 1100))   # posmatrač; mozak ih ne zna
BODY_R_M = 0.03          # poluprečnik tačke oslonca za kontakt sa predmetima
DENSITY = 300.0          # kg/m³ (drvo)


def _unit(v):
    n = math.sqrt(float(v @ v))
    return v / n if n > 1e-12 else v * 0.0


class LightWorld:
    def __init__(self, D: int, half_box_m: float, geometry_seed: int, g: float = 9.80665,
                 mu_s: float = 0.5, mu_k: float = 0.35, beads_per_axis: int = 4, max_beads: int = 16,
                 atten_m: float = 4.0, render_every_ms: float = 20.0, mature_ms: float = 20 * 60000.0):
        self.D = D
        self.box = half_box_m
        self.gacc = g
        self.mu_s, self.mu_k = mu_s, mu_k
        self.atten = atten_m
        self.render_every = render_every_ms
        self.mature_ms = mature_ms
        self.beads_per_axis = beads_per_axis
        self.max_beads = max_beads
        self._g = np.random.default_rng([int(geometry_seed), 11])
        self.conq = [0]                    # osvojene ose
        self.t_open = {0: -1e18}
        self.mask = np.zeros(D)
        self.mask[0] = 1.0
        # svetla: sunce (paralelni zraci) i dve lampe; spektri nasumični
        self.sun_raw = self._g.standard_normal(max(D, 1))
        self.sun_E = self._g.uniform(0.3, 1.5, N_BANDS)
        self.ambient = self._g.uniform(0.02, 0.08, N_BANDS)
        self.lamp_P = self._g.uniform(0.5, 2.0, (2, N_BANDS))
        self.lamp_pos = np.zeros((2, D))
        self.lamp_raw = self._g.uniform(-0.9, 0.9, (2, D)) * self.box
        self.wall_albedo = self._g.uniform(0.2, 0.6, N_BANDS)
        self.pos = np.zeros((0, D))
        self.vel = np.zeros((0, D))
        self.rad = np.zeros(0)
        self.mass = np.zeros(0)
        self.albedo = np.zeros((0, N_BANDS))
        self._spawn(0)
        self._place_lamps()
        self._pos0 = self.pos.copy()
        self.radiance = None
        self._acc = 1e9
        self.contact_F = np.zeros((3, D))

    # ------------------------------------------------------------- osvajanje
    def _spawn(self, axis):
        n = min(self.beads_per_axis, self.max_beads - len(self.rad))
        for _ in range(max(n, 0)):
            p = np.zeros(self.D)
            for a in self.conq:
                p[a] = self._g.uniform(-0.9, 0.9) * self.box
            if axis == 0 and abs(p[0]) < 1.2:          # ne na mestu rođenja
                p[0] = math.copysign(1.2 + abs(p[0]), p[0] if p[0] != 0 else 1.0)
            r = float(self._g.uniform(0.04, 0.12))
            self.pos = np.vstack([self.pos, p])
            self.vel = np.vstack([self.vel, np.zeros(self.D)])
            self.rad = np.append(self.rad, r)
            self.mass = np.append(self.mass, DENSITY * 4.0 / 3.0 * math.pi * r ** 3)
            self.albedo = np.vstack([self.albedo, self._g.uniform(0.05, 0.95, N_BANDS)])

    def _place_lamps(self):
        self.lamp_pos = self.lamp_raw * self.mask

    def conquer(self, axis: int, t_ms: float):
        if axis in self.conq:
            return
        self.conq.append(axis)
        self.t_open[axis] = t_ms
        self.mask[axis] = 1.0
        n0 = len(self.rad)
        self._spawn(axis)
        self._pos0 = np.vstack([self._pos0, self.pos[n0:]])
        self._place_lamps()

    @property
    def k(self) -> int:
        return len(self.conq)

    def sun_dir(self):
        s = _unit(self.sun_raw[: self.D] * self.mask)
        if not np.any(s):
            s = np.zeros(self.D)
            s[0] = 1.0
        return s

    # ------------------------------------------------------------- mehanika
    def step(self, P, V, dt_ms):
        """Kontakt tela sa predmetima i kretanje predmeta. Vraća sile na tri tačke tela (N)."""
        dt = dt_ms * 1e-3
        m = self.mask
        Fb = np.zeros_like(self.pos)
        Fp = np.zeros((3, self.D))
        Pp = P * m
        for i in range(3):
            d = (Pp[i] - self.pos)
            dist = np.sqrt((d * d).sum(1)) + 1e-12
            pen = self.rad + BODY_R_M - dist
            hit = pen > 0
            if hit.any():
                n = d[hit] / dist[hit][:, None]
                vrel = ((V[i] * m - self.vel[hit]) * n).sum(1)
                f = np.maximum(2.0e4 * pen[hit] - 100.0 * vrel, 0.0)[:, None] * n   # kontakt samo gura
                Fp[i] += f.sum(0)
                Fb[hit] -= f
        nb = len(self.rad)
        for a in range(nb):
            for b in range(a + 1, nb):
                d = self.pos[a] - self.pos[b]
                dist = math.sqrt(float(d @ d)) + 1e-12
                pen = self.rad[a] + self.rad[b] - dist
                if pen > 0:
                    n = d / dist
                    vrel = float((self.vel[a] - self.vel[b]) @ n)
                    f = max(2.0e4 * pen - 50.0 * vrel, 0.0) * n
                    Fb[a] += f
                    Fb[b] -= f
        pen = np.abs(self.pos) + self.rad[:, None] - self.box
        Fb += np.where(pen > 0, -(2.0e4 * pen + 100.0 * self.vel * np.sign(self.pos)) * np.sign(self.pos), 0.0)
        Fb *= m
        Vt = self.vel + dt / self.mass[:, None] * Fb
        sp = np.sqrt((Vt * Vt).sum(1))
        N = self.mass * self.gacc
        stick = sp <= self.mu_s * N * dt / self.mass
        red = np.where(stick, 0.0, np.maximum(0.0, 1.0 - self.mu_k * N * dt / self.mass / np.maximum(sp, 1e-12)))
        self.vel = Vt * red[:, None] * m
        self.pos = self.pos + dt * self.vel
        self.contact_F = Fp
        return Fp

    # ------------------------------------------------------------- svetlo
    def _hit(self, o, d, skip=-1):
        """Najbliži presek zraka (u osvojenom prostoru) sa perlom ili zidom. Vraća (t, indeks ili -1, normala)."""
        oc = o[None, :] - self.pos
        b = oc @ d
        c = (oc * oc).sum(1) - self.rad ** 2
        disc = b * b - c
        t = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
        t = np.where(t > 1e-6, t, np.inf)
        if 0 <= skip < len(t):
            t[skip] = np.inf
        j = int(np.argmin(t)) if len(t) else -1
        tb = t[j] if j >= 0 else np.inf
        # zid kutije
        with np.errstate(divide="ignore", invalid="ignore"):
            tw = np.where(np.abs(d) > 1e-9, (np.sign(d) * self.box - o) / d, np.inf)
        tw = np.where(tw > 1e-6, tw, np.inf)
        aw = int(np.argmin(tw))
        if tw[aw] < tb:
            n = np.zeros(self.D)
            n[aw] = -np.sign(d[aw])
            return float(tw[aw]), -1, n
        h = o + tb * d
        return float(tb), j, _unit(h - self.pos[j])

    def _visible(self, h, target_dir, dist, skip):
        """Da li je put od tačke h u pravcu izvora slobodan (senka)."""
        oc = h[None, :] - self.pos
        b = oc @ target_dir
        c = (oc * oc).sum(1) - self.rad ** 2
        disc = b * b - c
        t = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
        if 0 <= skip < len(t):
            t[skip] = np.inf
        return not bool(np.any((t > 1e-6) & (t < dist)))

    def _shade(self, h, n, idx):
        k = self.k
        E = self.ambient.copy()
        s = self.sun_dir()
        cs = float(n @ s)
        if cs > 0 and self._visible(h, s, 1e9, idx):
            E = E + self.sun_E * cs
        for L in range(len(self.lamp_P)):
            l = self.lamp_pos[L] - h
            r = math.sqrt(float(l @ l)) + 1e-9
            ld = l / r
            cl = float(n @ ld)
            if cl > 0 and self._visible(h, ld, r, idx):
                fall = max(r, 0.1) ** (k - 1)
                E = E + self.lamp_P[L] * cl / fall * math.exp(-r / self.atten)
        alb = self.wall_albedo if idx < 0 else self.albedo[idx]
        return alb * E

    def render(self, origins, dirs):
        """origins (R, D) tačke receptora, dirs (R, J, D) pravci zraka u osvojenom prostoru. Vraća (R, N_BANDS)."""
        m = self.mask
        out = np.zeros((len(origins), N_BANDS))
        for r in range(len(origins)):
            o = origins[r] * m
            acc = np.zeros(N_BANDS)
            for d in dirs[r]:
                t, idx, n = self._hit(o, d)
                L = self._shade(o + t * d, n, idx) * math.exp(-t / self.atten)
                # lampe se vide i direktno (mali svetleći diskovi poluprečnika 3 cm)
                for Lp in range(len(self.lamp_P)):
                    v = self.lamp_pos[Lp] - o
                    tl = float(v @ d)
                    if 0 < tl < t:
                        off = v - tl * d
                        if float(off @ off) < 0.03 ** 2:
                            L = L + self.lamp_P[Lp] * 3.0 * math.exp(-tl / self.atten)
                acc += L
            out[r] = acc / max(len(dirs[r]), 1)
        return out

    def maturity(self, axis, t_ms):
        return float(np.clip((t_ms - self.t_open[axis]) / self.mature_ms, 0.0, 1.0))

    # ------------------------------------------------------------- receptori na telu
    def receptor_rays(self, P, frame, eyes, t_ms, rng):
        """Tačke i pravci receptora. Pravci su u telu (osnova iz trupa, bočnog pravca i uvrtanja, svedena na
        osvojeni prostor); nova osa „sazreva“ postepeno posle osvajanja."""
        m = self.mask
        B = []
        for v in list(frame) + [np.eye(self.D)[a] for a in self.conq]:
            w = v * m
            for u in B:
                w = w - (w @ u) * u
            if float(w @ w) > 1e-6:
                B.append(_unit(w))
            if len(B) == self.k:
                break
        B = np.array(B)
        mat = np.array([1.0] + [self.maturity(a, t_ms) for a in self.conq[1:]])[: len(B)]
        raw = eyes["raw"]
        origins = P[np.asarray(eyes["point"])]
        nj = 1 if self.k == 1 else 3
        dirs = np.zeros((len(raw), nj, self.D))
        for r in range(len(raw)):
            c = raw[r, : len(B)] * mat
            if abs(c[0]) < 1e-9:
                c[0] = 1e-3
            for j in range(nj):
                cj = c + (0.0 if j == 0 else 0.25) * rng.standard_normal(len(c)) * (mat > 0)
                dirs[r, j] = _unit(cj @ B)
        return origins, dirs
