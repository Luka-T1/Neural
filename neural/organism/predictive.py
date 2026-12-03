"""Model sveta sa unutrašnjim stanjem i nesigurnošću (komponenta "predictive").

Čovek: kora i mali mozak kao prediktivni sistem (Rao i Ballard 1999; Friston 2010). Mozak stalno predviđa
šta će osetiti i uči iz greške. Ovde je to funkcionalni modul, ne impulsni neuroni (biološki parnjak je naveden
u docs/reasoning.md).

Građa:
- rezervoar (echo state mreža, Jaeger 2001): nasumična rekurentna mreža iz genoma, sa raznim vremenskim
  konstantama (od 20 ms do ~1 s). Prima osećaje i eferentnu kopiju; čuva istoriju, pa model ima STANJE
  („šta se upravo desilo, gde sam“). Sam rezervoar se ne uči.
- ansambl od K čitača, svaki vidi drugi nasumični podskup rezervoara. Svaki uči (rekurzivni najmanji
  kvadrati, RLS) da predvidi osećaj za h koraka unapred (10 ms i 100 ms).
- neslaganje čitača = epistemska nesigurnost („ne znam“); greška oko koje se slažu = šum („svet je ovde
  nasumičan“). Razlikovanje po uzoru na Pathak 2019 i Sekar 2020.
- kontrolni čitač bez rezervoara (samo trenutni osećaj i eferentna kopija), isti algoritam: služi samo merenju
  koliko stanje pomaže (posmatrač), mozak ga ne koristi.

Ništa od ovoga ne zna šta kanali znače, ni kakav je svet.
"""
from __future__ import annotations

import math

import numpy as np


class PredictiveModel:
    def __init__(self, n_in: int, n_mot: int, genome_rng: np.random.Generator, *, n_res: int = 200,
                 n_heads: int = 4, feat_frac: float = 0.6, horizons=(1, 10), step_ms: float = 10.0,
                 spectral_radius: float = 0.95, leak_lo: float = 0.01, leak_hi: float = 0.4,
                 in_scale: float = 0.5, rls_lambda: float = 0.9995, rls_delta: float = 10.0,
                 tau_norm_ms: float = 60000.0, tau_fast_ms: float = 5000.0, tau_slow_ms: float = 60000.0,
                 eval_channels=None):
        g = genome_rng
        self.n_in, self.n_mot, self.n_res = n_in, n_mot, n_res
        self.step_ms = float(step_ms)
        self.horizons = tuple(int(h) for h in horizons)
        self.lam = float(rls_lambda)
        W = g.standard_normal((n_res, n_res)) * (g.random((n_res, n_res)) < 0.1)
        rho = float(np.max(np.abs(np.linalg.eigvals(W)))) + 1e-12
        self.W = W * (spectral_radius / rho)
        self.W_in = g.standard_normal((n_res, n_in + n_mot + 1)) * in_scale * (g.random((n_res, n_in + n_mot + 1)) < 0.3)
        self.leak = np.exp(g.uniform(math.log(leak_lo), math.log(leak_hi), n_res))   # 1 - exp(-dt/tau)
        nf = int(round(feat_frac * n_res))
        self.masks = [np.sort(g.choice(n_res, nf, replace=False)) for _ in range(n_heads)]
        self.n_f = nf + n_in + n_mot + 1
        self.n_lin = n_in + n_mot + 1
        H = len(self.horizons)
        P0 = np.eye(self.n_f) / rls_delta
        self._tr0 = float(np.trace(P0))
        self.P = np.array([[P0.copy() for _ in range(n_heads)] for _ in range(H)])
        self.Wo = np.zeros((H, n_heads, n_in, self.n_f))
        Pl = np.eye(self.n_lin) / rls_delta
        self._tr0_lin = float(np.trace(Pl))
        self.P_lin = np.array([Pl.copy() for _ in range(H)])
        self.W_lin = np.zeros((H, n_in, self.n_lin))
        self.ev = np.asarray(eval_channels if eval_channels is not None else range(n_in))
        # stanje
        self.x = np.zeros(n_res)
        self._mu = None
        self._var = np.ones(n_in)
        self._hist = []                  # (features po glavama, linearne osobine) za kašnjenje
        self.z = np.zeros(n_in)
        self.pred = np.zeros((H, n_in))           # srednja predviđanja ansambla za sada
        self.err = np.zeros((H, n_in))            # z - pred
        self.epistemic = np.zeros((H, n_in))      # varijansa ansambla
        self.err_lin = np.zeros((H, n_in))
        self.next_pred = np.zeros(n_in)           # predviđanje za sledeći korak (h = 1)
        a = self.step_ms
        self._a_norm = a / tau_norm_ms
        self._a_f = a / tau_fast_ms
        self._a_s = a / tau_slow_ms
        self.mse = np.zeros(H)          # spore srednje greške (kanali za ocenu)
        self.mse_lin = np.zeros(H)
        self.epi = np.zeros(H)
        self._e2f = np.zeros(n_in)
        self._e2s = np.zeros(n_in)
        self.lp = 0.0
        self.steps = 0
