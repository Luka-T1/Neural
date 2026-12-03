"""Receptori svetla rasuti po telu (F1V): bez sočiva, bez slike, bez obrade.

Uzor: morski jež i zmijača Ophiocoma vide celim telom, receptorima u koži (Ullrich-Lüter 2011; Sumner-Rooney 2018).
- 8 receptora: 3 na glavi, 2 na sredini, 3 na repu. Svaki ima stalni nasumični pravac u telu (anatomija, ista za
  svako telo); koliko od tog pravca „vidi“ zavisi od dimenzije koju je organizam osvojio (svet, light.py).
- 6 širokih spektralnih opsega od ultraljubičastog do infracrvenog (ne tri ljudske boje).
- odziv: logaritam zračenja sa sporim prilagođavanjem (Weber-Fehner) i šumom; nikakvo značenje nije dato.
Načini: "on" (vid), "off" (slep: samo tamni šum), "shuffled" (ista statistika, ali signal kasni nasumično
30-120 s, pa ne nosi informaciju o sadašnjem trenutku ni o sopstvenom pokretu).
"""
from __future__ import annotations

import numpy as np

N_EYES = 8
N_BANDS = 6
EYE_POINTS = (0, 0, 0, 1, 1, 2, 2, 2)        # tačka oslonca: 0 glava, 1 sredina, 2 rep
EYE_SEED = 20261123                          # anatomija tela je ista u svakom svetu i svakom životu


def eye_anatomy(max_dims: int = 64) -> dict:
    g = np.random.default_rng(EYE_SEED)
    raw = g.standard_normal((N_EYES, max_dims))
    return {"point": list(EYE_POINTS), "raw": raw}


class Eyespots:
    def __init__(self, rng: np.random.Generator, mode: str = "on", tau_adapt_ms: float = 2000.0,
                 noise: float = 0.02, R0: float = 0.01):
        if mode not in ("on", "off", "shuffled"):
            raise ValueError(mode)
        self.mode = mode
        self._rng = rng
        self.tau = tau_adapt_ms
        self.noise = noise
        self.R0 = R0
        self._mean = None
        self._buf = []
        self._delay = 0
        self._block = 0.0
        self.out = np.full(N_EYES * N_BANDS, 0.5)

    def sense(self, radiance, dt_ms: float) -> np.ndarray:
        if self.mode == "off" or radiance is None:
            x = np.full(N_EYES * N_BANDS, 0.5)
        else:
            lg = np.log1p(np.asarray(radiance, float).ravel() / self.R0)
            if self._mean is None:
                self._mean = lg.copy()
            self._mean += dt_ms / self.tau * (lg - self._mean)
            x = 0.5 + 0.4 * (lg - self._mean) + 0.1 * lg
            if self.mode == "shuffled":
                self._buf.append(x)
                if len(self._buf) > 120000:
                    self._buf.pop(0)
                self._block -= dt_ms
                if self._block <= 0:
                    self._block = 10000.0
                    self._delay = int(self._rng.integers(30000, 120000))
                x = self._buf[max(0, len(self._buf) - 1 - self._delay)] if len(self._buf) > 1000 else np.full_like(x, 0.5)
        x = x + self.noise * self._rng.standard_normal(x.shape)
        self.out = np.clip(x, 0.0, 2.0)
        return self.out
