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
