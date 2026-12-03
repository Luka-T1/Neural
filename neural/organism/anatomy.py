"""Anatomija nervnog sistema: koliko nerava ulazi i izlazi i kojim redom.

Ovo je fiksno za ceo život i ne zavisi ni od jednog eksperimenta ("jedno telo, mnogo svetova").
Imena služe samo posmatraču i spinalnom ožičenju (refleksi su urođena anatomija kičmene moždine).
Mozak ne zna šta koji kanal znači u spoljašnjem prostoru.

Mišići su antagonistički parovi kao kod čoveka (agonist, antagonist):
  0/1 trup: izduženje / skraćenje (korak, iskorak)
  2/3 prenos težine napred / nazad (kao prebacivanje težine sa noge na nogu)
  4/5 luk leđa: podizanje sredine / spuštanje sredine
  6/7 bočno savijanje: na jednu / na drugu stranu
  8/9 rotacija trupa: u jednom / u drugom smeru
"""
from __future__ import annotations

MUSCLES = (
    "trup_izduzenje", "trup_skracenje",
    "tezina_napred", "tezina_nazad",
    "luk_gore", "luk_dole",
    "bocno_plus", "bocno_minus",
    "rotacija_plus", "rotacija_minus",
)
N_MUSCLE = len(MUSCLES)
PAIRS = tuple((2 * p, 2 * p + 1) for p in range(N_MUSCLE // 2))
N_PAIRS = len(PAIRS)
