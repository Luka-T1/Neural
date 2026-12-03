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


def _names():
    out = []
    out += [f"vreteno_Ia:{m}" for m in MUSCLES]          # brzina i dužina istezanja
    out += [f"vreteno_II:{m}" for m in MUSCLES]          # dužina
    out += [f"tetiva_Ib:{m}" for m in MUSCLES]           # sila (Goldžijev organ)
    out += [f"koza_pritisak:{p}" for p in ("glava", "sredina", "rep")]
    out += [f"koza_klizanje:{p}" for p in ("glava", "sredina", "rep")]
    out += [f"koza_bok:{p}{s}" for p in ("glava", "sredina", "rep") for s in ("+", "-")]
    out += ["koza_vrh_glave", "koza_vrh_repa"]
    out += ["ravnoteza_otolit_napred", "ravnoteza_otolit_bocno", "ravnoteza_otolit_nagib",
            "ravnoteza_kanal_skretanje", "ravnoteza_kanal_uvrtanje"]
    out += ["unutra_energija", "unutra_zamor_misica"]
    out += ["miris_levo", "miris_desno"]
    # vid (F1V): 8 receptora po telu x 6 širokih opsega; vidi samo prostor koji je organizam osvojio
    out += [f"vid:{p}{i}:opseg{b}" for i, p in enumerate(("glava",) * 3 + ("sredina",) * 2 + ("rep",) * 3) for b in range(6)]
    return tuple(out)


AFFERENTS = _names()
N_AFFERENT = len(AFFERENTS)

IA = tuple(range(0, N_MUSCLE))
II = tuple(range(N_MUSCLE, 2 * N_MUSCLE))
IB = tuple(range(2 * N_MUSCLE, 3 * N_MUSCLE))
SKIN = tuple(range(3 * N_MUSCLE, 3 * N_MUSCLE + 14))
VESTIBULAR = tuple(range(SKIN[-1] + 1, SKIN[-1] + 6))
INTERO = tuple(range(VESTIBULAR[-1] + 1, VESTIBULAR[-1] + 3))
SMELL = tuple(range(INTERO[-1] + 1, INTERO[-1] + 3))
VISION = tuple(range(SMELL[-1] + 1, SMELL[-1] + 1 + 48))
assert VISION[-1] == N_AFFERENT - 1

GROUPS = {
    "vretena": IA + II,
    "tetive": IB,
    "koza": SKIN,
    "ravnoteza": VESTIBULAR,
    "unutrasnje": INTERO,
    "miris": SMELL,
    "vid": VISION,
}


def antagonist(m: int) -> int:
    return m + 1 if m % 2 == 0 else m - 1
