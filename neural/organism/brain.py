"""Mozak novorođenčeta bez urođenog znanja o zadatku.

Interfejs: step(aferentne struje (N_AFFERENT,) nA, dt ms) -> komande mišićima (N_MUSCLE,) u [0, 1].
Mozak ne zna šta kanali znače u prostoru, ne zna cilj i ne dobija nagradu spolja.

Delovi (po uzoru na čoveka; svaki se može isključiti radi ablacije):
- supstrat (uvek): LIF neuroni sa provodljivošću i adaptacijom, retka nasumična mreža pobude i
  kočenja, spontani šum, homeostaza praga (Turrigiano 2008).
- "reflexes": kičmena moždina. Vreteno Ia pobuđuje sopstvenu motornu pulu (refleks istezanja) i koči
  antagonistu (recipročna inhibicija); tetiva Ib koči sopstvenu pulu (autogena inhibicija).
  To je urođeno ožičenje, isto za svaki zadatak.
- "twitches": retki trzaji jedne pule (REM trzaji; Blumberg 2013).
- "dep": samoorganizacija kroz petlju senzor-motor (Der & Martius 2015) + inverzni model iz eferentne kopije.
- "istdp": inhibitorna plastičnost (Vogels 2011) drži ravnotežu pobude i kočenja.
- "cerebellum": mali mozak, model unapred. Iz eferentne kopije i trenutnih osećaja predviđa
  osećaje 20 ms unapred; senzorni neuroni greške dobijaju razliku (oduzimanje reaferencije).
- "curiosity": dopamin = napredak učenja (pad greške predviđanja; Oudeyer 2007), a ne sirova novost.
  Bez malog mozga ili bez ove komponente dopamin je novost sopstvenih osećaja.
- "sleep": pritisak sna raste u budnosti i pada u snu (Borbely). U snu: mišićna atonija, češći
  trzaji, slabiji ulaz; učenje mapa i malog mozga nastavlja se iz trzaja.
- "abstraction": opšta sposobnost pravljenja modela (ne znanje o prostoru). Mozak odvojeno prati
  promene osećaja koje mali mozak objašnjava sopstvenim pokretom i ostatak koji ne objašnjava. Broji
  koliko nezavisnih pravaca mu treba za objašnjeno (sopstvena dimenzija) i koliko trajnih pravaca ostaje
  u neobjašnjenom ostatku (anomalije). Analog istorijskog puta ka četvrtoj dimenziji: prvo pravilnost
  koja se ponavlja, pa anomalija koja se ne uklapa (Möbius 1827: lik u ogledalu), pa uopštavanje.
- "babbling": brbljanje ciljevima (Rolf 2010; Baranes i Oudeyer 2013). Mozak sam bira cilj u prostoru
  osećaja (najčešće pravac anomalije), pokušava da ga postigne i uči politiku perturbacijom čvora
  (nagrada = napredak ka sopstvenom cilju, ne nagrada sveta).
- "memory": pamćenje uspešnih pokušaja i njihovo ponovno puštanje u snu (konsolidacija).

Slučajnost: anatomija (veze, raznolikost ćelija) dolazi iz genoma (genome_seed). Sav šum tokom
života dolazi iz posebnog izvora (entropy); bez zadatog izvora uzima se iz operativnog sistema,
pa isto rođenje daje drugačiji život. Upisani izvor služi samo za ponavljanje snimka.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

import numpy as np

from neural.organism.anatomy import N_AFFERENT, N_MUSCLE, IA, IB, SKIN, VESTIBULAR, antagonist

def _seq(entropy):
    """Izvor slučajnosti života; None = operativni sistem (pravi izvor entropije)."""
    return entropy if isinstance(entropy, np.random.SeedSequence) else np.random.SeedSequence(entropy)


COMPONENTS = ("reflexes", "twitches", "dep", "istdp", "cerebellum", "curiosity", "sleep",
              "abstraction", "babbling", "memory")
EXTERO = SKIN + VESTIBULAR      # kanali kroz koje se oseća ono što nije samo sopstveni mišić
PER_AFF = 5          # po kanalu: on, on, off, greška+, greška-
_SIGNED_HINT = None  # mozak ne zna koji su kanali sa znakom; on/off par to pokriva
