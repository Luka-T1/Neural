"""Telo: trup sa pet antagonističkih mišićnih parova i receptorima po uzoru na čoveka (jedinice SI).

Građa: novorođenče, masa 3,5 kg i dužina 0,5 m (srednje vrednosti na rođenju, WHO 2006).
Mišići po modelu ravnotežne tačke (Feldman 1986): aktivacije para određuju ciljni položaj i krutost
(ko-kontrakcija povećava krutost kao kod čoveka); najveća sila para je oko 25 N (red veličine snage trupa
novorođenčeta, manje od sopstvene težine 34 N). Metabolizam: bazalno oko 8 W (Butte 2000), mišić pri punoj
aktivaciji oko 4 W; brza zaliha (glikogen) se puni iz masti najviše 10 W, pa dugotrajan napor ima granicu.

Mišić: aktivacija (prvog reda, tau_act), periferni zamor (kapacitet sile pada sa radom, vraća se
u mirovanju), centralna energija (rad troši, mirovanje vraća). Par mišića određuje ciljni
položaj zgloba (razlika aktivacija) i krutost (zbir aktivacija, ko-kontrakcija kao kod čoveka).

Receptori (redosled u neural.organism.anatomy):
- mišićno vreteno Ia (brzina + dužina istezanja + gama koaktivacija), II (dužina);
- Goldžijev tetivni organ Ib (sila);
- koža: pritisak na tlo, klizanje, bočni dodir zida, dodir vrha glave i repa;
- unutrašnje uvo: otolit (nagib u ravni tela i ukupni nagib), kanali (skretanje, uvrtanje);
- unutrašnji osećaj: energija, zamor mišića;
- miris: receptori postoje, ali u praznom prostoru daju samo sopstveni šum.

Telo ne zna ništa o prostoru: dobija samo veličine u sopstvenim koordinatama (dužina, savijenost,
sile kontakta). Parametri su fiziološki okvirni i nisu podešavani za bilo koji zadatak.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from neural.organism.anatomy import N_AFFERENT, N_MUSCLE, N_PAIRS, SKIN, VESTIBULAR, INTERO

def _seq(entropy):
    """Izvor slučajnosti života; None = operativni sistem (pravi izvor entropije)."""
    return entropy if isinstance(entropy, np.random.SeedSequence) else np.random.SeedSequence(entropy)



@dataclass(frozen=True)
class SomaConfig:
    mass_kg: float = 3.5
    length_m: float = 0.5
    tau_act_ms: float = 40.0
    tau_fatigue_ms: float = 30000.0      # periferni zamor pri punoj aktivaciji
    tau_recover_ms: float = 60000.0
    basal_W: float = 8.0
    muscle_full_W: float = 4.0
    glycogen_J: float = 30000.0          # brza zaliha
    fat_J: float = 1.8e7                 # oko 500 g masti
    fat_to_glycogen_W: float = 10.0
    k0_N_m: float = 10.0                 # pasivna krutost zgloba
    k1_N_m: float = 82.0                 # krutost od ko-kontrakcije
    axial_range: float = 0.35            # relativna promena dužine trupa
    lateral_range_m: float = 0.3
    shift_range: float = 0.9             # prenos težine
    tau_shift_ms: float = 80.0
    k_residual_N_m: float = 206.0
    c_tissue_Ns_m: float = 15.0
    receptor_noise: float = 0.02
    muscle_lever: float = 0.3

    def to_dict(self):
        return asdict(self)
