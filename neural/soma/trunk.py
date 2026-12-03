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

from neural.organism.anatomy import N_AFFERENT, N_MUSCLE, N_PAIRS, SKIN, VESTIBULAR, INTERO, VISION
from neural.soma.eyespots import Eyespots, eye_anatomy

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


_SIGNED = np.zeros(N_AFFERENT, bool)
_SIGNED[[VESTIBULAR[0], VESTIBULAR[1], VESTIBULAR[3], VESTIBULAR[4]]] = True
_LO = np.where(_SIGNED, -2.0, 0.0)
SIGNED_AFFERENTS = tuple(np.flatnonzero(_SIGNED).tolist())


class Soma:
    def __init__(self, config: SomaConfig | None = None, entropy=None, eyes: str = "on"):
        self.cfg = config or SomaConfig()
        ss = _seq(entropy)
        self.entropy = int(ss.entropy)
        self._rng = np.random.default_rng(ss)
        # receptori svetla: "on" vid, "off" slep (tamni šum), "shuffled" ista statistika bez informacije
        self.eyes = Eyespots(np.random.default_rng([self.entropy % (2 ** 63), 17]), mode=eyes)
        self.reset()

    def physique(self) -> dict:
        return {"mass_kg": self.cfg.mass_kg, "length_m": self.cfg.length_m, "eyes": eye_anatomy()}

    def reset(self):
        c = self.cfg
        self.a = np.zeros(N_MUSCLE)
        self.phi = np.ones(N_MUSCLE)
        self.glycogen = c.glycogen_J
        self.fat = c.fat_J
        self.energy = 1.0
        self.lam = 0.0
        self.nu = 0.0
        self.theta = 0.0
        self.q = np.zeros(N_PAIRS)
        self.length = np.ones(N_MUSCLE)
        self._len_prev = np.ones(N_MUSCLE)
        self.loads = np.full(3, 1.0 / 3.0)
        self.tension = np.zeros(N_MUSCLE)
        self.aff = np.zeros(N_AFFERENT)

    # ---------------------------------------------------------- motorika
    def drive(self, u, geom: dict, dt: float) -> dict:
        c = self.cfg
        u = np.asarray(u, float)
        u = np.where(u > 1.0, 1.0, np.where(u > 0.0, u, 0.0))
        self.a += dt / c.tau_act_ms * (u - self.a)
        self.phi += dt * (-self.a * self.phi / c.tau_fatigue_ms + (1.0 - self.phi) / c.tau_recover_ms)
        dts = dt * 1e-3
        refill = min(c.fat_to_glycogen_W, (c.glycogen_J - self.glycogen) / dts + c.muscle_full_W * float(self.a.sum()))
        refill = max(0.0, min(refill, self.fat / dts))
        self.fat -= (refill + c.basal_W) * dts
        self.glycogen = float(np.clip(self.glycogen + (refill - c.muscle_full_W * float(self.a.sum())) * dts, 0.0, c.glycogen_J))
        self.energy = self.glycogen / c.glycogen_J
        ae = self.a * self.phi * (0.3 + 0.7 * self.energy)
        diff = ae[0::2] - ae[1::2]
        co = ae[0::2] + ae[1::2]
        k = c.k0_N_m + c.k1_N_m * co
        L0 = c.length_m
        # par 0: dužina trupa
        F_ax = k[0] * (L0 * (1.0 + c.axial_range * diff[0]) - geom["L"])
        # parovi 1 i 2: prenos težine napred/nazad i luk leđa
        self.lam += dt / c.tau_shift_ms * (c.shift_range * diff[1] - self.lam)
        self.nu += dt / c.tau_shift_ms * (c.shift_range * diff[2] - self.nu)
        nm = float(np.clip((1.0 + 2.0 * self.nu) / 3.0, 0.02, 0.9))
        N = np.array([(1.0 - nm) * (1.0 + self.lam) / 2.0, nm, (1.0 - nm) * (1.0 - self.lam) / 2.0])
        N = np.maximum(N, 0.02)
        self.loads = N / N.sum()
        # par 3: bočno savijanje (ako prostor nema bočni pravac, sila nema gde da deluje)
        F_bend = k[3] * (c.lateral_range_m * diff[3] - geom["d"]) if geom["has_side"] else 0.0
        # par 4: rotacija trupa; okreće bočni pravac samo kad je glava rasterećena
        th_new = self.theta + dt / c.tau_shift_ms * (diff[4] - self.theta)
        dphi = (th_new - self.theta) * float(np.clip(1.0 - 3.0 * self.loads[0], 0.0, 1.0))
        self.theta = th_new
        # stvarni položaji zglobova -> dužine mišića
        q = np.array([
            (geom["L"] / L0 - 1.0) / c.axial_range,
            self.lam / c.shift_range,
            self.nu / c.shift_range,
            geom["d"] / c.lateral_range_m,
            self.theta,
        ])
        self.q = q
        self._len_prev = self.length
        L = np.empty(N_MUSCLE)
        L[0::2] = 1.0 - c.muscle_lever * q
        L[1::2] = 1.0 + c.muscle_lever * q
        self.length = L
        self.tension = ae + 2.0 * np.maximum(L - 1.0, 0.0)
        return {"F_ax": float(F_ax), "F_bend": float(F_bend), "k_res": c.k_residual_N_m, "c_tissue": c.c_tissue_Ns_m,
                "loads": self.loads.copy(), "dphi": float(dphi)}

    # ---------------------------------------------------------- receptori
    def sense(self, contact: dict, dt: float) -> np.ndarray:
        c = self.cfg
        r = np.zeros(N_AFFERENT)
        L = self.length
        vel = (L - self._len_prev) / dt * 100.0          # promena dužine po 100 ms
        n = N_MUSCLE
        r[0:n] = 0.2 + 3.0 * (L - 1.0) + 2.0 * np.maximum(vel, 0.0) + 0.3 * self.a
        r[n:2 * n] = 0.2 + 3.0 * (L - 1.0) + 0.2 * self.a
        r[2 * n:3 * n] = self.tension
        s0 = SKIN[0]
        r[s0:s0 + 3] = 3.0 * np.asarray(contact["normal_N"]) / contact["weight_N"]
        r[s0 + 3:s0 + 6] = np.tanh(np.asarray(contact["slip_m_s"]) / 0.02)
        side = np.asarray(contact["side_N"])
        r[s0 + 6:s0 + 12:2] = np.tanh(np.maximum(side, 0.0) / 5.0)
        r[s0 + 7:s0 + 12:2] = np.tanh(np.maximum(-side, 0.0) / 5.0)
        r[s0 + 12] = np.tanh(contact["front_N"] / 5.0)
        r[s0 + 13] = np.tanh(contact["back_N"] / 5.0)
        v0 = VESTIBULAR[0]
        r[v0] = 2.0 * contact["oto_fwd"]
        r[v0 + 1] = 2.0 * contact["oto_side"]
        r[v0 + 2] = 5.0 * contact["oto_vert"]
        r[v0 + 3] = 0.5 * contact["yaw_rad_s"]
        r[v0 + 4] = 0.5 * contact["roll_rad_s"]
        r[INTERO[0]] = self.energy
        r[INTERO[1]] = 1.0 - float(self.phi.mean())
        r += c.receptor_noise * self._rng.standard_normal(N_AFFERENT)
        r = np.minimum(np.maximum(r, _LO), 2.0)
        r[list(VISION)] = self.eyes.sense(contact.get("radiance"), dt)
        self.aff = r
        return r
