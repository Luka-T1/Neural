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


@dataclass
class BrainConfig:
    # ćelije
    C_pF: float = 200.0
    gL_nS: float = 10.0
    E_L: float = -65.0
    V_th: float = -50.0
    V_reset: float = -65.0
    t_ref_ms: float = 2.0
    tau_ampa_ms: float = 2.0
    tau_gaba_ms: float = 6.0
    E_ampa: float = 0.0
    E_gaba: float = -75.0
    tau_w_lo_ms: float = 100.0
    tau_w_hi_ms: float = 800.0
    w_adapt_inc_pA: float = 6.0
    # populacije
    n_exc: int = 200
    n_inh: int = 50
    motor_pool_size: int = 6
    p_sens: float = 0.1
    p_conn: float = 0.1
    p_motor: float = 0.2
    # pogon
    aff_gain_nA: float = 0.5
    err_gain_nA: float = 1.5
    sensory_bias_nA: float = 0.12
    bias_exc_nA: float = 0.12
    bias_inh_nA: float = 0.14
    bias_motor_nA: float = 0.12
    noise_nA: float = 0.05
    # težine (nS)
    w_sens_exc: float = 0.8
    w_ee: float = 0.6
    w_ei: float = 0.8
    w_ie: float = 2.0
    w_ii: float = 1.0
    w_exc_motor: float = 1.2
    w_inh_motor: float = 1.5
    w_max_factor: float = 4.0
    # kičmeni refleksi (nS)
    w_ia_homonymous: float = 3.0
    w_ia_reciprocal: float = 3.0
    w_ib_autogenic: float = 2.0
    # homeostaza praga
    ip_target_exc_Hz: float = 5.0
    ip_target_motor_Hz: float = 10.0
    tau_ip_ms: float = 5000.0
    tau_rate_est_ms: float = 1000.0
    ip_gain_mV: float = 2.0
    ip_lo_mV: float = -10.0
    ip_hi_mV: float = 15.0
    # DA-STDP (Izhikevich 2007)
    eta: float = 0.002
    tau_c_ms: float = 1000.0
    tau_stdp_ms: float = 20.0
    A_plus: float = 1.0
    A_minus: float = 1.05
    da_tonic: float = 0.05
    plast_every_ms: float = 50.0
    # inhibitorni STDP (Vogels 2011)
    eta_i: float = 0.01
    istdp_rho0_Hz: float = 5.0
    # novost (kad nema radoznalosti)
    da_gain: float = 1.0
    da_cap: float = 5.0
    tau_stat_ms: float = 2000.0
    tau_habit_ms: float = 10000.0
    novelty_eps: float = 0.05
    # mali mozak
    cb_every_ms: float = 5.0
    cb_delay_ms: float = 20.0
    cb_lr: float = 0.02
    cb_tau_in_ms: float = 20.0
    # radoznalost (napredak učenja)
    lp_tau_fast_ms: float = 1000.0
    lp_tau_slow_ms: float = 10000.0
    lp_gain: float = 3.0
    # san
    sleep_tau_wake_ms: float = 90000.0
    sleep_tau_sleep_ms: float = 25000.0
    sleep_on: float = 0.7
    sleep_off: float = 0.25
    sleep_motor_gain: float = 0.05
    sleep_sensory_gain: float = 0.7
    arousal_surprise: float = 4.0
    # izlaz
    tau_rate_ms: float = 50.0
    r_max_Hz: float = 50.0
    # trzaji
    twitch_rate_Hz: float = 1.0
    twitch_rate_sleep_Hz: float = 4.0
    twitch_rate_wake_Hz: float = 0.3
    twitch_dur_ms: float = 60.0
    twitch_nA: float = 1.5
    # DEP
    dep_update_ms: float = 5.0
    dep_tau_ms: float = 1000.0
    dep_kappa: float = 1.4
    dep_delay_ms: float = 100.0
    dep_tau_h_ms: float = 400.0
    dep_tau_stat_ms: float = 2000.0
    dep_lr_M: float = 0.002
    dep_gain_nA: float = 0.4
    # apstrakcija (procena dimenzije i anomalija)
    abs_every_ms: float = 50.0
    abs_tau_ms: float = 60000.0
    abs_eval_ms: float = 2000.0
    abs_anomaly_factor: float = 10.0
    abs_persist: float = 0.9
    # brbljanje ciljevima
    goal_ms: float = 3000.0
    goal_anomaly_p: float = 0.7
    pol_gain_nA: float = 0.8
    pol_noise_nA: float = 0.4
    pol_tau_noise_ms: float = 150.0
    pol_lr: float = 0.02
    goal_da_gain: float = 30.0
    # pamćenje
    mem_size: int = 64
    mem_replay_lr: float = 0.005
    components: tuple = COMPONENTS

    def to_dict(self):
        d = asdict(self)
        d["components"] = list(self.components)
        return d
