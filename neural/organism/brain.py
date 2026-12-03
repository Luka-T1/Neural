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
- "predictive": model sveta sa stanjem i nesigurnošću (neural/organism/predictive.py): rezervoar
  pamti istoriju, ansambl čitača predviđa osećaje 10 i 100 ms unapred; neslaganje čitača je „ne znam“,
  zajednička greška je šum. Kad postoji, apstrakcija i radoznalost koriste njega umesto malog mozga.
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

from neural.organism.anatomy import N_AFFERENT, N_MUSCLE, IA, IB, SKIN, VESTIBULAR, VISION, antagonist
from neural.organism.predictive import PredictiveModel

def _seq(entropy):
    """Izvor slučajnosti života; None = operativni sistem (pravi izvor entropije)."""
    return entropy if isinstance(entropy, np.random.SeedSequence) else np.random.SeedSequence(entropy)


COMPONENTS = ("reflexes", "twitches", "dep", "istdp", "cerebellum", "predictive", "curiosity", "sleep",
              "abstraction", "babbling", "memory")
EXTERO = SKIN + VESTIBULAR + VISION   # kanali kroz koje se oseća ono što nije samo sopstveni mišić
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
    # model sveta (rezervoar + ansambl)
    wm_n_res: int = 200
    wm_heads: int = 4
    wm_step_ms: float = 10.0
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


class Brain:
    kind = "human"

    def __init__(self, config: BrainConfig | None = None, genome_seed: int = 0, entropy=None,
                 plasticity: bool = True, dopamine: bool = True):
        self.cfg = c = config or BrainConfig()
        unknown = set(c.components) - set(COMPONENTS)
        if unknown:
            raise ValueError(f"nepoznate komponente: {sorted(unknown)}; dozvoljeno {COMPONENTS}")
        self.components = tuple(k for k in COMPONENTS if k in c.components)
        self.plasticity = bool(plasticity)
        self.dopamine = bool(dopamine)
        self.genome_seed = int(genome_seed)
        g = np.random.default_rng(self.genome_seed)          # anatomija
        ss = _seq(entropy)                  # život
        self.entropy = int(ss.entropy)
        self._rng = np.random.default_rng(ss)

        ns, ne, ni, m = N_AFFERENT * PER_AFF, c.n_exc, c.n_inh, c.motor_pool_size
        self.sl_s = slice(0, ns)
        self.sl_e = slice(ns, ns + ne)
        self.sl_i = slice(ns + ne, ns + ne + ni)
        o = ns + ne + ni
        self.sl_m = slice(o, o + N_MUSCLE * m)
        self.N = N = o + N_MUSCLE * m

        def rnd(npost, npre, p):
            return (g.random((npost, npre)) < p).astype(float)

        We = np.zeros((N, N))
        Wi = np.zeros((N, N))

        def put(W, post, pre, mask, w):
            W[post, pre] = mask * w * g.uniform(0.5, 1.5, mask.shape)

        s, e, i_, mo = self.sl_s, self.sl_e, self.sl_i, self.sl_m
        self._masks = {}
        self._masks["sens_exc"] = rnd(ne, ns, c.p_sens)
        put(We, e, s, self._masks["sens_exc"], c.w_sens_exc)
        put(We, i_, s, rnd(ni, ns, c.p_conn), c.w_sens_exc)
        mk = rnd(ne, ne, c.p_conn)
        np.fill_diagonal(mk, 0.0)
        self._masks["exc_exc"] = mk
        put(We, e, e, mk, c.w_ee)
        put(We, i_, e, rnd(ni, ne, 2 * c.p_conn), c.w_ei)
        self._masks["inh_exc"] = rnd(ne, ni, 2 * c.p_conn)
        put(Wi, e, i_, self._masks["inh_exc"], c.w_ie)
        put(Wi, i_, i_, rnd(ni, ni, 2 * c.p_conn), c.w_ii)
        self._masks["exc_motor"] = rnd(N_MUSCLE * m, ne, c.p_motor)
        put(We, mo, e, self._masks["exc_motor"], c.w_exc_motor)
        put(Wi, mo, i_, rnd(N_MUSCLE * m, ni, c.p_conn), c.w_inh_motor)
        if "reflexes" in self.components:
            self._spinal(We, Wi)
        np.fill_diagonal(We, 0.0)
        np.fill_diagonal(Wi, 0.0)
        self._WeT = np.ascontiguousarray(We.T)
        self._WiT = np.ascontiguousarray(Wi.T)

        # plastični blokovi DA-STDP: (pre, post, maska, težine u nS)
        self._blocks = {}
        for key, (pr, po) in {"sens_exc": (s, e), "exc_exc": (e, e), "exc_motor": (e, mo)}.items():
            self._blocks[key] = (pr, po, self._masks[key], We[po, pr].copy())
        w0 = np.concatenate([b[3][b[2] > 0] for b in self._blocks.values()])
        self._wmax = c.w_max_factor * float(w0.mean())
        self._w_ie = Wi[e, i_].copy()
        self._w_ie_max = 10.0 * c.w_ie

        self._V0 = c.E_L + g.uniform(0, 8, N)
        self._tau_w = g.uniform(c.tau_w_lo_ms, c.tau_w_hi_ms, N)
        b = np.zeros(N)
        b[e] = c.w_adapt_inc_pA
        b[mo] = c.w_adapt_inc_pA
        self._b = b
        bias = np.zeros(N)
        bias[s] = c.sensory_bias_nA
        bias[e] = c.bias_exc_nA
        bias[i_] = c.bias_inh_nA
        bias[mo] = c.bias_motor_nA
        self._bias = bias
        target = np.zeros(N)
        target[e] = c.ip_target_exc_Hz
        target[mo] = c.ip_target_motor_Hz
        self._ip_target = target
        self._ip_mask = target > 0
        # mape koje kreću od nule
        self.dep_C = np.zeros((N_MUSCLE, N_AFFERENT))
        self.dep_M = np.zeros((N_MUSCLE, N_AFFERENT))
        self.cb_W = np.zeros((N_AFFERENT, N_AFFERENT + N_MUSCLE + 1))
        self.theta = np.zeros(N)
        self._dt = None
        self._init_dynamic()
        self.wm = None
        if "predictive" in self.components:
            # poseban tok genoma: dodavanje komponente ne menja ostatak anatomije
            self.wm = PredictiveModel(N_AFFERENT, N_MUSCLE, np.random.default_rng([self.genome_seed, 7]),
                                 n_res=c.wm_n_res, n_heads=c.wm_heads, step_ms=c.wm_step_ms,
                                 eval_channels=SKIN + VESTIBULAR)   # ocena na dodiru i ravnoteži (isto sa vidom i bez)
        self._wm_acc = 0.0

    def _spinal(self, We, Wi):
        """Urođeno kičmeno ožičenje (isto za svaki zadatak)."""
        c, m = self.cfg, self.cfg.motor_pool_size
        so = self.sl_s.start
        mo = self.sl_m.start
        for k in range(N_MUSCLE):
            pool = slice(mo + k * m, mo + (k + 1) * m)
            anta = slice(mo + antagonist(k) * m, mo + (antagonist(k) + 1) * m)
            ia = so + IA[k] * PER_AFF
            ib = so + IB[k] * PER_AFF
            for j in (ia, ia + 1):            # on-neuroni vretena Ia
                We[pool, j] += c.w_ia_homonymous
                Wi[anta, j] += c.w_ia_reciprocal
            for j in (ib, ib + 1):            # on-neuroni tetive Ib
                Wi[pool, j] += c.w_ib_autogenic

    # ------------------------------------------------------------ stanje
    def _init_dynamic(self):
        c, N = self.cfg, self.N
        self.V = self._V0.copy()
        self._ref = np.zeros(N)
        self._wad = np.zeros(N)
        self.ge = np.zeros(N)
        self.gi = np.zeros(N)
        self._rate = np.zeros(N_MUSCLE)
        self.u = np.zeros(N_MUSCLE)
        self._r_est = np.zeros(N)
        self.last_spikes = np.zeros(N, bool)
        self._k = 0
        self._noise = None
        self._noise_i = 1 << 30
        # DA-STDP
        self._elig = {k: np.zeros_like(b[3]) for k, b in self._blocks.items()}
        self._x = np.zeros(N)             # presinaptički trag (sve ćelije)
        self._acc_plast = 0.0
        # iSTDP
        self._xi = np.zeros(N)
        # dopamin
        self.da_phasic = 0.0
        self.novelty = 0.0
        self.lp = 0.0
        self._mu = None
        self._var = np.full(N_AFFERENT, c.novelty_eps ** 2)
        self._nbar = 0.0
        # mali mozak
        self._cb_in = np.zeros(N_AFFERENT)
        self._cb_hist = []
        self._cb_acc = 0.0
        self.pred = np.zeros(N_AFFERENT)
        self.pred_err = np.zeros(N_AFFERENT)
        self._e2f = np.zeros(N_AFFERENT)
        self._e2s = np.zeros(N_AFFERENT)
        self.surprise = 0.0
        # san
        self.sleep_pressure = 0.2
        self.asleep = False
        # trzaji
        self._tw_pool = -1
        self._tw_left = 0.0
        self.twitch = np.zeros(N_MUSCLE)
        # DEP
        self._dep_acc = 0.0
        self._dep_mu = None
        self._dep_var = np.ones(N_AFFERENT)
        self._dep_xprev = np.zeros(N_AFFERENT)
        self._dep_yprev = np.zeros(N_MUSCLE)
        self._dep_hist = []
        self.dep_h = np.zeros(N_MUSCLE)
        self.dep_y = np.zeros(N_MUSCLE)
        # apstrakcija
        ne_ = len(EXTERO)
        self._abs_acc = 0.0
        self._abs_eval = 0.0
        self._abs_prev = None
        self._abs_pprev = None
        self.C_exp = np.zeros((ne_, ne_))
        self.C_res = np.zeros((ne_, ne_))
        self.dims_self = 0.0
        self.anomalies = 0
        self.anomaly_dirs = np.zeros((0, ne_))
        self._anom_persist = np.zeros(ne_)
        self.res_spectrum = np.zeros(ne_)
        # brbljanje
        self.goal = np.zeros(ne_)
        self.goal_kind = "nema"
        self._goal_t = 1e18
        self._goal_x0 = np.zeros(ne_)
        self.goal_prog = 0.0
        self._goal_prev = 0.0
        self._r_bar = 0.0
        self.da_goal = 0.0
        self._pxi = np.zeros(N_MUSCLE)
        self.P_pol = np.zeros((N_MUSCLE, 2 * ne_ + 1))
        self._z = np.zeros(2 * ne_ + 1)
        self._mem = []

    def _consts(self, dt):
        c = self.cfg
        self._dt = dt
        self._noise_k = math.sqrt(0.1 / dt)
        self._d_ampa = math.exp(-dt / c.tau_ampa_ms)
        self._d_gaba = math.exp(-dt / c.tau_gaba_ms)
        self._d_w = np.exp(-dt / self._tau_w)
        self._d_rate = math.exp(-dt / c.tau_rate_ms)
        self._d_est = math.exp(-dt / c.tau_rate_est_ms)
        self._d_stdp = math.exp(-dt / c.tau_stdp_ms)
        self._d_cbin = math.exp(-dt / c.cb_tau_in_ms)

    # ------------------------------------------------- očitavanja (posmatrač)
    def populations(self) -> dict:
        return {"sens": self.sl_s, "exc": self.sl_e, "inh": self.sl_i, "motor": self.sl_m}

    def plastic_weights(self) -> np.ndarray:
        return np.concatenate([b[3][b[2] > 0] for b in self._blocks.values()])

    def ei_balance(self) -> float:
        return float(self._w_ie[self._masks["inh_exc"] > 0].mean())

    def state(self) -> dict:
        wm = {}
        if self.wm is not None:
            g = self.wm.gain_vs_linear()
            wm = {"wm_mse": self.wm.mse.tolist(), "wm_gain": g, "wm_epi": self.wm.epi.tolist(), "wm_lp": self.wm.lp}
        return {**wm, "da": self.da_phasic, "lp": self._lp_used(), "novelty": self.novelty,
                "dims_self": self.dims_self, "anomalies": self.anomalies, "goal_kind": self.goal_kind,
                "goal_prog": self.goal_prog, "da_goal": self.da_goal, "pol_norm": float(np.linalg.norm(self.P_pol)),
                "surprise": self.surprise, "sleep_pressure": self.sleep_pressure,
                "asleep": self.asleep, "twitch": self.twitch.copy()}

    # ------------------------------------------------------------ delovi
    def _lp_used(self):
        return self.wm.lp if self.wm is not None else self.lp

    def _novelty(self, s):
        c = self.cfg
        if self._mu is None:
            self._mu = s.copy()
        a_stat = self._dt / c.tau_stat_ms
        d = s - self._mu
        n = float((np.abs(d) / (np.sqrt(self._var) + c.novelty_eps)).mean())
        self._mu += a_stat * d
        self._var += a_stat * (d * d - self._var)
        ph = c.da_gain * max(0.0, n - self._nbar)
        self._nbar += self._dt / c.tau_habit_ms * (n - self._nbar)
        self.novelty = n
        return min(ph, c.da_cap)

    def _cerebellum(self, dt_u):
        """Model unapred: f(t - delay) -> osećaj(t). LMS kao paralelna vlakna/penjuća vlakna."""
        c = self.cfg
        f = np.concatenate([self._cb_in, self._rate / c.r_max_Hz, [1.0]])
        self._cb_hist.append(f)
        lag = max(1, int(round(c.cb_delay_ms / c.cb_every_ms)))
        if len(self._cb_hist) <= lag:
            return
        f_old = self._cb_hist.pop(0)
        self.pred = self.cb_W @ f_old
        e = self._cb_in - self.pred
        self.pred_err = e
        if self.plasticity:
            self.cb_W += c.cb_lr * np.outer(e, f_old) / (1.0 + float(f_old @ f_old))
        e2 = e * e
        self._e2f += dt_u / c.lp_tau_fast_ms * (e2 - self._e2f)
        self._e2s += dt_u / c.lp_tau_slow_ms * (e2 - self._e2s)
        tot = float(self._e2s.sum()) + 1e-6
        self.lp = float(np.maximum(self._e2s - self._e2f, 0.0).sum()) / tot
        self.surprise = float(e2.sum()) / tot

    def _twitch_step(self, dt):
        c = self.cfg
        self.twitch[:] = 0.0
        if "sleep" in self.components:
            rate = c.twitch_rate_sleep_Hz if self.asleep else c.twitch_rate_wake_Hz
        else:
            rate = c.twitch_rate_Hz
        if self._tw_left > 0.0:
            self._tw_left -= dt
            self.twitch[self._tw_pool] = c.twitch_nA
        elif self._rng.random() < rate * dt * 1e-3:
            self._tw_pool = int(self._rng.integers(N_MUSCLE))
            self._tw_left = c.twitch_dur_ms
            self.twitch[self._tw_pool] = c.twitch_nA

    def _dep_step(self, s, dt_u):
        c = self.cfg
        if self._dep_mu is None:
            self._dep_mu = s.copy()
        a = dt_u / c.dep_tau_stat_ms
        d = s - self._dep_mu
        self._dep_mu += a * d
        self._dep_var += a * (d * d - self._dep_var)
        x = d / (np.sqrt(self._dep_var) + c.novelty_eps)
        y = self._rate / c.r_max_Hz
        xd = x - self._dep_xprev
        yd = y - self._dep_yprev
        self._dep_xprev, self._dep_yprev = x, y
        self._dep_hist.append(xd)
        lag = max(1, int(round(c.dep_delay_ms / c.dep_update_ms)))
        if len(self._dep_hist) > lag + 1:
            self._dep_hist.pop(0)
        if self.plasticity:
            self.dep_M += c.dep_lr_M * np.outer(yd - self.dep_M @ xd, xd)
            if len(self._dep_hist) > lag:
                C = self.dep_C + dt_u / c.dep_tau_ms * (np.outer(self.dep_M @ xd, self._dep_hist[0]) - self.dep_C)
                nC = float(np.linalg.norm(C))
                self.dep_C = c.dep_kappa * C / nC if nC > 0 else C
        self.dep_h += dt_u / c.dep_tau_h_ms * (-self.dep_y)
        self.dep_y = np.tanh(self.dep_C @ x + self.dep_h)

    def _abstraction(self, dt_u):
        """Šta od promena osećaja objašnjava sopstveni pokret, a šta ostaje neobjašnjeno."""
        c = self.cfg
        ex = list(EXTERO)
        if self.wm is not None:
            x, p, r = self.wm.z[ex], self.wm.pred[-1][ex], self.wm.err[-1][ex]   # horizont 100 ms
        else:
            x, p, r = self._cb_in[ex], self.pred[ex], self.pred_err[ex]
        if self._abs_prev is None:
            self._abs_prev, self._abs_pprev = x.copy(), p.copy()
            return
        dp = p - self._abs_pprev
        self._abs_prev, self._abs_pprev = x.copy(), p.copy()
        a = dt_u / c.abs_tau_ms
        self.C_exp += a * (np.outer(dp, dp) - self.C_exp)
        self.C_res += a * (np.outer(r, r) - self.C_res)
        self._abs_eval += dt_u
        if self._abs_eval < c.abs_eval_ms:
            return
        self._abs_eval = 0.0
        ev = np.clip(np.linalg.eigvalsh(self.C_exp), 0.0, None)
        self.dims_self = float(ev.sum() ** 2 / (ev @ ev + 1e-30))
        w, V = np.linalg.eigh(self.C_res)
        w = np.clip(w, 0.0, None)
        self.res_spectrum = w[::-1].copy()
        # šum ostatka = medijana aktivnih pravaca (kanali koji se nikad ne pobude ne smeju spustiti prag)
        act = w[w > 1e-3 * (w.max() + 1e-30)]
        floor = float(np.median(act)) + 1e-12 if len(act) else 1.0
        strong = w > c.abs_anomaly_factor * floor
        self._anom_persist = 0.98 * self._anom_persist + 0.02 * strong[::-1]
        k = int((self._anom_persist > c.abs_persist).sum())
        self.anomalies = k
        self.anomaly_dirs = V[:, ::-1][:, :k].T.copy() if k else np.zeros((0, len(EXTERO)))

    def _babble(self, dt):
        """Cilj u prostoru osećaja, politika sa perturbacijom čvora, nagrada = napredak ka cilju."""
        c = self.cfg
        x = self._cb_in[list(EXTERO)]
        self._goal_t += dt
        if self._goal_t >= c.goal_ms:
            self._goal_t = 0.0
            ne_ = len(EXTERO)
            if len(self.anomaly_dirs) and self._rng.random() < c.goal_anomaly_p:
                d = self.anomaly_dirs[int(self._rng.integers(len(self.anomaly_dirs)))]
                self.goal_kind = "anomalija"
            else:
                d = self._rng.standard_normal(ne_)
                self.goal_kind = "slučajan"
            self.goal = d / (np.linalg.norm(d) + 1e-12) * (1 if self._rng.random() < 0.5 else -1)
            self._goal_x0 = x.copy()
            self._goal_prev = 0.0
        prog = float(self.goal @ (x - self._goal_x0))
        r = (prog - self._goal_prev) * 1000.0 / dt
        self._goal_prev = prog
        self.goal_prog = prog
        self._r_bar += dt / 2000.0 * (r - self._r_bar)
        adv = r - self._r_bar
        self.da_goal = c.goal_da_gain * max(0.0, adv) * 1e-3
        # politika: perturbacija čvora (Ornstein-Uhlenbeck šum na izlaz)
        a = dt / c.pol_tau_noise_ms
        self._pxi += -a * self._pxi + math.sqrt(2 * a) * self._rng.standard_normal(N_MUSCLE)
        z = np.concatenate([x - self._goal_x0, self.goal, [1.0]])
        self._z = z
        if self.plasticity and not self.asleep:
            upd = c.pol_lr * dt * 1e-3 * adv * np.outer(self._pxi, z)
            self.P_pol += upd
            if "memory" in self.components and adv > 0:
                self._mem.append((adv, np.outer(self._pxi, z)))
                if len(self._mem) > 4 * c.mem_size:
                    self._mem.sort(key=lambda t: -t[0])
                    del self._mem[c.mem_size:]
        n = np.linalg.norm(self.P_pol)
        if n > 5.0:
            self.P_pol *= 5.0 / n
        return c.pol_gain_nA * np.tanh(self.P_pol @ z) + c.pol_noise_nA * self._pxi

    def _replay(self, dt):
        """San: ponovno puštanje najboljih pokušaja (konsolidacija)."""
        c = self.cfg
        if not self._mem or not self.plasticity:
            return
        if self._rng.random() < dt / 100.0:
            adv, g = self._mem[int(self._rng.integers(len(self._mem)))]
            self.P_pol += c.mem_replay_lr * adv * 1e-3 * g

    def _sleep_step(self, dt):
        c = self.cfg
        if self.asleep:
            self.sleep_pressure -= dt / c.sleep_tau_sleep_ms * self.sleep_pressure
            if self.sleep_pressure < c.sleep_off or self.surprise > c.arousal_surprise:
                self.asleep = False
        else:
            self.sleep_pressure += dt / c.sleep_tau_wake_ms * (1.0 - self.sleep_pressure)
            if self.sleep_pressure > c.sleep_on:
                self.asleep = True

    def _plasticity(self, spk, dt):
        c = self.cfg
        self._x *= self._d_stdp
        idx = np.flatnonzero(spk)
        for key, (pr, po, mk, w) in self._blocks.items():
            el = self._elig[key]
            post = idx[(idx >= po.start) & (idx < po.stop)] - po.start
            pre = idx[(idx >= pr.start) & (idx < pr.stop)] - pr.start
            if post.size:
                el[post] += c.A_plus * self._x[pr][None, :] * mk[post]
            if pre.size:
                el[:, pre] -= c.A_minus * self._x[po][:, None] * mk[:, pre]
        self._x[idx] += 1.0
        if "istdp" in self.components:
            e_, i_ = self.sl_e, self.sl_i
            self._xi *= self._d_stdp
            alpha = 2.0 * c.istdp_rho0_Hz * c.tau_stdp_ms * 1e-3
            pi = idx[(idx >= i_.start) & (idx < i_.stop)] - i_.start
            pe = idx[(idx >= e_.start) & (idx < e_.stop)] - e_.start
            mk = self._masks["inh_exc"]
            if pi.size or pe.size:
                if pi.size:
                    self._w_ie[:, pi] += c.eta_i * (self._xi[e_][:, None] - alpha) * mk[:, pi]
                if pe.size:
                    self._w_ie[pe] += c.eta_i * self._xi[i_][None, :] * mk[pe]
                np.clip(self._w_ie, 0.0, self._w_ie_max, out=self._w_ie)
            self._xi[idx] += 1.0
        self._acc_plast += dt
        if self._acc_plast >= c.plast_every_ms:
            T = self._acc_plast
            self._acc_plast = 0.0
            dec = math.exp(-T / c.tau_c_ms)
            d = (c.da_tonic + self.da_phasic) if self.dopamine else 0.0
            for key, (pr, po, mk, w) in self._blocks.items():
                el = self._elig[key]
                el *= dec
                if d > 0:
                    w += c.eta * d * T * el * self._wmax / 10.0
                    np.clip(w, 0.0, self._wmax, out=w)
                    w *= mk
                    self._WeT[pr, po] = w.T
            if "istdp" in self.components:
                self._WiT[self.sl_i, self.sl_e] = self._w_ie.T

    # ------------------------------------------------------------- korak
    def step(self, afferent_nA, dt_ms: float = 1.0) -> np.ndarray:
        c = self.cfg
        dt = float(dt_ms)
        if dt != self._dt:
            self._consts(dt)
        s = np.asarray(afferent_nA, float)
        if s.shape != (N_AFFERENT,):
            raise ValueError(f"očekivano {N_AFFERENT} aferentnih struja, dobijeno {s.shape}")
        s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
        comps = self.components
        if "sleep" in comps:
            self._sleep_step(dt)
        sg = c.sleep_sensory_gain if self.asleep else 1.0
        # mali mozak i dopamin
        self._cb_in += (1.0 - self._d_cbin) * (s - self._cb_in)
        if "cerebellum" in comps:
            self._cb_acc += dt
            if self._cb_acc >= c.cb_every_ms:
                self._cerebellum(self._cb_acc)
                self._cb_acc = 0.0
        if self.wm is not None:
            self._wm_acc += dt
            if self._wm_acc >= c.wm_step_ms:
                self._wm_acc = 0.0
                self.wm.step(self._cb_in, self._rate / c.r_max_Hz, learn=self.plasticity)
        if "abstraction" in comps and ("cerebellum" in comps or self.wm is not None):
            self._abs_acc += dt
            if self._abs_acc >= c.abs_every_ms:
                self._abstraction(self._abs_acc)
                self._abs_acc = 0.0
        pol = None
        if "babbling" in comps and not self.asleep:
            pol = self._babble(dt)
        elif "memory" in comps and self.asleep:
            self._replay(dt)
        if not self.dopamine or self.asleep:
            self.da_phasic = 0.0
        elif "curiosity" in comps and ("cerebellum" in comps or self.wm is not None):
            self.da_phasic = min(c.lp_gain * self._lp_used() + self.da_goal, c.da_cap)
        else:
            self.da_phasic = min(self._novelty(s) + self.da_goal, c.da_cap)
        # ulaz
        if self._noise_i >= 256:
            self._noise = self._rng.standard_normal((256, self.N)) * (c.noise_nA * self._noise_k)
            self._noise_i = 0
        I = self._bias + self._noise[self._noise_i]
        self._noise_i += 1
        raw = c.aff_gain_nA * sg * s
        err = c.err_gain_nA * sg * self.pred_err
        sens = np.empty((N_AFFERENT, PER_AFF))
        sens[:, 0] = raw
        sens[:, 1] = raw
        sens[:, 2] = -raw
        sens[:, 3] = err
        sens[:, 4] = -err
        I[self.sl_s] += sens.ravel()
        mot = np.zeros(N_MUSCLE)
        if "twitches" in comps:
            self._twitch_step(dt)
            mot += self.twitch
        if "dep" in comps:
            self._dep_acc += dt
            if self._dep_acc >= c.dep_update_ms:
                self._dep_step(s, self._dep_acc)
                self._dep_acc = 0.0
            mot += c.dep_gain_nA * self.dep_y
        if pol is not None:
            mot += pol
        I[self.sl_m] += np.repeat(mot, c.motor_pool_size)
        # membrana (eksponencijalni Euler, stabilan i pri dt = 1 ms)
        gt = c.gL_nS + self.ge + self.gi
        Vinf = (c.gL_nS * c.E_L + self.ge * c.E_ampa + self.gi * c.E_gaba + 1000.0 * I - self._wad) / gt
        V = Vinf + (self.V - Vinf) * np.exp(-dt * gt / c.C_pF)
        ref = self._ref > 0
        V[ref] = c.V_reset
        self._ref -= dt
        spk = V >= (c.V_th + self.theta)
        V[spk] = c.V_reset
        self._ref[spk] = c.t_ref_ms
        self.V = V
        self._wad = self._wad * self._d_w + self._b * spk
        self.ge *= self._d_ampa
        self.gi *= self._d_gaba
        idx = np.flatnonzero(spk)
        if idx.size:
            self.ge += self._WeT[idx].sum(0)
            self.gi += self._WiT[idx].sum(0)
        cnt = spk[self.sl_m].reshape(N_MUSCLE, -1).mean(1)
        self._rate = self._rate * self._d_rate + cnt * (1000.0 / c.tau_rate_ms) * (1.0 - self._d_rate) * c.tau_rate_ms / dt
        self._r_est = self._r_est * self._d_est + spk * (1000.0 / c.tau_rate_est_ms) * (1.0 - self._d_est) * c.tau_rate_est_ms / dt
        if self.plasticity:
            m = self._ip_mask
            e = (self._r_est[m] - self._ip_target[m]) / self._ip_target[m]
            self.theta[m] = np.clip(self.theta[m] + dt / c.tau_ip_ms * c.ip_gain_mV * e, c.ip_lo_mV, c.ip_hi_mV)
            self._plasticity(spk, dt)
        self.last_spikes = spk
        self._k += 1
        gain = c.sleep_motor_gain if self.asleep else 1.0
        u = np.clip(self._rate / c.r_max_Hz, 0.0, 1.0) * gain
        if self.asleep and "twitches" in comps:
            # trzaji u snu prolaze kroz atoniju (REM trzaji)
            u = np.maximum(u, np.clip(self._rate / c.r_max_Hz, 0.0, 1.0) * (self.twitch > 0))
        self.u = u
        return u
