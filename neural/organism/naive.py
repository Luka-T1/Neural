"""Naivni organizam: bez urođenog motornog znanja (tabula rasa osim sopstvenog tela).

CONFIDENCE = 'speculative'

Šta organizam DOBIJA (delovi tela, ne znanje):
- 9 aferentnih kanala (receptori) i po 5 senzornih neurona na kanal (on/off polaritet je osobina
  receptora). Kanali su anonimni: organizam ne zna koji je dodir, koji propriocepcija, a koji miris.
- 4 motorne pule (motoneuroni); svaka pula pokreće jedan aktuator. Organizam ne zna šta aktuator
  radi, koji su parovi antagonisti ni kako se aktuatori kombinuju.
- ćelijske osobine: LIF membrana, refrakcija, adaptacija sa NASUMIČNIM vremenskim konstantama,
  spontani šum (analog fetalnih trzaja), intrinzička homeostaza praga.
- difuzni neuromodulator (DA) koji raste sa novošću sopstvenih senzacija, isto za sve kanale.

Šta organizam NEMA (uklonjeno u odnosu na `Organism`):
- half-center CPG, parove A/B, recipročnu inhibiciju, detune između A i B i A<->B masku;
- unapred zadat ritam (~1 Hz) i bilo kakvo podešavanje parametara prema zadatku;
- strukturu koja zna koji senzor ide kom motoru.
Sve veze (senzori -> skrivena mreža, unutar mreže, mreža -> motorne pule) su retke i nasumične,
a plastične su senzori -> E, E -> E i E -> motorne pule (DA-STDP, Izhikevich 2007). Koordinacija,
ritam i mapa senzor -> motor mogu da nastanu samo učenjem iz sopstvenog iskustva.

Ljudske komponente (COMPONENTS) dodaju se jedna po jedna i mogu se isključiti (ablacija):
- "twitches": spontani trzaji, kratki nasumični impulsi u JEDNU motornu pulu u isto vreme (analog
  miokloničnih trzaja u REM snu kod novorođenčadi; Blumberg; Petersson 2003). Daju čistu
  povratnu informaciju „šta se desi kad pomerim ovo“. Pula i trenutak su nasumični: nema znanja.
- "dep": samoorganizacija kroz povratnu spregu tela (Differential Extrinsic Plasticity, Der i
  Martius 2015, PNAS, doi 10.1073/pnas.1508400112). Senzorno-motorna mapa C (4x9) kreće od nule i
  uči se iz korelacije brzina sopstvenih senzacija sa zakašnjenjem; inverzni model M (kako se
  motorna komanda vidi u senzorima) uči se online iz eferentne kopije (LMS). Ovo je apstrakcija
  kičmeno-moždanih petlji na nivou brzina (ne spajkova); ASSUMPTION, nije validirano.
Redosled dodavanja je u COMPONENTS; sledeće (planirano) je u docs/naive_organism.md.

Interfejs je isti kao kod `Organism`: step((9,) nA, dt) -> (4,) nA.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from neural.mechanisms.da_stdp import DASTDP
from neural.organism.organism import N_ACT, N_SENS, PER_SENS, TAU_D_MS, noise_scale

CONFIDENCE = "speculative"
# redom kako se dodaju; podrazumevano su uključene sve implementirane
COMPONENTS = ("twitches", "dep")
PARAMS_META = {
    "twitch_rate_Hz": {"value": 2.0, "unit": "Hz", "source": "ASSUMPTION; Blumberg (trzaji u aktivnom snu su retki i pojedinačni)", "confidence": "speculative"},
    "dep_tau_ms": {"value": 1000.0, "unit": "ms", "source": "DerMartius2015 (tau 0.4-4 s)", "confidence": "hypothesis"},
    "dep_kappa": {"value": 1.4, "unit": "1", "source": "DerMartius2015 (kappa 0.96-2.2)", "confidence": "hypothesis"},
    "dep_delay_ms": {"value": 100.0, "unit": "ms", "source": "DerMartius2015 (theta 0.2 s); ASSUMPTION skraćeno prema tau_act 50 ms", "confidence": "speculative"},
    "topology": {"value": "random sparse", "unit": "-", "source": "ASSUMPTION: bez urođene strukture; jedini raspored je telesni (receptori, motorne pule)", "confidence": "speculative"},
    "tau_w_ms": {"value": "U(100, 800)", "unit": "ms", "source": "ASSUMPTION: heterogena adaptacija kao ćelijska osobina, nije podešena prema zadatku", "confidence": "speculative"},
    "ip_target_Hz": {"value": "E 5, motor 30", "unit": "Hz", "source": "Turrigiano2008; ASSUMPTION: ciljne frekvencije", "confidence": "hypothesis"},
    "tau_ip_ms": {"value": 5000.0, "unit": "ms", "source": "ASSUMPTION: ubrzana intrinzička homeostaza (biološki sati)", "confidence": "speculative"},
    "da": {"value": "novelty", "unit": "-", "source": "isti signal novosti kao Organism (docs/experiment_design.md (e))", "confidence": "speculative"},
}


@dataclass
class NaiveConfig:
    # ćelija (iste vrednosti kao Organism)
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
    # populacije
    n_exc: int = 100
    n_inh: int = 25
    motor_pool_size: int = 8
    p_conn: float = 0.1
    p_sens: float = 0.2
    p_motor: float = 0.2
    # adaptacija: nasumična po neuronu (ćelijska raznolikost, ne znanje)
    tau_w_lo_ms: float = 100.0
    tau_w_hi_ms: float = 800.0
    w_adapt_inc_pA: float = 6.0
    # pogon i spontani šum (nA)
    sensory_bias_nA: float = 0.12
    bias_exc_nA: float = 0.12
    bias_inh_nA: float = 0.14
    bias_motor_nA: float = 0.14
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
    # intrinzička homeostaza (pomeranje praga, mV)
    ip_target_exc_Hz: float = 5.0
    ip_target_motor_Hz: float = 30.0
    tau_ip_ms: float = 5000.0
    tau_rate_est_ms: float = 1000.0
    ip_gain_mV: float = 2.0
    ip_lo_mV: float = -10.0
    ip_hi_mV: float = 15.0
    # plastičnost
    eta: float = 0.02
    tau_c_ms: float = 1000.0
    tau_stdp_ms: float = 20.0
    A_plus: float = 1.0
    A_minus: float = 1.05
    # dopamin (novost; isto kao Organism)
    da_tonic: float = 0.1
    da_gain: float = 1.0
    da_cap: float = 10.0
    tau_stat_ms: float = 2000.0
    tau_habit_ms: float = 10000.0
    novelty_eps: float = 0.05
    # izlaz
    tau_rate_ms: float = 50.0
    out_gain_nA_per_Hz: float = 0.05
    # komponente (redosled iz COMPONENTS)
    components: tuple = COMPONENTS
    # spontani trzaji
    twitch_rate_Hz: float = 2.0
    twitch_dur_ms: float = 60.0
    twitch_nA: float = 1.5
    # DEP
    dep_update_ms: float = 1.0
    dep_tau_ms: float = 1000.0
    dep_kappa: float = 1.4
    dep_delay_ms: float = 100.0
    dep_tau_h_ms: float = 400.0
    dep_tau_stat_ms: float = 2000.0
    dep_lr_M: float = 0.002
    dep_gain_nA: float = 0.4
    dep_y_scale_Hz: float = 50.0

    def to_dict(self):
        return asdict(self)


class NaiveOrganism:
    kind = "naive"

    def __init__(self, config: NaiveConfig | None = None, seed: int = 0,
                 plasticity: bool = True, dopamine: bool = True):
        self.cfg = c = config or NaiveConfig()
        self.plasticity = bool(plasticity)
        self.dopamine = bool(dopamine)
        rng = np.random.default_rng(seed)
        self._rng = rng
        ns, ne, ni, m = N_SENS * PER_SENS, c.n_exc, c.n_inh, c.motor_pool_size
        self.sl_s = slice(0, ns)
        self.sl_e = slice(ns, ns + ne)
        self.sl_i = slice(ns + ne, ns + ne + ni)
        o = ns + ne + ni
        self.sl_m = slice(o, o + N_ACT * m)
        N = o + N_ACT * m
        self.N = N

        def rnd(npost, npre, p):
            return (rng.random((npost, npre)) < p).astype(float)

        We = np.zeros((N, N))
        Wi = np.zeros((N, N))

        def put(W, post, pre, mask, w):
            W[post, pre] = mask * w * rng.uniform(0.5, 1.5, mask.shape)

        s, e, i_, mo = self.sl_s, self.sl_e, self.sl_i, self.sl_m
        masks = {}
        masks["sens_exc"] = rnd(ne, ns, c.p_sens)
        put(We, e, s, masks["sens_exc"], c.w_sens_exc)
        put(We, i_, s, rnd(ni, ns, c.p_conn), c.w_sens_exc)
        masks["exc_exc"] = rnd(ne, ne, c.p_conn)
        np.fill_diagonal(masks["exc_exc"], 0.0)
        put(We, e, e, masks["exc_exc"], c.w_ee)
        put(We, i_, e, rnd(ni, ne, c.p_conn), c.w_ei)
        put(Wi, e, i_, rnd(ne, ni, c.p_conn), c.w_ie)
        put(Wi, i_, i_, rnd(ni, ni, c.p_conn), c.w_ii)
        masks["exc_motor"] = rnd(N_ACT * m, ne, c.p_motor)
        put(We, mo, e, masks["exc_motor"], c.w_exc_motor)
        # nasumična (nestruktuirana) inhibicija motornih pula; ista verovatnoća za sve pule
        put(Wi, mo, i_, rnd(N_ACT * m, ni, c.p_conn), c.w_inh_motor)
        np.fill_diagonal(We, 0.0)
        np.fill_diagonal(Wi, 0.0)
        self._WeT = np.ascontiguousarray(We.T)
        self._WiT = np.ascontiguousarray(Wi.T)

        self._blocks = {
            "sens_exc": (s, e, masks["sens_exc"]),
            "exc_exc": (e, e, masks["exc_exc"]),
            "exc_motor": (e, mo, masks["exc_motor"]),
        }
        w0_all = np.concatenate([We[po, pr][mk > 0] for pr, po, mk in self._blocks.values()])
        self._wmax = c.w_max_factor * float(w0_all.mean())
        g_da = c.eta * 1e-3
        self._g_da = g_da
        self.rules, self._rs = {}, {}
        for key, (pr, po, mk) in self._blocks.items():
            rule = DASTDP(n_pre=pr.stop - pr.start, n_post=po.stop - po.start, name=key,
                          tau_c=c.tau_c_ms, tau_d=TAU_D_MS, tau_plus=c.tau_stdp_ms,
                          tau_minus=c.tau_stdp_ms, A_plus=c.A_plus, A_minus=c.A_minus,
                          w_min=0.0, w_max=1.0, d_tonic=(g_da * c.da_tonic) if self.dopamine else 0.0)
            st = rule.init_state(None, rng)
            st["w"] = We[po, pr] / self._wmax * mk
            self.rules[key], self._rs[key] = rule, st

        self.V = c.E_L + rng.uniform(0, 8, N)
        self._V0 = self.V.copy()
        tau_w = rng.uniform(c.tau_w_lo_ms, c.tau_w_hi_ms, N)
        b = np.zeros(N)
        b[e] = c.w_adapt_inc_pA
        b[mo] = c.w_adapt_inc_pA
        self._tau_w, self._b = tau_w, b
        bias = np.zeros(N)
        bias[s] = c.sensory_bias_nA
        bias[e] = c.bias_exc_nA
        bias[i_] = c.bias_inh_nA
        bias[mo] = c.bias_motor_nA
        self._bias = bias
        pol = np.ones((N_SENS, PER_SENS))
        pol[:, 3:] = -1.0
        self._pol = pol.ravel()
        target = np.zeros(N)
        target[e] = c.ip_target_exc_Hz
        target[mo] = c.ip_target_motor_Hz
        self._ip_target = target
        self._ip_mask = target > 0
        unknown = set(c.components) - set(COMPONENTS)
        if unknown:
            raise ValueError(f"nepoznate komponente: {sorted(unknown)}; dozvoljeno {COMPONENTS}")
        self.components = tuple(k for k in COMPONENTS if k in c.components)
        # DEP: mape počinju od nule (bez znanja); M i C se uče, prenose se kroz reset
        self.dep_C = np.zeros((N_ACT, N_SENS))
        self.dep_M = np.zeros((N_ACT, N_SENS))
        self._init_dynamic()

    # --- stanje -----------------------------------------------------------

    def _init_dynamic(self):
        c, N = self.cfg, self.N
        self.V = self._V0.copy()
        self._ref = np.zeros(N)
        self._wad = np.zeros(N)
        self.ge = np.zeros(N)
        self.gi = np.zeros(N)
        self._rate = np.zeros(N_ACT)
        self._mu = np.zeros(N_SENS)
        self._var = np.full(N_SENS, c.novelty_eps ** 2)
        self._nbar = 0.0
        self._first = True
        self.da_phasic = 0.0
        self.novelty = 0.0
        self._k = 0
        self._noise_i = 512
        self._noise = None
        self._dt = None
        self._r_est = np.zeros(N)
        self.theta = np.zeros(N)
        self.last_spikes = np.zeros(N, bool)
        # trzaji
        self._tw_pool = -1
        self._tw_left = 0.0
        self.twitch = np.zeros(N_ACT)
        # DEP stanje
        self._dep_acc = 0.0
        self._dep_mu = None
        self._dep_var = np.ones(N_SENS)
        self._dep_xprev = np.zeros(N_SENS)
        self._dep_yprev = np.zeros(N_ACT)
        self._dep_hist: list = []
        self.dep_h = np.zeros(N_ACT)
        self.dep_y = np.zeros(N_ACT)

    def reset(self) -> None:
        """Vraća dinamičko stanje; zadržava naučene težine i pragove homeostaze (theta)."""
        theta = self.theta.copy()
        self._init_dynamic()
        self.theta = theta
        for key, rule in self.rules.items():
            st = self._rs[key]
            st["c"] = np.zeros_like(st["c"])
            st["x_pre"] = np.zeros_like(st["x_pre"])
            st["x_post"] = np.zeros_like(st["x_post"])
            st["d"] = np.full(1, rule.p["d_tonic"])

    def _consts(self, dt):
        c = self.cfg
        self._dt = dt
        self._noise_k = noise_scale(dt)
        self._d_ampa = np.exp(-dt / c.tau_ampa_ms)
        self._d_gaba = np.exp(-dt / c.tau_gaba_ms)
        self._d_w = np.exp(-dt / self._tau_w)
        self._d_rate = np.exp(-dt / c.tau_rate_ms)
        self._d_est = np.exp(-dt / c.tau_rate_est_ms)
        self._a_stat = dt / c.tau_stat_ms
        self._a_hab = dt / c.tau_habit_ms
        self._dep_every = max(1, int(round(c.dep_update_ms / dt)))
        self._dep_lag = max(1, int(round(c.dep_delay_ms / c.dep_update_ms)))

    # --- očitavanja (samo za posmatrača) ------------------------------------

    def populations(self) -> dict:
        return {"sens": self.sl_s, "exc": self.sl_e, "inh": self.sl_i, "motor": self.sl_m}

    def weight_matrices(self):
        return self._WeT.T.copy(), self._WiT.T.copy()

    def plastic_weights(self) -> np.ndarray:
        return np.concatenate([(self._rs[k]["w"] * self._wmax)[self._blocks[k][2] > 0] for k in self._blocks])

    def cross_weights(self) -> np.ndarray:
        """Plastične težine ka motornim pulama (nS); analog sprežnih težina za izveštaj."""
        return (self._rs["exc_motor"]["w"] * self._wmax)[self._blocks["exc_motor"][2] > 0]

    def motor_maps(self) -> np.ndarray:
        """(4, 4) sličnost ulaznih težina motornih pula (kosinus); raste kad pule dele pogon."""
        w = self._rs["exc_motor"]["w"].reshape(N_ACT, self.cfg.motor_pool_size, -1).mean(1)
        n = np.linalg.norm(w, axis=1) + 1e-12
        return (w @ w.T) / np.outer(n, n)

    # --- dinamika -----------------------------------------------------------

    def _novelty(self, s):
        c = self.cfg
        if self._first:
            self._mu = s.copy()
            self._first = False
        d = s - self._mu
        n = float((np.abs(d) / (np.sqrt(self._var) + c.novelty_eps)).sum() / N_SENS)
        self._mu = self._mu + self._a_stat * d
        self._var = self._var + self._a_stat * (d * d - self._var)
        phasic = c.da_gain * max(0.0, n - self._nbar)
        self._nbar += self._a_hab * (n - self._nbar)
        self.novelty = n
        return min(phasic, c.da_cap)

    def _twitch_step(self, dt):
        c = self.cfg
        self.twitch[:] = 0.0
        if self._tw_left > 0.0:
            self._tw_left -= dt
            self.twitch[self._tw_pool] = c.twitch_nA
        elif self._rng.random() < c.twitch_rate_Hz * dt * 1e-3:
            self._tw_pool = int(self._rng.integers(N_ACT))
            self._tw_left = c.twitch_dur_ms
            self.twitch[self._tw_pool] = c.twitch_nA

    def _dep_step(self, s, dt_u):
        """Jedan DEP korak na nivou brzina (svakih dep_update_ms)."""
        c = self.cfg
        if self._dep_mu is None:
            self._dep_mu = s.copy()
            self._dep_xprev = np.zeros(N_SENS)
        a = dt_u / c.dep_tau_stat_ms
        d = s - self._dep_mu
        self._dep_mu = self._dep_mu + a * d
        self._dep_var = self._dep_var + a * (d * d - self._dep_var)
        x = d / (np.sqrt(self._dep_var) + c.novelty_eps)
        y = self._rate / c.dep_y_scale_Hz
        xd = x - self._dep_xprev
        yd = y - self._dep_yprev
        self._dep_xprev, self._dep_yprev = x, y
        self._dep_hist.append(xd)
        if len(self._dep_hist) > self._dep_lag + 1:
            self._dep_hist.pop(0)
        if self.plasticity:
            # inverzni model iz eferentne kopije: yd ~ M xd
            self.dep_M += c.dep_lr_M * np.outer(yd - self.dep_M @ xd, xd)
            if len(self._dep_hist) > self._dep_lag:
                xd_old = self._dep_hist[0]
                C = self.dep_C + dt_u / c.dep_tau_ms * (np.outer(self.dep_M @ xd, xd_old) - self.dep_C)
                self.dep_C = c.dep_kappa * C / (np.linalg.norm(C) + 1e-12) if np.any(C) else C
        self.dep_h += dt_u / c.dep_tau_h_ms * (-self.dep_y)
        self.dep_y = np.tanh(self.dep_C @ x + self.dep_h)

    def _plasticity_step(self, t, dt, spk):
        da = self._g_da * self.da_phasic * dt / TAU_D_MS
        for key, rule in self.rules.items():
            pr, po, mk = self._blocks[key]
            st, _ = rule.step(t, dt, self._rs[key], {"pre_spikes": spk[pr], "post_spikes": spk[po], "da": da})
            st["w"] *= mk
            st["c"] *= mk
            self._rs[key] = st
            self._WeT[pr, po] = (st["w"] * self._wmax).T

    def step(self, sensory_current_nA: np.ndarray, dt_ms: float) -> np.ndarray:
        c = self.cfg
        dt = float(dt_ms)
        if dt != self._dt:
            self._consts(dt)
        s = np.asarray(sensory_current_nA, float)
        if s.size != N_SENS:
            raise ValueError(f"očekivano 9 aferentnih struja, dobijeno {s.size}")
        s = np.nan_to_num(s.reshape(N_SENS), nan=0.0, posinf=0.0, neginf=0.0)
        self.da_phasic = self._novelty(s) if self.dopamine else 0.0
        if self._noise is None or self._noise_i >= 512:
            self._noise = self._rng.standard_normal((512, self.N)) * c.noise_nA
            self._noise_i = 0
        I = self._bias + self._noise[self._noise_i] * self._noise_k
        self._noise_i += 1
        I[self.sl_s] += self._pol * np.repeat(s, PER_SENS)
        if "twitches" in self.components:
            self._twitch_step(dt)
            I[self.sl_m] += np.repeat(self.twitch, c.motor_pool_size)
        if "dep" in self.components:
            self._dep_acc += 1
            if self._dep_acc >= self._dep_every:
                self._dep_step(s, self._dep_acc * dt)
                self._dep_acc = 0
            I[self.sl_m] += np.repeat(c.dep_gain_nA * self.dep_y, c.motor_pool_size)
        V = self.V
        dV = (-c.gL_nS * (V - c.E_L) - self.ge * (V - c.E_ampa) - self.gi * (V - c.E_gaba)
              + 1000.0 * I - self._wad) / c.C_pF
        V = V + dt * dV
        V = np.where(self._ref > 0, c.V_reset, V)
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
        cnt = spk[self.sl_m].reshape(N_ACT, -1).sum(1)
        self._rate = self._rate * self._d_rate + cnt / c.motor_pool_size * (1000.0 / c.tau_rate_ms)
        # intrinzička homeostaza praga (ćelijska osobina; nije vezana za zadatak)
        self._r_est = self._r_est * self._d_est + spk * (1000.0 / c.tau_rate_est_ms)
        if self.plasticity:
            m = self._ip_mask
            err = (self._r_est[m] - self._ip_target[m]) / self._ip_target[m]
            self.theta[m] = np.clip(self.theta[m] + dt / c.tau_ip_ms * c.ip_gain_mV * err,
                                    c.ip_lo_mV, c.ip_hi_mV)
        self.last_spikes = spk
        self._k += 1
        if self.plasticity:
            self._plasticity_step(self._k * dt, dt, spk)
        return np.maximum(0.0, c.out_gain_nA_per_Hz * self._rate)
