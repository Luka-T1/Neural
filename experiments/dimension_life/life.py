"""Jedan život: rođenje, telo, svet, mozak. Posmatrač beleži; organizam ne dobija ništa od posmatrača.

Uslovi:
- full: ceo mozak uči;
- frozen: isto telo i mozak, bez ikakvog učenja;
- no_da: bez dopamina;
- random_motor: mišići dobijaju nasumične komande (isto telo, bez mozga);
- scripted_gait: ručno napisan hod koji zna rešenje (samo dokaz da je izlaz fizički moguć; to je znanje posmatrača).
"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from neural.organism.anatomy import N_MUSCLE, N_AFFERENT
from neural.organism.brain import Brain, BrainConfig, COMPONENTS
from neural.soma import Soma
from neural.worlds import make_world, PRESETS

def _seq(entropy):
    """Izvor slučajnosti života; None = operativni sistem (pravi izvor entropije)."""
    return entropy if isinstance(entropy, np.random.SeedSequence) else np.random.SeedSequence(entropy)


__all__ = ["run_life", "make_controller", "CONDITIONS", "_frame", "_seq"]

CONDITIONS = ("full", "frozen", "no_da", "random_motor", "scripted_gait")


class RandomMotor:
    """Nasumične komande sa sporim promenama (isti spektar kao spontana aktivnost)."""

    def __init__(self, entropy=None):
        self._rng = np.random.default_rng(_seq(entropy))
        self.u = np.zeros(N_MUSCLE)
        self._target = np.zeros(N_MUSCLE)

    def step(self, aff, dt):
        if self._rng.random() < dt / 200.0:
            self._target = self._rng.random(N_MUSCLE) * (self._rng.random(N_MUSCLE) < 0.4)
        self.u += dt / 50.0 * (self._target - self.u)
        return self.u.copy()


class ScriptedGait:
    """Znanje posmatrača: bočno puzanje sa prebacivanjem težine i povremenom rotacijom trupa."""

    def __init__(self, period_ms=800.0):
        self.period = period_ms
        self.t = 0.0

    def step(self, aff, dt):
        ph = (self.t % self.period) / self.period
        cyc = int(self.t // self.period)
        self.t += dt
        u = np.zeros(N_MUSCLE)
        if ph < .25:
            u[5] = 1; u[7] = .5
        elif ph < .5:
            u[5] = 1; u[6] = 1
        elif ph < .75:
            u[4] = 1; u[6] = 1
        else:
            u[4] = 1; u[7] = 1
        if cyc % 12 == 11:      # svaki dvanaesti ciklus: rasterećena glava i uvrtanje
            u[:] = 0; u[3] = 1; u[8] = 1.0 if ph < .5 else 0.0
        return u


def make_controller(cond, components=COMPONENTS, genome_seed=0, entropy=None, brain_cfg=None):
    if cond == "random_motor":
        return RandomMotor(entropy)
    if cond == "scripted_gait":
        return ScriptedGait()
    cfg = brain_cfg or BrainConfig()
    cfg = replace(cfg, components=tuple(components))
    return Brain(cfg, genome_seed=genome_seed, entropy=entropy,
                 plasticity=(cond != "frozen"), dopamine=(cond != "no_da"))


def run_life(cond="full", world="rov", dims=3, genome_seed=0, duration_s=120.0, dt_ms=1.0,
             components=COMPONENTS, entropy=None, geometry_seed=None, record_every_ms=0.0,
             brain_cfg=None, learn_every_ms=2000.0):
    """Vraća rezultat života. entropy=None: pravi izvor slučajnosti (upisuje se u rezultat)."""
    ss = _seq(entropy)
    kids = ss.spawn(3)
    soma = Soma(entropy=kids[1])
    w = make_world(world, dims=dims if world == "rov" else None,
                   geometry_seed=genome_seed if geometry_seed is None else geometry_seed,
                   entropy=kids[0], body=soma.physique())
    ctl = make_controller(cond, components, genome_seed, kids[2], brain_cfg)
    D = w.spec.dims
    n = int(round(duration_s * 1000.0 / dt_ms))
    rec_k = int(round(record_every_ms / dt_ms)) if record_every_ms > 0 else 0
    frames, learn = [], []
    learn_k = int(round(learn_every_ms / dt_ms))
    aff = np.zeros(N_AFFERENT)
    t0 = time.time()
    u = np.zeros(N_MUSCLE)
    slept = 0.0
    is_brain = isinstance(ctl, Brain)
    spk_acc = np.zeros(ctl.N, bool) if (rec_k and is_brain) else None
    for k in range(n):
        u = ctl.step(aff, dt_ms)
        g = w.geometry()
        drv = soma.drive(u, g, dt_ms)
        con = w.step(drv, dt_ms)
        aff = soma.sense(con, dt_ms)
        if is_brain and ctl.asleep:
            slept += dt_ms
        if rec_k:
            if spk_acc is not None:
                spk_acc |= ctl.last_spikes
            if (k + 1) % rec_k == 0:
                frames.append(_frame(w, soma, ctl, u, aff, spk_acc))
                if spk_acc is not None:
                    spk_acc[:] = False
            if is_brain and learn_k and (k + 1) % learn_k == 0:
                learn.append({"t": w.t, "M": np.round(ctl.dep_M, 5).tolist(), "C": np.round(ctl.dep_C, 4).tolist(),
                              "cb": round(float(np.linalg.norm(ctl.cb_W)), 4), "ei": round(ctl.ei_balance(), 4)})
    p = w.probe()
    res = {
        "cond": cond, "world": world, "dims": D, "genome_seed": int(genome_seed),
        "entropy": int(ss.entropy), "duration_s": duration_s, "components": list(components),
        "opened_ms": p["opened_ms"], "level": p["level"],
        "max_reach": p["max_reach"].tolist(),
        "path_len_axis0": float(abs(p["P"][:, 0].mean())),
        "energy_end": soma.energy, "sleep_frac": slept / (n * dt_ms),
        "wall_s": time.time() - t0,
    }
    if isinstance(ctl, Brain):
        res["ei_balance"] = ctl.ei_balance()
        res["mean_abs_dep_C"] = float(np.abs(ctl.dep_C).mean())
        res["cb_norm"] = float(np.linalg.norm(ctl.cb_W))
    if rec_k:
        res["frames"] = frames
        res["learn"] = learn
        res["world_spec"] = w.spec.to_dict()
        res["edges"] = w.edges()
        if is_brain:
            res["pops"] = {k: [v.start, v.stop] for k, v in ctl.populations().items()}
            res["N"] = ctl.N
    return res


def _frame(w, soma, ctl, u, aff, spk_acc):
    p = w.probe()
    f = {"t": round(p["t"], 1), "P": np.round(p["P"], 3).tolist(), "level": p["level"],
         "u": np.round(u, 3).tolist(), "aff": np.round(aff, 2).tolist(),
         "loads": np.round(soma.loads, 3).tolist(), "energy": round(soma.energy, 4)}
    if isinstance(ctl, Brain):
        st = ctl.state()
        f.update({"da": round(st["da"], 3), "lp": round(st["lp"], 3), "sur": round(st["surprise"], 2),
                  "sp": round(st["sleep_pressure"], 3), "sl": int(st["asleep"]),
                  "tw": int(np.argmax(st["twitch"])) if st["twitch"].any() else -1,
                  "err": np.round(ctl.pred_err, 2).tolist(),
                  "spk": np.flatnonzero(spk_acc).tolist()})
    return f
