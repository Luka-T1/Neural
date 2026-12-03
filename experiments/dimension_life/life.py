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
