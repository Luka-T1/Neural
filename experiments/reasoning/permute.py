"""Permutacija kanala pri rođenju: provera da mozak ne zavisi od značenja kanala koje mi znamo.

Redosled se meša unutar anatomskih grupa (koža među kožom, unutrašnje uvo među sobom...), a mišićni parovi
se mešaju zajedno sa svojim vretenima i tetivama, pa kičmeni refleksi ostaju anatomski ispravni.
Ako mozak radi isto (po raspodeli) i sa izmešanim redosledom, ne koristi naše znanje o tome šta je koji kanal.
"""
from __future__ import annotations

import numpy as np

from neural.organism.anatomy import N_AFFERENT, N_MUSCLE, IA, II, IB, SKIN, VESTIBULAR, INTERO, SMELL, PAIRS


def make_permutation(rng: np.random.Generator):
    pair_order = rng.permutation(len(PAIRS))
    flip = rng.random(len(PAIRS)) < 0.5
    perm_m = np.empty(N_MUSCLE, int)          # mišić mozga b -> mišić tela perm_m[b]
    for bp, tp in enumerate(pair_order):
        a, b = PAIRS[tp]
        if flip[bp]:
            a, b = b, a
        perm_m[2 * bp], perm_m[2 * bp + 1] = a, b
    src = np.arange(N_AFFERENT)               # kanal mozga i <- kanal tela src[i]
    for grp in (IA, II, IB):
        for bm in range(N_MUSCLE):
            src[grp[bm]] = grp[perm_m[bm]]
    for grp in (SKIN, VESTIBULAR, INTERO, SMELL):
        g = np.asarray(grp)
        src[g] = g[rng.permutation(len(g))]
    return perm_m, src


class PermutedController:
    """Omotač oko mozga: telo i mozak su isti, samo su „nervi“ drugačije raspoređeni."""

    def __init__(self, brain, rng: np.random.Generator):
        self.brain = brain
        self.perm_m, self.src = make_permutation(rng)

    def step(self, aff, dt):
        ub = self.brain.step(np.asarray(aff)[self.src], dt)
        u = np.zeros(N_MUSCLE)
        u[self.perm_m] = ub
        return u

    def __getattr__(self, k):
        return getattr(self.brain, k)
