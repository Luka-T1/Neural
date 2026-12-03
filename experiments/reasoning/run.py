"""Jedan merni život za F0/F1: isti tok kao experiments.dimension_life, plus uzorci za sonde posmatrača.

Mozgovi:
- "v2": mozak iz paketa v2 (mali mozak kao jedini model sveta);
- "wm": isti mozak + model sveta sa stanjem (komponenta "predictive").
Svetovi: "rov", "prazan" (bez rova), "lazni" (nasumičan nagib tla, nije pravac u prostoru).
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.dimension_life.life import _seq
from experiments.reasoning.ledger import ConclusionLedger
from experiments.reasoning.permute import PermutedController
from experiments.reasoning.probes import ridge_cv_r2, auc
from neural.organism.anatomy import N_AFFERENT, N_MUSCLE, SKIN, VESTIBULAR
from neural.organism.brain import Brain, BrainConfig, COMPONENTS
from neural.soma import Soma
from neural.worlds import make_world

EXTERO = list(SKIN + VESTIBULAR)
BRAINS = {
    "v2": tuple(c for c in COMPONENTS if c != "predictive"),
    "wm": COMPONENTS,
}
