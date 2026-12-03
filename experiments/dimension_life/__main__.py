"""CLI: python -m experiments.dimension_life <komanda>

  run           više života po uslovu, tabela rezultata (results.json + rezultati.md)
  independence  isti organizam u tri sveta (linija, ravan, rov) bez ijedne promene u njemu
  replay        ponovi jedan život iz upisanog izvora slučajnosti
  long          dug život (sati), sa čuvanjem stanja i nastavkom (--resume)

Pregled u pretraživaču: python -m experiments.dimension_life.viewer
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.dimension_escape.stats import fisher_exact_2x2, mann_whitney_u, holm
from experiments.dimension_life.life import run_life, CONDITIONS
from neural.organism.brain import COMPONENTS


def _job(kw):
    return run_life(**kw)


def _long_job(kw):
    from experiments.dimension_life.long import live_long
    return live_long(**kw)


def _summary(results, dims):
    by = {}
    for r in results:
        by.setdefault(r["cond"], []).append(r)
    lines = ["| uslov | životi | izašao iz prve linije (nivo ≥ 2) | medijana vremena (s) | najviši nivo | san (udeo) |",
             "|---|---|---|---|---|---|"]
    full = by.get("full", [])
    k_full = sum(r["level"] >= 2 for r in full)
    pv = {}
    for cond, rs in by.items():
        k = sum(r["level"] >= 2 for r in rs)
        ts = [min(t for t in r["opened_ms"][1:] if t is not None) / 1000 for r in rs if r["level"] >= 2]
        med = f"{np.median(ts):.1f}" if ts else "–"
        lines.append(f"| {cond} | {len(rs)} | {k} | {med} | {max(r['level'] for r in rs)} | "
                     f"{np.mean([r['sleep_frac'] for r in rs]):.2f} |")
        if cond != "full" and full:
            pv[cond] = fisher_exact_2x2(k_full, len(full) - k_full, k, len(rs) - k)
    if pv:
        adj = holm(list(pv.values()))
        lines.append("")
        lines.append("Fisher (full naspram uslova, Holm): " + ", ".join(f"{c} p = {p:.3g}" for c, p in zip(pv, adj)))
    lines.append("")
    lines.append(f"Svet: rov, {dims} dimenzija. Nivo = 1 + broj skrivenih osa iz čijeg je rova telo izašlo i ostalo 2 s.")
    return "\n".join(lines)
