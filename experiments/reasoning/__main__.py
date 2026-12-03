"""CLI: python -m experiments.reasoning <komanda>

  run      merni životi (mozak x svet x genom), rezultati u --out (results.json + rezultati.md)
  summary  ponovo napravi tabelu iz postojećih rezultata u --out
  vision   test „isti život sa vidom i bez njega“ (F1V)

Primer (F0 + F1, oko 2 h na 4 jezgra):
  python -m experiments.reasoning run --brains v2 wm --worlds rov prazan --dims 4 --lives 0 1 2 --minutes 30 --workers 4 --out runs/reasoning
  python -m experiments.reasoning run --brains wm --worlds rov --permute --lives 0 1 2 --minutes 30 --out runs/reasoning
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _job(kw):
    from experiments.reasoning.run import run_reasoning_life
    return run_reasoning_life(**kw)


def _vision_job(kw):
    from experiments.reasoning.vision_ab import run_vision_life
    return run_vision_life(**kw)


def _med(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.median(xs)) if xs else float("nan")


def _fmt(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def summarize(out: Path):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*.json")) if p.name != "results.json"]
    rows = [r for r in rows if "brain" in r]
    groups = {}
    for r in rows:
        key = (r["brain"] + (" (izmešani kanali)" if r["permute"] else ""), r["world"], r["dims"])
        groups.setdefault(key, []).append(r)
    L = ["| mozak | svet | D | životi | vreme na kosini | anomalije na kraju | udeo vremena sa anomalijom | "
         "AUC ostatak↔kosina | AUC nesigurnost↔kosina | R² visina: osećaj / mozak | R² udaljenost u skrivenim osama: osećaj / mozak | "
         "model sveta: dobitak prema modelu bez stanja 10 ms / 100 ms |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (bn, wn, D), rs in sorted(groups.items()):
        g = [r.get("wm_gain") for r in rs if r.get("wm_gain")]
        gain = f"{_med([x[0] for x in g]) * 100:.0f} % / {_med([x[1] for x in g]) * 100:.0f} %" if g else "–"
        L.append(f"| {bn} | {wn} | {D} | {len(rs)} | {_fmt(_med([r['slope_frac'] for r in rs]) * 100, 1)} % | "
                 f"{_fmt(_med([r['anomalies_end'] for r in rs]), 1)} | {_fmt(_med([r['anomaly_time_frac'] for r in rs]))} | "
                 f"{_fmt(_med([r['auc_residual_slope'] for r in rs]))} | {_fmt(_med([r.get('auc_epistemic_slope') for r in rs]))} | "
                 f"{_fmt(_med([r['r2_height_from_sense'] for r in rs]))} / {_fmt(_med([r['r2_height_from_brain'] for r in rs]))} | "
                 f"{_fmt(_med([r['r2_hiddendist_from_sense'] for r in rs]))} / {_fmt(_med([r['r2_hiddendist_from_brain'] for r in rs]))} | {gain} |")
    (out / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    md = "# Rezultati: merenje zaključivanja (F0) i model sveta (F1)\n\nMedijane po grupi. Sonde i AUC su na drugoj polovini života.\n\n" + "\n".join(L) + "\n"
    (out / "rezultati.md").write_text(md, encoding="utf-8")
    return md
