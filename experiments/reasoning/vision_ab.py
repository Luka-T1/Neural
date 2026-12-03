"""Test F1V: isti život sa vidom i bez njega (isti genom, isti izvor slučajnosti, isti raspored predmeta).

Uslovi:
- slep: receptori svetla daju samo tamni šum; predmeti postoje (mogu se osetiti samo dodirom);
- vid: vid u dimenziji koju je organizam osvojio (na rođenju 1D);
- vid_bez_informacije: ista statistika svetla, ali signal kasni nasumično 30-120 s (kontrola: ako vid pomaže,
  pomoć mora da dolazi od informacije, a ne od više ulaza).
Model sveta se ocenjuje na dodiru i ravnoteži (isti kanali u sva tri uslova): da li gledanje pomaže da se bolje
predvidi ono što telo oseća.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.reasoning.run import run_reasoning_life

EYES = {"slep": "off", "vid": "on", "vid_bez_informacije": "shuffled"}


def run_vision_life(cond="vid", genome_seed=0, minutes=20.0, dims=3, entropy=None, out_dir=None):
    res = run_reasoning_life(brain="wm", world="rov_svetlo", dims=dims, genome_seed=genome_seed, minutes=minutes,
                             entropy=entropy, out_dir=out_dir, eyes=EYES[cond],
                             name=f"vid_{cond}_D{dims}_g{genome_seed}")
    res["cond"] = cond
    if out_dir:
        (Path(out_dir) / f"{res['name']}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def _wilcoxon_signs(a, b):
    """Broj parova gde je a > b, od ukupno (mali uzorak: prikazujemo znakove, ne p-vrednost)."""
    d = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    return sum(1 for x in d if x > 0), len(d)


def summarize_vision(out: Path) -> str:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(out).glob("vid_*.json"))]
    by = {}
    for r in rows:
        by.setdefault(r["cond"], {})[r["genome_seed"]] = r
    conds = [c for c in EYES if c in by]
    keys = [("wm_gain", "model sveta: dobitak na 100 ms (dodir i ravnoteža)", lambda r: r["wm_gain"][1] * 100, "%"),
            ("slope_frac", "vreme na kosini", lambda r: r["slope_frac"] * 100, "%"),
            ("r2b", "R² udaljenost u skrivenim osama iz stanja mozga", lambda r: r["r2_hiddendist_from_brain"], ""),
            ("r2h", "R² visina iz stanja mozga", lambda r: r["r2_height_from_brain"], ""),
            ("auc", "AUC ostatak ↔ kosina", lambda r: r["auc_residual_slope"], ""),
            ("anom", "anomalije na kraju", lambda r: r["anomalies_end"], ""),
            ("beads", "pomerio predmete (ukupno m)", lambda r: r["beads_moved_m"], ""),
            ("lvl", "nivo", lambda r: r["level"], "")]
    L = ["| mera | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for _, label, f, unit in keys:
        cells = []
        for c in conds:
            vals = [f(r) for r in by[c].values()]
            vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
            cells.append(f"{np.median(vals):.2f}{(' ' + unit) if unit else ''}" if vals else "–")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    pair = ""
    if "vid" in by and "slep" in by:
        gs = sorted(set(by["vid"]) & set(by["slep"]))
        k, n = _wilcoxon_signs([by["vid"][g]["wm_gain"][1] for g in gs], [by["slep"][g]["wm_gain"][1] for g in gs])
        pair = f"\nParovi (isti genom i izvor slučajnosti): model sveta bolji sa vidom nego slep u {k} od {n}.\n"
    md = "# Rezultati: isti život sa vidom i bez njega (F1V)\n\nMedijane po uslovu.\n\n" + "\n".join(L) + "\n" + pair
    (Path(out) / "rezultati_vid.md").write_text(md, encoding="utf-8")
    return md
