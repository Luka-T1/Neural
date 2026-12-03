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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m experiments.dimension_life", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="više života po uslovu")
    r.add_argument("--dims", type=int, default=3, help="broj dimenzija sveta (bez gornje granice)")
    r.add_argument("--lives", type=int, default=20, help="broj rođenja po uslovu (genomi 0..n-1)")
    r.add_argument("--duration-s", type=float, default=180.0)
    r.add_argument("--conds", nargs="+", default=["full", "frozen", "no_da", "random_motor", "scripted_gait"],
                   choices=CONDITIONS)
    r.add_argument("--components", nargs="*", default=None,
                   help=f"podskup komponenti mozga (podrazumevano sve: {' '.join(COMPONENTS)}); prazno = bez komponenti")
    r.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    r.add_argument("--out", type=Path, default=Path("experiments/dimension_life/results/latest"))
    i = sub.add_parser("independence", help="isti organizam u tri sveta")
    i.add_argument("--duration-s", type=float, default=20.0)
    i.add_argument("--genome", type=int, default=0)
    p = sub.add_parser("replay", help="ponovi život iz upisanog izvora slučajnosti")
    p.add_argument("--entropy", type=int, required=True)
    p.add_argument("--genome", type=int, default=0)
    p.add_argument("--cond", default="full", choices=CONDITIONS)
    p.add_argument("--dims", type=int, default=3)
    p.add_argument("--duration-s", type=float, default=60.0)
    lg = sub.add_parser("long", help="dug život sa čuvanjem stanja")
    lg.add_argument("--hours", type=float, default=8.0)
    lg.add_argument("--dims", type=int, default=4)
    lg.add_argument("--lives", type=int, nargs="+", default=[0])
    lg.add_argument("--cond", default="full", choices=CONDITIONS)
    lg.add_argument("--components", nargs="*", default=None)
    lg.add_argument("--checkpoint-min", type=float, default=10.0)
    lg.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    lg.add_argument("--resume", action="store_true", help="nastavi postojeće živote u --out")
    lg.add_argument("--out", type=Path, default=Path("experiments/dimension_life/long/latest"))
    a = ap.parse_args(argv)

    if a.cmd == "run":
        comps = COMPONENTS if a.components is None else tuple(a.components)
        bad = set(comps) - set(COMPONENTS)
        if bad:
            ap.error(f"nepoznate komponente {sorted(bad)}")
        jobs = [dict(cond=c, dims=a.dims, genome_seed=g, duration_s=a.duration_s, components=comps)
                for c in a.conds for g in range(a.lives)]
        a.out.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(a.workers) as ex:
            res = []
            for k, rr in enumerate(ex.map(_job, jobs)):
                res.append(rr)
                print(f"[{k + 1}/{len(jobs)}] {rr['cond']} genom {rr['genome_seed']} nivo {rr['level']} "
                      f"({rr['wall_s']:.0f} s)", flush=True)
        (a.out / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        txt = _summary(res, a.dims)
        (a.out / "rezultati.md").write_text(txt + "\n", encoding="utf-8")
        print(txt)
    elif a.cmd == "long":
        from experiments.dimension_life.long import live_long
        comps = COMPONENTS if a.components is None else tuple(a.components)
        jobs = [dict(out=a.out / f"genom_{g}", hours=a.hours, checkpoint_min=a.checkpoint_min, cond=a.cond,
                     dims=a.dims, genome_seed=g, components=comps) for g in a.lives]
        with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
            for rr in ex.map(_long_job, jobs):
                print(f"{rr['out']}: {rr['sim_s']} s života, nivo {rr['level']}", flush=True)
    elif a.cmd == "independence":
        rows = []
        for world in ("linija", "ravan", "rov"):
            rr = run_life("full", world=world, genome_seed=a.genome, duration_s=a.duration_s, record_every_ms=100)
            U = np.array([f["u"] for f in rr["frames"]])
            rows.append((world, rr["dims"], float(U.mean()), float(U.std(0).mean()), rr["entropy"]))
        print("| svet | dimenzija | srednja komanda mišićima | promenljivost | izvor slučajnosti |")
        print("|---|---|---|---|---|")
        for w_, d, m, s, e in rows:
            print(f"| {w_} | {d} | {m:.3f} | {s:.3f} | {e} |")
    elif a.cmd == "replay":
        rr = run_life(a.cond, dims=a.dims, genome_seed=a.genome, duration_s=a.duration_s, entropy=a.entropy)
        print(json.dumps({k: rr[k] for k in ("cond", "dims", "genome_seed", "entropy", "level", "opened_ms")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
