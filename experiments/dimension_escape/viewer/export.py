"""Izvoz jedne ili više epizoda za interfejs eksperimenta (viewer/index.html).

Pokreće istu petlju kao harness (svet -> telo -> organizam), ali uzorkuje gusto (podrazumevano 2 ms)
i beleži sve što interfejs prikazuje. Razdvaja dve vrste podataka:
- „organizam“: ono što organizam zaista ima (9 aferentnih struja, sopstveni spajkovi, izlaz na 4
  motorne pule, DA/novost, naučene mape). Iz ovoga se grade „misli“.
- „posmatrač“: položaj i bekstvo iz probe-a (samo harness). Ovo se prikazuje u panelu sveta, ali
  nikad ne ulazi u „misli“ organizma.

Primer:
    python -m experiments.dimension_escape.viewer --dims 3 --seeds 0 1 2 --duration-ms 20000 \
        --out experiments/dimension_escape/viewer/out
Zatim otvoriti <out>/index.html u pregledaču (radi i sa file://, podaci su u data.js).
Kontrole se dodaju u isti interfejs sa --append, npr. --organism innate_cpg --append.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np

from neural.body import Body, BodyConfig
from neural.body.proprio import activation_step
from neural.core.seed import derive_seed, subsystem_rng
from neural.environment import ChannelWorld, WorldConfig

from ..harness import CONDITIONS, DEFAULT_ORGANISM, ORGANISMS, OUMotor, _snapshot, make_organism, world_config_kwargs
from ..recording import org_bounds, org_layout

HERE = os.path.dirname(os.path.abspath(__file__))
POP_COLORS = {"sens": "#5fd7ff", "exc": "#7dffb2", "inh": "#ff5a6e", "cpg": "#ffb347",
              "cpg_inh": "#b48cff", "motor": "#ffb347"}
# imena kanala znaju samo posmatrač i eksperimentator; organizam vidi „kanal 0..8“
OBSERVER_SENS_LABELS = ["dodir·napred", "dodir·nazad", "dodir·trbuh", "prop·1", "prop·2", "prop·3",
                        "prop·4", "hem·glava", "hem·rep"]


def _r(v, n=4):
    return [round(float(x), n) for x in np.asarray(v).ravel()]


def export_run(cond: str, seed: int, dims: int, duration_ms: float, dt_ms: float = 0.1,
               sample_ms: float = 2.0, organism: str = DEFAULT_ORGANISM, org_cfg: dict | None = None,
               roll_gain: float = 0.0, escape_sign: int = 0, after_escape_ms: float = 500.0) -> dict:
    wcfg = WorldConfig(**world_config_kwargs(dims, roll_gain, escape_sign))
    world = ChannelWorld(wcfg, seed=derive_seed(seed, "world"))
    body = Body(world, BodyConfig(dt_ms=dt_ms), rng=subsystem_rng(seed, "body"))
    org, ou = None, None
    if cond == "random_motor":
        ou = OUMotor(derive_seed(seed, "random_motor"))
    else:
        org = make_organism(organism, org_cfg, derive_seed(seed, "organism"),
                            plasticity=(cond != "frozen"), dopamine=(cond != "no_da"))
    every = max(1, int(round(sample_ms / dt_ms)))
    n_steps = int(round(duration_ms / dt_ms))
    pops, _ = org_layout(org) if org is not None else ((), ())
    bounds = org_bounds(org).tolist() if org is not None else []
    N = org.N if org is not None else 0
    naive = getattr(org, "kind", None) == "naive"

    I_s = body.reset()
    I_pm = np.zeros(4)
    a = np.full(4, 0.5)
    frames, learn = [], []
    spk_acc = np.zeros(N, bool)
    pop_cnt = np.zeros(len(pops))
    tw_seen = -1
    t_escape, stop_at = None, None
    for k in range(n_steps):
        I_s = body.step(I_pm, dt_ms)
        a = activation_step(a, np.clip(body.last_commands, 0, 1), dt_ms, wcfg.tau_act_ms)
        if ou is not None:
            I_pm = ou.step(dt_ms)
        else:
            I_pm = org.step(I_s, dt_ms)
            spk_acc |= org.last_spikes
            if naive and org._tw_left > 0:
                tw_seen = org._tw_pool
        if (k + 1) % every:
            continue
        t = (k + 1) * dt_ms
        snap = _snapshot(world)
        x = np.asarray(snap["x"], float)
        f = {"t": round(t, 2), "x": _r(x), "sens": _r(I_s, 3), "pm": _r(I_pm, 3),
             "cmd": _r(body.last_commands, 3), "q": _r([a[0] - a[1], a[2] - a[3]]),
             "perp": round(float(np.linalg.norm(x[1:])), 4), "esc": bool(snap["escaped"])}
        if escape_sign != 0:
            f["xpn"] = round(float(snap["x_perp_n"]), 4)
        if org is not None:
            idx = np.flatnonzero(spk_acc)
            f["raster"] = idx.tolist()
            win_s = every * dt_ms / 1000.0
            f["pop"] = {p: round(float(spk_acc[b0:b1].sum()) / max(1, b1 - b0) / win_s, 1)
                        for p, (b0, b1) in zip(pops, bounds)}
            f["da"] = round(float(org.da_phasic), 3)
            f["nov"] = round(float(getattr(org, "novelty", 0.0)), 3)
            f["w"] = round(float(org.cross_weights().mean()), 5)
            if naive:
                f["tw"] = tw_seen
                f["dep"] = _r(org.dep_y, 3)
            spk_acc[:] = False
            tw_seen = -1
        frames.append(f)
        if naive and len(frames) % 50 == 1:
            learn.append({"t": round(t, 2), "M": [_r(r, 6) for r in org.dep_M], "C": [_r(r, 4) for r in org.dep_C],
                          "theta": round(float(org.theta[org.sl_m].mean()), 3)})
        if snap["escaped"] and t_escape is None:
            t_escape = float(snap["t_escape_ms"])
            stop_at = t + after_escape_ms
        if stop_at is not None and t >= stop_at:
            break
    meta = {"cond": cond, "seed": seed, "dims": dims, "dt": dt_ms, "sample_ms": every * dt_ms,
            "organism": organism if org is not None else "random_motor",
            "components": list(getattr(org, "components", ())),
            "N": N, "pops": list(pops), "bounds": bounds,
            "pop_colors": {p: POP_COLORS.get(p, "#7dffb2") for p in pops},
            "t_escape": t_escape, "L": wcfg.channel_length_mm, "thr": wcfg.escape_threshold_mm,
            "hold": wcfg.escape_hold_ms, "groove": wcfg.groove_width_mm, "escape_sign": escape_sign,
            "observer_sens_labels": OBSERVER_SENS_LABELS}
    return {"meta": meta, "frames": frames, "learn": learn}


def _task(args):
    return export_run(*args[:-1], **args[-1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="experiments.dimension_escape.viewer")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--dims", type=int, default=3)
    ap.add_argument("--cond", default="full", choices=CONDITIONS)
    ap.add_argument("--organism", default=DEFAULT_ORGANISM, choices=ORGANISMS)
    ap.add_argument("--components", nargs="*", default=None,
                    help="samo za naive: koje komponente uključiti (podrazumevano sve)")
    ap.add_argument("--duration-ms", type=float, default=20000.0)
    ap.add_argument("--sample-ms", type=float, default=2.0)
    ap.add_argument("--roll-gain", type=float, default=0.0)
    ap.add_argument("--escape-sign", type=int, choices=(-1, 0, 1), default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--append", action="store_true", help="dodaj run-ove u postojeći <out>/data.js (npr. kontrole)")
    ap.add_argument("--out", default=os.path.join("experiments", "dimension_escape", "viewer", "out"))
    a = ap.parse_args(argv)
    org_cfg = None
    if a.components is not None:
        if a.organism != "naive":
            ap.error("--components važi samo uz --organism naive")
        org_cfg = {"components": tuple(a.components)}
    os.makedirs(a.out, exist_ok=True)
    tasks = [(a.cond, s, a.dims, a.duration_ms, 0.1, a.sample_ms, a.organism, org_cfg, a.roll_gain,
              a.escape_sign, {}) for s in a.seeds]
    workers = a.workers or min(os.cpu_count() or 1, len(tasks))
    if workers <= 1:
        runs = [_task(t) for t in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            runs = list(ex.map(_task, tasks))
    data_path = os.path.join(a.out, "data.js")
    if a.append and os.path.exists(data_path):
        with open(data_path, encoding="utf-8") as f:
            txt = f.read().strip()
        runs = json.loads(txt[len("window.NEURAL_RUNS = "):].rstrip(";")) + runs
    with open(data_path, "w", encoding="utf-8") as f:
        f.write("window.NEURAL_RUNS = ")
        json.dump(runs, f, separators=(",", ":"))
        f.write(";\n")
    shutil.copyfile(os.path.join(HERE, "index.html"), os.path.join(a.out, "index.html"))
    for r in runs:
        m = r["meta"]
        print(f"{m['organism']} {m['cond']} seed {m['seed']}: {len(r['frames'])} frejmova, t_escape={m['t_escape']}")
    print(os.path.join(a.out, "index.html"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
