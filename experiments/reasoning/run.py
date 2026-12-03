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


def run_reasoning_life(brain="wm", world="rov", dims=4, genome_seed=0, minutes=30.0, entropy=None,
                       permute=False, sample_ms=100.0, out_dir=None, dt_ms=1.0, eyes="on", name=None):
    ss = _seq(entropy)
    kids = ss.spawn(4)
    soma = Soma(entropy=kids[1], eyes=eyes)
    w = make_world(world, dims=dims, geometry_seed=genome_seed, entropy=kids[0], body=soma.physique())
    cfg = replace(BrainConfig(), components=BRAINS[brain])
    b = Brain(cfg, genome_seed=genome_seed, entropy=kids[2])
    ctl = PermutedController(b, np.random.default_rng(kids[3])) if permute else b
    name = name or (f"{brain}_{world}_D{dims}_g{genome_seed}" + ("_perm" if permute else ""))
    led = None
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        lp = Path(out_dir) / f"{name}.conclusions.jsonl"
        lp.unlink(missing_ok=True)
        led = ConclusionLedger(lp)
    n = int(round(minutes * 60000.0 / dt_ms))
    ks = int(round(sample_ms / dt_ms))
    aff = np.zeros(N_AFFERENT)
    S, Z, R, E, H, Dh, A = [], [], [], [], [], [], []
    prev_anom = 0
    slope_hist = []
    t0 = time.time()
    for k in range(n):
        u = ctl.step(aff, dt_ms)
        drv = soma.drive(u, w.geometry(), dt_ms)
        con = w.step(drv, dt_ms)
        aff = soma.sense(con, dt_ms)
        if (k + 1) % ks:
            continue
        h = w.height()
        S.append(aff.copy())
        if b.wm is not None:
            Z.append(b.wm.x.copy())
            R.append(float(np.linalg.norm(b.wm.err[-1][EXTERO])))
            E.append(float(np.sqrt(b.wm.epistemic[-1][EXTERO].mean())))
        else:
            Z.append(b._r_est[b.sl_e].copy())
            R.append(float(np.linalg.norm(b.pred_err[EXTERO])))
            E.append(0.0)
        H.append(h)
        Dh.append(float(np.linalg.norm(w.P[1, 1:])) if w.spec.dims > 1 else 0.0)
        A.append(b.anomalies)
        slope_hist.append(h > 0.002)
        if len(slope_hist) > 600:
            slope_hist.pop(0)
        if led is not None and b.anomalies != prev_anom:
            kind = "anomalija" if b.anomalies > prev_anom else "anomalija_nestala"
            led.record(w.t / 1000.0, kind, "trajan pravac u ostatku predviđanja koji sopstveni pokret ne objašnjava",
                       {"broj": int(b.anomalies), "spektar_ostatka": np.round(b.res_spectrum[:4], 4).tolist()},
                       observer={"na_kosini_poslednjih_60s": round(float(np.mean(slope_hist)), 3)})
            prev_anom = b.anomalies
    S, Z, R, E, H, Dh, A = map(np.asarray, (S, Z, R, E, H, Dh, A))
    on = H > 0.002
    half = len(H) // 2
    st = b.state()
    res = {
        "name": name, "brain": brain, "world": world, "dims": dims, "genome_seed": int(genome_seed),
        "entropy": int(ss.entropy), "permute": bool(permute), "minutes": minutes,
        "wall_s": round(time.time() - t0, 1),
        "level": w.probe()["level"],
        "slope_frac": float(on.mean()), "max_height_m": float(H.max()),
        "max_reach_hidden_m": float(w.max_reach[1:].max()) if dims > 1 else 0.0,
        "anomalies_end": int(A[-1]), "anomaly_time_frac": float((A > 0).mean()),
        "first_anomaly_s": float(np.argmax(A > 0) * sample_ms / 1000.0) if (A > 0).any() else None,
        "energy_end": float(soma.energy),
        "eyes": eyes,
        "beads_moved_m": float(np.abs(w.light.pos - w.light._pos0).sum()) if getattr(w, "light", None) is not None else None,
        "vision_dims": int(w.light.k) if getattr(w, "light", None) is not None else None,
        # sonde (druga polovina života)
        "r2_height_from_sense": ridge_cv_r2(S[half:], H[half:]),
        "r2_height_from_brain": ridge_cv_r2(Z[half:], H[half:]),
        "r2_hiddendist_from_sense": ridge_cv_r2(S[half:], Dh[half:]),
        "r2_hiddendist_from_brain": ridge_cv_r2(Z[half:], Dh[half:]),
        # da li se ostatak i nesigurnost vezuju za kosinu (AUC 0,5 = ne)
        "auc_residual_slope": auc(R[half:], on[half:]),
        "auc_epistemic_slope": auc(E[half:], on[half:]) if b.wm is not None else None,
        "residual_mean": float(R[half:].mean()),
    }
    if b.wm is not None:
        res.update({"wm_mse_10ms": float(b.wm.mse[0]), "wm_mse_100ms": float(b.wm.mse[1]),
                    "lin_mse_10ms": float(b.wm.mse_lin[0]), "lin_mse_100ms": float(b.wm.mse_lin[1]),
                    "wm_gain": st["wm_gain"], "wm_epi_100ms": float(b.wm.epi[1])})
    if out_dir:
        (Path(out_dir) / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
