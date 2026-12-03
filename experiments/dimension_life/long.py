"""Dug život: sati simuliranog vremena, sa čuvanjem stanja i nastavkom.

python -m experiments.dimension_life long --hours 8 --dims 4 --lives 0 1 2 3 --out experiments/dimension_life/long/run1
python -m experiments.dimension_life long --resume --out experiments/dimension_life/long/run1     # nastavak posle prekida

Za svaki život (genom) u <out>/genom_<g>/ nastaju:
- summary.jsonl  jedan red po sekundi simuliranog vremena (posmatrač + stanje mozga),
- events.jsonl   događaji (nivo, prva anomalija, san), sa vremenom,
- window_*.json  detaljan snimak (kao za interfejs) oko svakog izlaska u novu dimenziju i prvih 60 s,
- state.pkl      celo stanje sveta, tela i mozga (nastavak bez gubitka; izvor slučajnosti se nastavlja).
"""
from __future__ import annotations

import collections
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np

from experiments.dimension_life.life import make_controller, _frame, _seq
from neural.organism.anatomy import N_AFFERENT, N_MUSCLE
from neural.organism.brain import Brain, COMPONENTS
from neural.soma import Soma
from neural.worlds import make_world


class Life:
    def __init__(self, cond="full", world="rov", dims=4, genome_seed=0, components=COMPONENTS, entropy=None,
                 dt_ms=1.0, sample_ms=40.0):
        ss = _seq(entropy)
        kids = ss.spawn(3)
        self.meta = {"cond": cond, "world": world, "dims": dims, "genome_seed": int(genome_seed),
                     "entropy": str(ss.entropy), "components": list(components), "dt_ms": dt_ms,
                     "sample_ms": sample_ms}
        self.soma = Soma(entropy=kids[1])
        self.world = make_world(world, dims=dims if world == "rov" else None, geometry_seed=genome_seed,
                                entropy=kids[0], body=self.soma.physique())
        self.meta["edges"] = [float(e) for e in self.world.edges()]
        self.ctl = make_controller(cond, components, genome_seed, kids[2])
        self.aff = np.zeros(N_AFFERENT)
        self.dt = dt_ms
        self.sample_k = int(round(sample_ms / dt_ms))
        self.k = 0
        self.buffer = collections.deque(maxlen=int(30000 / sample_ms))
        self.spk = np.zeros(self.ctl.N, bool) if isinstance(self.ctl, Brain) else None
        self.level = 1
        self.anoms_seen = 0
        self.asleep = False
        self.pending_windows = []      # (ime, frames, preostalo)
        self.u_acc = np.zeros(N_MUSCLE)
        self.n_acc = 0
        self.sleep_acc = 0.0
        self.spk_count = 0

    def run_second(self):
        events = []
        steps = int(round(1000.0 / self.dt))
        for _ in range(steps):
            u = self.ctl.step(self.aff, self.dt)
            con = self.world.step(self.soma.drive(u, self.world.geometry(), self.dt), self.dt)
            self.aff = self.soma.sense(con, self.dt)
            self.k += 1
            self.u_acc += u
            self.n_acc += 1
            if self.spk is not None:
                self.spk |= self.ctl.last_spikes
                self.spk_count += int(self.ctl.last_spikes.sum())
                if self.ctl.asleep:
                    self.sleep_acc += self.dt
            if self.k % self.sample_k == 0:
                f = _frame(self.world, self.soma, self.ctl, u, self.aff, self.spk)
                self.buffer.append(f)
                for w in self.pending_windows:
                    if w[2] > 0:
                        w[1].append(f)
                        w[2] -= 1
                if self.spk is not None:
                    self.spk[:] = False
        p = self.world.probe()
        if p["level"] != self.level:
            events.append({"t": p["t"], "kind": "nivo", "level": p["level"],
                           "axes": [j for j, t in enumerate(p["opened_ms"]) if t is not None]})
            self.pending_windows.append([f"nivo{p['level']}", list(self.buffer), int(30000 / self.meta["sample_ms"])])
            self.level = p["level"]
        row = {"t": p["t"] / 1000.0, "level": p["level"],
               "c": np.round(p["P"].mean(0), 4).tolist(),
               "reach": np.round(p["max_reach"], 4).tolist(),
               "u": round(float(self.u_acc.sum() / max(1, self.n_acc) / N_MUSCLE), 4),
               "energy": round(self.soma.energy, 4), "fat_MJ": round(self.soma.fat / 1e6, 4)}
        self.u_acc[:] = 0
        self.n_acc = 0
        if isinstance(self.ctl, Brain):
            st = self.ctl.state()
            row.update({"da": round(st["da"], 3), "lp": round(st["lp"], 3), "sleep": round(self.sleep_acc / 1000.0, 3),
                        "sp": round(st["sleep_pressure"], 3), "dims_self": round(st["dims_self"], 3),
                        "anom": int(st["anomalies"]), "goal": st["goal_kind"], "gp": round(st["goal_prog"], 3),
                        "pol": round(st["pol_norm"], 3), "rate_Hz": round(self.spk_count / self.ctl.N, 2),
                        "spec": np.round(self.ctl.res_spectrum[:6], 6).tolist()})
            if st["anomalies"] > self.anoms_seen:
                events.append({"t": p["t"], "kind": "anomalija", "count": int(st["anomalies"])})
                self.anoms_seen = int(st["anomalies"])
            if st["asleep"] != self.asleep:
                self.asleep = st["asleep"]
            self.sleep_acc = 0.0
            self.spk_count = 0
        return row, events

    def finished_windows(self):
        done = [w for w in self.pending_windows if w[2] <= 0]
        self.pending_windows = [w for w in self.pending_windows if w[2] > 0]
        return done


def _window_json(life, name, frames):
    r = {"meta": dict(life.meta), "frames": frames, "learn": []}
    w = life.world
    m = r["meta"]
    m.update({"genome": life.meta["genome_seed"], "duration_s": len(frames) * life.meta["sample_ms"] / 1000.0,
              "edges": w.edges(), "half_box": w.spec.half_box_m, "w": w.spec.trench_half_width_m,
              "trench": w.spec.trench, "opened_ms": [None] * w.spec.dims, "level": life.level, "window": name})
    if frames:
        t0 = frames[0]["t"]
        m["t0_ms"] = t0
        op = life.world.probe()["opened_ms"]
        m["opened_ms"] = [None if t is None or t < t0 else t - t0 for t in op]
        for f in frames:
            f["t"] = round(f["t"] - t0, 1)
    if isinstance(life.ctl, Brain):
        from neural.organism.anatomy import AFFERENTS, MUSCLES, GROUPS
        m.update({"N": life.ctl.N, "pops": {k: [v.start, v.stop] for k, v in life.ctl.populations().items()},
                  "afferents": list(AFFERENTS), "muscles": list(MUSCLES),
                  "groups": {k: list(v) for k, v in GROUPS.items()}})
        r["learn"] = [{"t": 0.0, "M": np.round(life.ctl.dep_M, 5).tolist(), "C": np.round(life.ctl.dep_C, 4).tolist(),
                       "cb": round(float(np.linalg.norm(life.ctl.cb_W)), 4), "ei": round(life.ctl.ei_balance(), 4)}]
    else:
        from neural.organism.anatomy import AFFERENTS, MUSCLES, GROUPS
        m.update({"N": 0, "pops": {}, "afferents": list(AFFERENTS), "muscles": list(MUSCLES),
                  "groups": {k: list(v) for k, v in GROUPS.items()}})
    return r


def live_long(out: Path, hours: float, checkpoint_min: float = 10.0, **kw):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    st = out / "state.pkl"
    if st.exists():
        life = pickle.loads(st.read_bytes())
    else:
        life = Life(**kw)
        (out / "meta.json").write_text(json.dumps(life.meta, indent=1), encoding="utf-8")
        life.pending_windows.append(["rodjenje", [], int(60000 / life.meta["sample_ms"])])
    total = int(round(hours * 3600))
    done = int(round(life.world.t / 1000.0))
    t_wall = time.time()
    last_ck = done
    with open(out / "summary.jsonl", "a", encoding="utf-8") as fs, open(out / "events.jsonl", "a", encoding="utf-8") as fe:
        while done < total:
            row, evs = life.run_second()
            done += 1
            fs.write(json.dumps(row) + "\n")
            for e in evs:
                fe.write(json.dumps(e) + "\n")
                fe.flush()
            for name, frames, _ in life.finished_windows():
                (out / f"window_{name}_{int(life.world.t / 1000)}s.json").write_text(
                    json.dumps(_window_json(life, name, frames), separators=(",", ":")), encoding="utf-8")
            if done - last_ck >= checkpoint_min * 60 or done >= total:
                fs.flush()
                tmp = out / "state.pkl.tmp"
                tmp.write_bytes(pickle.dumps(life))
                os.replace(tmp, st)
                last_ck = done
                (out / "progress.json").write_text(json.dumps(
                    {"sim_s": done, "of_s": total, "level": life.level, "wall_s": round(time.time() - t_wall, 1)}),
                    encoding="utf-8")
    return {"out": str(out), "sim_s": done, "level": life.level}
