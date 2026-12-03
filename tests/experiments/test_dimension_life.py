import json

import numpy as np

from experiments.dimension_life.life import run_life
from neural.organism.brain import Brain


def test_one_organism_many_worlds():
    """Isti mozak, bez ijedne promene, živi u liniji, ravni i rovu."""
    for world in ("linija", "ravan", "rov"):
        r = run_life("full", world=world, duration_s=0.5, entropy=1, record_every_ms=50)
        U = np.array([f["u"] for f in r["frames"]])
        assert U.shape[1] == 10 and np.isfinite(U).all()


def test_replay_is_exact_and_entropy_is_recorded():
    a = run_life("full", dims=2, duration_s=0.5, entropy=7, record_every_ms=50)
    b = run_life("full", dims=2, duration_s=0.5, entropy=a["entropy"], record_every_ms=50)
    assert a["entropy"] == 7
    assert [f["u"] for f in a["frames"]] == [f["u"] for f in b["frames"]]


def test_long_life_resume(tmp_path):
    from experiments.dimension_life.long import live_long
    r1 = live_long(tmp_path, hours=2 / 3600, checkpoint_min=1 / 60, dims=2, genome_seed=0, entropy=5)
    r2 = live_long(tmp_path, hours=3 / 3600, checkpoint_min=1 / 60)
    assert r1["sim_s"] == 2 and r2["sim_s"] == 3
    rows = (tmp_path / "summary.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 3 and json.loads(rows[-1])["t"] == 3.0
