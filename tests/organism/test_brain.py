import re
from pathlib import Path

import numpy as np
import pytest

from dataclasses import replace

from neural.organism.anatomy import N_AFFERENT, N_MUSCLE, VESTIBULAR
from neural.organism.brain import Brain, BrainConfig, COMPONENTS


def _run(b, n=300, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(b.step(rng.random(N_AFFERENT), 1.0))
    return np.array(out), b.last_spikes.copy()


def test_shapes():
    b = Brain(genome_seed=0, entropy=1)
    u = b.step(np.zeros(N_AFFERENT), 1.0)
    assert u.shape == (N_MUSCLE,) and np.all((u >= 0) & (u <= 1))


@pytest.mark.parametrize("n", [0, 9, N_AFFERENT + 1])
def test_rejects_wrong_shape(n):
    with pytest.raises(ValueError):
        Brain(genome_seed=0, entropy=1).step(np.zeros(n), 1.0)


def test_same_birth_same_entropy_replays_exactly():
    a, sa = _run(Brain(genome_seed=3, entropy=42))
    b, sb = _run(Brain(genome_seed=3, entropy=42))
    assert np.array_equal(a, b) and np.array_equal(sa, sb)


def test_same_birth_different_entropy_gives_different_life():
    a, sa = _run(Brain(genome_seed=3, entropy=1))
    b, sb = _run(Brain(genome_seed=3, entropy=2))
    assert not np.array_equal(sa, sb)


def test_default_entropy_comes_from_operating_system():
    assert Brain(genome_seed=0).entropy != Brain(genome_seed=0).entropy


def test_genome_sets_anatomy_not_life():
    a = Brain(genome_seed=5, entropy=1)
    b = Brain(genome_seed=5, entropy=2)
    assert np.array_equal(a._WeT, b._WeT)


def test_unknown_component_rejected():
    with pytest.raises(ValueError):
        Brain(BrainConfig(components=("telepatija",)))


def test_frozen_does_not_learn():
    b = Brain(genome_seed=0, entropy=1, plasticity=False)
    w0 = b.plastic_weights().copy()
    _run(b, 500)
    assert np.array_equal(w0, b.plastic_weights())
    assert not np.any(b.dep_C) and not np.any(b.cb_W)


def test_learning_changes_maps():
    b = Brain(genome_seed=0, entropy=1)
    _run(b, 1500)
    assert np.any(b.cb_W) and np.any(b.dep_M)


def test_all_components_individually():
    for c in COMPONENTS:
        b = Brain(BrainConfig(components=(c,)), genome_seed=0, entropy=1)
        _run(b, 50)


def test_brain_imports_nothing_from_space_or_soma():
    src = (Path(__file__).resolve().parents[2] / "neural" / "organism" / "brain.py").read_text(encoding="utf-8")
    assert not re.search(r"neural\.(worlds|soma|environment|body)", src)


def test_abstraction_and_babbling_state():
    b = Brain(genome_seed=0, entropy=1)
    _run(b, 3000)
    st = b.state()
    assert st["dims_self"] >= 0 and st["anomalies"] >= 0
    assert st["goal_kind"] in ("nema", "slučajan", "anomalija")


def _anomalies(inject):
    cfg = replace(BrainConfig(), abs_eval_ms=200.0, abs_tau_ms=5000.0)
    b = Brain(cfg, genome_seed=0, entropy=3)
    rng = np.random.default_rng(0)
    drift = 0.0
    for _ in range(30000):
        a = rng.random(N_AFFERENT) * 0.3
        if inject:  # trajna promena osećaja koju sopstveni pokret ne izaziva
            drift += 0.02 * rng.standard_normal() - 0.0005 * drift
            a[VESTIBULAR[0]] += 1.0 + drift
        b.step(a, 1.0)
    return b.state()["anomalies"]


def test_unexplained_persistent_signal_is_an_anomaly():
    assert _anomalies(False) == 0
    assert _anomalies(True) == 1


def test_pickle_resume_continues_identically():
    import pickle
    a = Brain(genome_seed=0, entropy=3)
    _run(a, 200)
    b = pickle.loads(pickle.dumps(a))
    x, _ = _run(a, 200, seed=9)
    y, _ = _run(b, 200, seed=9)
    assert np.array_equal(x, y)
