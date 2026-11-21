"""NaiveOrganism: organizam bez urođenog motornog znanja (nema CPG-a, nema strukture zadatka)."""
import numpy as np
import pytest

from neural.organism import NaiveConfig, NaiveOrganism
from neural.organism.naive import COMPONENTS


def run(org, n, s=None, dt=0.1):
    s = np.full(9, 0.3) if s is None else s
    return np.array([org.step(s, dt) for _ in range(n)])


def test_shape_sign_finite():
    out = run(NaiveOrganism(seed=1), 2000)
    assert out.shape == (2000, 4) and np.all(out >= 0) and np.all(np.isfinite(out))


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        NaiveOrganism(seed=0).step(np.zeros(8), 0.1)


def test_determinism():
    a, b = NaiveOrganism(seed=5), NaiveOrganism(seed=5)
    assert np.array_equal(run(a, 3000), run(b, 3000))
    assert np.array_equal(a.plastic_weights(), b.plastic_weights())
    assert np.array_equal(a.dep_C, b.dep_C)
    assert not np.array_equal(run(NaiveOrganism(seed=6), 3000), run(NaiveOrganism(seed=5), 3000))


def test_no_innate_structure():
    """Nema CPG populacija; sve veze ka motornim pulama su iz iste raspodele (nema para A/B)."""
    o = NaiveOrganism(seed=0)
    assert set(o.populations()) == {"sens", "exc", "inh", "motor"}
    assert not hasattr(o, "sl_c") and not hasattr(o, "detune")
    We, Wi = o.weight_matrices()
    m = o.sl_m
    # motorne pule nemaju međusobne veze (nema recipročne inhibicije ni sprege)
    assert not We[m, m].any() and not Wi[m, m].any()
    # senzorno-motorne mape kreću od nule
    assert not o.dep_C.any() and not o.dep_M.any()


def test_components_registry_and_ablation():
    assert COMPONENTS == ("twitches", "dep")
    o = NaiveOrganism(NaiveConfig(components=()), seed=0)
    assert o.components == ()
    run(o, 3000)
    assert not o.dep_C.any() and not o.twitch.any()
    with pytest.raises(ValueError):
        NaiveOrganism(NaiveConfig(components=("telepatija",)), seed=0)


def test_dep_learns_only_when_plastic():
    s = lambda k: np.full(9, 0.3) + 0.2 * np.sin(np.arange(9) + k * 0.01)
    full = NaiveOrganism(seed=2)
    for k in range(20000):
        full.step(s(k), 0.1)
    assert np.any(full.dep_M) and np.linalg.norm(full.dep_C) > 0
    frozen = NaiveOrganism(seed=2, plasticity=False)
    w0 = frozen.plastic_weights()
    for k in range(20000):
        frozen.step(s(k), 0.1)
    assert not frozen.dep_C.any() and not frozen.dep_M.any()
    assert np.array_equal(w0, frozen.plastic_weights())


def test_twitches_hit_one_pool_at_a_time():
    o = NaiveOrganism(NaiveConfig(twitch_rate_Hz=50.0), seed=3)
    seen = set()
    for _ in range(20000):
        o.step(np.full(9, 0.3), 0.1)
        assert (o.twitch > 0).sum() <= 1
        if o.twitch.any():
            seen.add(int(np.argmax(o.twitch)))
    assert len(seen) >= 2


def test_reset_keeps_learning():
    o = NaiveOrganism(seed=4)
    run(o, 5000)
    C, M, w = o.dep_C.copy(), o.dep_M.copy(), o.plastic_weights()
    o.reset()
    assert np.array_equal(C, o.dep_C) and np.array_equal(M, o.dep_M)
    assert np.array_equal(w, o.plastic_weights())
    assert o._k == 0 and not o.ge.any()
