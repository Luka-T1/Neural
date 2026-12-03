import numpy as np

from experiments.reasoning.permute import make_permutation, PermutedController
from experiments.reasoning.probes import ridge_cv_r2, auc
from experiments.reasoning.run import run_reasoning_life
from neural.organism.anatomy import N_AFFERENT, N_MUSCLE, IA, SKIN, VESTIBULAR, PAIRS


def test_permutation_stays_inside_anatomical_groups_and_keeps_reflex_wiring():
    perm_m, src = make_permutation(np.random.default_rng(0))
    assert sorted(perm_m) == list(range(N_MUSCLE)) and sorted(src) == list(range(N_AFFERENT))
    assert set(src[list(SKIN)]) == set(SKIN) and set(src[list(VESTIBULAR)]) == set(VESTIBULAR)
    for b in range(N_MUSCLE):               # vreteno mišića b u mozgu je vreteno istog mišića u telu
        assert src[IA[b]] == IA[perm_m[b]]
    pairs = {tuple(sorted(p)) for p in PAIRS}
    assert {tuple(sorted(perm_m[2 * i:2 * i + 2])) for i in range(len(PAIRS))} == pairs


class _Echo:
    def step(self, aff, dt):
        return np.asarray(aff)[:N_MUSCLE]


def test_permuted_controller_routes_both_ways():
    pc = PermutedController(_Echo(), np.random.default_rng(1))
    aff = np.arange(N_AFFERENT, dtype=float)
    u = pc.step(aff, 1.0)
    assert np.allclose(u[pc.perm_m], aff[pc.src][:N_MUSCLE])


def test_probes():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 5))
    y = X[:, 0] * 2 + 0.1 * rng.standard_normal(2000)
    assert ridge_cv_r2(X, y) > 0.9
    assert ridge_cv_r2(rng.standard_normal((2000, 5)), y) < 0.1
    assert abs(auc(np.r_[np.ones(50), np.zeros(50)], np.r_[np.ones(50), np.zeros(50)].astype(bool)) - 1.0) < 1e-9


def test_reasoning_life_runs_and_reports(tmp_path):
    r = run_reasoning_life("wm", "lazni", dims=3, minutes=0.05, entropy=1, out_dir=tmp_path, permute=True)
    for k in ("slope_frac", "r2_height_from_brain", "auc_residual_slope", "wm_gain", "anomalies_end"):
        assert k in r
    assert (tmp_path / f"{r['name']}.json").exists()
