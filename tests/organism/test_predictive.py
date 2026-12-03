import numpy as np

from neural.organism.brain import Brain, BrainConfig, COMPONENTS
from neural.organism.predictive import PredictiveModel


def test_state_helps_predict_what_current_input_cannot():
    """Signal sa kašnjenjem: sledeća vrednost zavisi od onoga što je bilo pre 50 ms; model bez stanja to ne vidi."""
    rng = np.random.default_rng(0)
    wm = PredictiveModel(3, 1, np.random.default_rng(1), n_res=150, horizons=(1, 5), eval_channels=[0])
    hist = [0.0] * 6
    for t in range(8000):
        m = float(rng.random() < 0.05)
        hist.append(m)
        s = np.array([hist[-6], rng.normal() * 0.05, 0.0])     # osećaj = sopstvena komanda od pre 5 koraka
        wm.step(s, np.array([m]))
    g = wm.gain_vs_linear()
    assert g[0] > 0.05, g   # model bez stanja ne zna šta je bilo pre 50 ms
    assert np.all(np.isfinite(wm.epistemic)) and wm.epi[0] >= 0


def test_brain_has_predictive_by_default_and_can_drop_it():
    assert "predictive" in COMPONENTS
    b = Brain(genome_seed=0, entropy=1)
    assert b.wm is not None
    c = BrainConfig(components=tuple(x for x in COMPONENTS if x != "predictive"))
    assert Brain(c, genome_seed=0, entropy=1).wm is None


def test_predictive_does_not_change_rest_of_anatomy():
    a = Brain(genome_seed=3, entropy=1)
    c = BrainConfig(components=tuple(x for x in COMPONENTS if x != "predictive"))
    b = Brain(c, genome_seed=3, entropy=1)
    assert np.array_equal(a._WeT, b._WeT) and np.array_equal(a._WiT, b._WiT)
