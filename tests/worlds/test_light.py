import numpy as np

from neural.soma import Soma
from neural.worlds import make_world
from neural.soma.eyespots import Eyespots

_D = {"F_ax": 0.0, "F_bend": 0.0, "k_res": 0.0, "c_tissue": 0.0, "loads": [1 / 3] * 3}


def _world(dims=4):
    s = Soma(entropy=1)
    return make_world("rov_svetlo", dims=dims, entropy=2, body=s.physique()), s


def test_born_with_one_dimensional_vision_only():
    w, s = _world()
    o, d = w.light.receptor_rays(w.P, (w.e, w.b1, w.c), s.physique()["eyes"], 0.0, np.random.default_rng(0))
    assert np.allclose(d[..., 1:], 0.0)                 # nijedan zrak ne ide u neosvojenu osu
    assert np.allclose(w.light.pos[:, 1:], 0.0)         # predmeti su samo na liniji


def test_vision_carries_no_information_about_unconquered_axes():
    w, s = _world()
    eyes = s.physique()["eyes"]
    o, d = w.light.receptor_rays(w.P, (w.e, w.b1, w.c), eyes, 0.0, np.random.default_rng(0))
    a = w.light.render(o, d)
    P2 = w.P.copy()
    P2[:, 1:] += 0.4                                    # isto mesto na liniji, ali na kosini skrivenih osa
    o2, d2 = w.light.receptor_rays(P2, (w.e, w.b1, w.c), eyes, 0.0, np.random.default_rng(0))
    assert np.allclose(a, w.light.render(o2, d2))


def test_conquering_an_axis_grows_world_and_vision_gradually():
    w, s = _world()
    n0 = len(w.light.rad)
    w.light.conquer(2, 0.0)
    assert w.light.k == 2 and len(w.light.rad) > n0
    eyes = s.physique()["eyes"]
    _, d0 = w.light.receptor_rays(w.P, (w.e, w.b1, w.c), eyes, 0.0, np.random.default_rng(0))
    _, d1 = w.light.receptor_rays(w.P, (w.e, w.b1, w.c), eyes, w.light.mature_ms, np.random.default_rng(0))
    assert np.abs(d1[:, 0, 2]).sum() > np.abs(d0[:, 0, 2]).sum()
    assert np.allclose(d1[..., [1, 3]], 0.0)


def test_body_can_push_a_bead():
    w, s = _world(dims=1)
    w.light.pos[0] = [w.P[0, 0] + 0.03 + w.light.rad[0] - 0.01]
    p0 = w.light.pos[0].copy()
    for _ in range(50):
        w.step(_D, 1.0)
    assert np.abs(w.light.pos[0] - p0).sum() > 0


def test_eye_modes():
    rad = np.full((8, 6), 3.0)
    on = Eyespots(np.random.default_rng(0), "on").sense(rad, 20.0)
    off = Eyespots(np.random.default_rng(0), "off").sense(rad, 20.0)
    assert on.mean() > off.mean() + 0.2 and abs(off.mean() - 0.5) < 0.05
