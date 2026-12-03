import numpy as np

from neural.worlds import make_world

_D = {"F_ax": 0.0, "F_bend": 0.0, "k_res": 0.0, "c_tissue": 0.0, "loads": [1 / 3] * 3}


def test_empty_world_has_no_slope_anywhere():
    w = make_world("prazan", dims=4, entropy=1)
    w.P[:, 1:] = 0.3
    assert w.height() == 0.0 and not np.any(w._grad_h(w.P))


def test_fake_world_tilts_but_does_not_move_a_resting_body():
    w = make_world("lazni", dims=4, entropy=1)
    P0 = w.P.copy()
    seen = 0.0
    for _ in range(20000):
        con = w.step(_D, 1.0)
        seen = max(seen, abs(con["oto_vert"]))
    assert np.any(w._drift[1:] != 0) and w._drift[0] == 0.0
    assert seen > 0.0                       # telo oseća nagib
    assert np.allclose(w.P, P0, atol=1e-6)  # ali ga nagib ne pomera (manji od ugla trenja)
