import numpy as np
import pytest

from experiments.dimension_life.life import run_life
from neural.soma import Soma
from neural.worlds import GeometricWorld, WorldSpec, make_world


def _live(world, soma, u, n):
    for _ in range(n):
        world.step(soma.drive(u, world.geometry(), 1.0), 1.0)


def test_body_at_rest_does_not_drift():
    w = make_world("rov", dims=3, entropy=1)
    s = Soma(entropy=1)
    P0 = w.P.copy()
    _live(w, s, np.zeros(10), 3000)
    assert np.abs(w.P - P0).max() < 0.01        # metara


def test_contact_has_no_coordinates():
    w = make_world("rov", dims=4, entropy=1)
    c = w.step(Soma(entropy=1).drive(np.zeros(10), w.geometry(), 1.0), 1.0)
    assert set(c) == {"slip_m_s", "normal_N", "weight_N", "side_N", "front_N", "back_N",
                      "oto_fwd", "oto_side", "oto_vert", "yaw_rad_s", "roll_rad_s", "radiance"}
    assert set(w.geometry()) == {"L", "d", "L_dot", "has_side", "has_twist"}


@pytest.mark.parametrize("dims", [1, 2, 3, 7])
def test_any_number_of_dimensions(dims):
    w = make_world("rov", dims=dims, entropy=1)
    _live(w, Soma(entropy=1), np.full(10, 0.3), 200)
    p = w.probe()
    assert p["P"].shape == (3, dims) and len(p["opened_ms"]) == dims


def test_escape_is_physically_possible_but_needs_coordination():
    r = run_life("scripted_gait", dims=2, duration_s=10, entropy=1)
    assert r["level"] == 2
    w = run_life("random_motor", dims=2, duration_s=10, entropy=1)
    assert w["level"] == 1


def test_flat_world_has_no_trench():
    w = GeometricWorld(WorldSpec(dims=2, trench=False), entropy=1)
    assert not np.any(w._slope)


def test_same_birth_different_entropy_differs():
    a = run_life("random_motor", dims=2, duration_s=2, genome_seed=0, entropy=1)
    b = run_life("random_motor", dims=2, duration_s=2, genome_seed=0, entropy=2)
    assert a["max_reach"] != b["max_reach"] or a["path_len_axis0"] != b["path_len_axis0"]


def test_si_units_and_newton_third_law():
    """Unutrašnje sile tela su u zbiru nula: bez trenja težište stoji (treći Njutnov zakon)."""
    from dataclasses import replace as rp
    from neural.worlds.geometric import WorldSpec
    w = GeometricWorld(rp(WorldSpec(dims=3), mu_static=0.0, mu_kinetic=0.0), entropy=1)
    s = Soma(entropy=1)
    c0 = w.P.mean(0).copy()
    rng = np.random.default_rng(0)
    for _ in range(2000):
        w.step(s.drive(rng.random(10), w.geometry(), 1.0), 1.0)
    assert np.allclose(w.P.mean(0), c0, atol=1e-9)
    assert abs(w.spec.g - 9.80665) < 1e-12
