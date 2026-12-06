import math

import numpy as np

from autodrome_driver_group_9.planning_utils import (
    GridMap, CenterlineProgress, astar, smooth_path, curvature, resample,
    pure_pursuit_steer, arc_obstacle_distance, parse_vehicle_parameters,
    lookahead_point)
from autodrome_driver_group_9.core import GlobalPlannerCore, PurePursuitCore


def corridor_map(res=0.05):
    # 20 m x 6 m box, 3 m wide free corridor along y in [1.5, 4.5],
    # with a block in the middle of the corridor.
    W, H = int(20 / res), int(6 / res)
    occ = np.ones((H, W), dtype=np.int8) * 100
    occ[int(1.5 / res):int(4.5 / res), :] = 0
    occ[int(2.6 / res):int(3.4 / res), int(9.6 / res):int(10.4 / res)] = 100
    return occ.ravel(), W, H, res


def test_world_grid_roundtrip_rotated():
    g = GridMap(np.zeros(100 * 80), 100, 80, 0.1, 2.0, -3.0, 0.7)
    for x, y in [(2.5, -2.0), (5.0, 1.0), (3.3, 2.2)]:
        r, c = g.world_to_grid(x, y)
        wx, wy = g.grid_to_world(r, c)
        assert math.hypot(wx - x, wy - y) <= 0.1 * math.sqrt(2) / 2 + 1e-9


def test_inflation_and_unknown_blocked():
    data = np.zeros(50 * 50, dtype=np.int8)
    data[25 * 50 + 25] = 100
    data[0] = -1
    g = GridMap(data, 50, 50, 0.1, 0, 0, inflation_radius=0.3)
    assert g.blocked[0, 0]                      # unknown
    assert g.blocked[25, 27] and not g.blocked[25, 29]   # 0.3 m inflation


def test_astar_avoids_block_and_smoothing_stays_free():
    data, W, H, res = corridor_map()
    g = GridMap(data, W, H, res, 0, 0, inflation_radius=0.4)
    s = g.world_to_grid(1.0, 3.0)
    t = g.world_to_grid(19.0, 3.0)
    cells, _ = astar(g, s, t)
    assert cells is not None
    xy = np.array([g.grid_to_world(*c) for c in cells])
    assert g.points_free(xy).all()
    sm, info = smooth_path(xy, g, kappa_max=1.0)
    assert g.points_free(sm).all()
    assert info['max_kappa'] <= 1.05


def test_astar_none_when_blocked():
    data, W, H, res = corridor_map()
    d = data.reshape(H, W).copy()
    d[:, int(5 / res):int(5.2 / res)] = 100
    g = GridMap(d.ravel(), W, H, res, 0, 0, inflation_radius=0.4)
    cells, _ = astar(g, g.world_to_grid(1, 3), g.world_to_grid(19, 3))
    assert cells is None


def test_progress_monotonic_and_windowed():
    t = np.linspace(0, 2 * math.pi, 600, endpoint=False)
    cl = np.column_stack([10 * np.cos(t), 10 * np.sin(t)])
    pr = CenterlineProgress(cl)
    pr.update(10, 0)
    assert pr.idx == 0
    pr.update(10 * math.cos(0.1), 10 * math.sin(0.1))
    i1 = pr.idx
    assert i1 > 0
    pr.update(10, 0)              # moving back never reduces progress
    assert pr.idx == i1
    pr.update(-10, 0)             # far jump (other side): held, flagged
    assert pr.idx == i1 and pr.offtrack


def test_full_lap_finish_detection():
    t = np.linspace(0, 2 * math.pi, 600, endpoint=False)
    cl = np.column_stack([10 * np.cos(t), 10 * np.sin(t)])
    gp = GlobalPlannerCore(cl, finish_extra_m=0.5)
    for k in range(0, 600 + 10, 3):
        gp.progress.update(*cl[k % 600])
    assert gp.finished()


def test_pure_pursuit_sign():
    # Target to the left -> positive steering.
    assert pure_pursuit_steer(0, 0, 0, (2.0, 0.5), 0.33) > 0
    assert pure_pursuit_steer(0, 0, 0, (2.0, -0.5), 0.33) < 0
    assert abs(pure_pursuit_steer(0, 0, 0, (2.0, 0.0), 0.33)) < 1e-9


def test_pp_core_curve_slowdown_and_safety():
    s = np.linspace(0, 10, 101)
    straight = np.column_stack([s, np.zeros_like(s)])
    ang = np.linspace(0, math.pi, 101)
    turn = np.column_stack([np.sin(ang), 1 - np.cos(ang)])  # R = 1 m
    pp = PurePursuitCore(v_max=6.0, a_lat=4.0)
    v1, _, _ = pp.compute(0, 0, 0, 3.0, straight)
    v2, _, _ = pp.compute(0, 0, 0, 3.0, turn)
    assert v1 > v2
    assert v2 <= math.sqrt(4.0 / 1.0) + 0.3
    # Obstacle 1.0 m ahead: gap after bumper (0.35) + margin (0.30) is
    # 0.35 m -> v <= sqrt(2 * 1.8 * 0.35).
    v3, _, d = pp.compute(0, 0, 0, 1.0, straight,
                          (np.array([1.0]), np.array([0.0])))
    assert abs(v3 - math.sqrt(2 * 1.8 * 0.35)) < 1e-6
    # Same obstacle while driving much faster -> hard brake (0 command).
    v6, _, d6 = pp.compute(0, 0, 0, 3.0, straight,
                           (np.array([1.0]), np.array([0.0])))
    assert v6 == 0.0 and 'hard brake' in d6['reason']
    # Obstacle 0.6 m ahead (inside the margin) -> stop.
    v5, _, _ = pp.compute(0, 0, 0, 3.0, straight,
                          (np.array([0.6]), np.array([0.0])))
    assert v5 == 0.0
    # Obstacle beside the corridor -> no effect.
    v4, _, _ = pp.compute(0, 0, 0, 3.0, straight,
                          (np.array([1.0]), np.array([1.0])))
    assert v4 == v1


def test_arc_obstacle_distance_left_turn():
    R = 2.0
    th = math.radians(60)
    p = (R * math.sin(th), R - R * math.cos(th))   # on the arc
    d = arc_obstacle_distance([p[0]], [p[1]], 1 / R, 0.3)
    assert abs(d - R * th) < 1e-6
    # Same point but on a right turn is far from that arc.
    assert arc_obstacle_distance([p[0]], [p[1]], -1 / R, 0.3) == math.inf


def test_lookahead_point_distance():
    s = np.linspace(0, 10, 101)
    path = np.column_stack([s, np.zeros_like(s)])
    p, _ = lookahead_point(path, 0, 0.0, 0.3, 2.0)
    assert abs(math.hypot(p[0], p[1] - 0.3) - 2.0) < 0.02


def test_vehicle_param_parsing():
    vp = parse_vehicle_parameters(
        '{"wheelbase": 0.36, "footprint": {"length": 0.7, "width": 0.4},'
        ' "max_steering_angle": 0.4189, "max_steering_rate": 3.2}')
    assert vp['wheelbase'] == 0.36
    assert abs(vp['max_steer'] - 0.4189) < 1e-9
    assert vp['length'] == 0.7 and vp['width'] == 0.4


def test_curvature_circle():
    t = np.linspace(0, math.pi, 400)
    c = np.column_stack([2 * np.cos(t), 2 * np.sin(t)])
    k = curvature(resample(c, 0.1))
    assert abs(np.median(k) - 0.5) < 0.01


def test_progress_recovers_after_lag():
    # Straight centerline, 0.1 m spacing, 100 m long.
    xs = np.arange(0, 100, 0.1)
    cl = np.column_stack([xs, np.zeros_like(xs)])
    p = CenterlineProgress(cl)
    p.update(0.0, 0.0)
    # The car jumps 20 m ahead between updates (planner lagged).
    p.update(20.0, 0.0)
    assert not p.offtrack
    assert abs(cl[p.idx, 0] - 20.0) < 0.2
    # Far off to the side: hold progress.
    i = p.idx
    p.update(25.0, 10.0)
    assert p.offtrack and p.idx == i
