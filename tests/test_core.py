import numpy as np

from labirentgpt import model as M
from labirentgpt.maze import (DC, DR, Knowledge, expert_plan, generate_maze, optimistic_dist,
                              render_ascii, sense, simulate_ray, true_shortest)
from labirentgpt.pilot import distance_to_ray
from labirentgpt.webots_world import CELL, SENSOR_MAX, SENSOR_OFFSET, WALL_T


def test_maze_is_connected_and_symmetric():
    rng = np.random.default_rng(0)
    for _ in range(50):
        m = generate_maze(int(rng.integers(2, 7)), int(rng.integers(2, 7)), rng, 0.1)
        for r in range(m.h):
            for c in range(m.w):
                for d in range(4):
                    if m.open_[r, c, d]:
                        assert m.open_[r + DR[d], c + DC[d], (d + 2) % 4]
        assert true_shortest(m, (0, 0), (m.h - 1, m.w - 1)) < 10 ** 6


def test_expert_reaches_goal_with_partial_map():
    rng = np.random.default_rng(1)
    for _ in range(100):
        m = generate_maze(6, 6, rng, float(rng.choice([0, 0.2])))
        s, g = (int(rng.integers(6)), int(rng.integers(6))), (int(rng.integers(6)), int(rng.integers(6)))
        k = Knowledge(6, 6)
        pos = s
        sense(m, k, pos)
        for _ in range(200):
            if pos == g:
                break
            plan = expert_plan(k, pos, g, 4)
            d = "NESW".index(plan[0])
            assert m.open_[pos[0], pos[1], d]
            pos = (pos[0] + DR[d], pos[1] + DC[d])
            sense(m, k, pos)
        assert pos == g


def test_ascii_and_tokens():
    rng = np.random.default_rng(2)
    m = generate_maze(4, 5, rng)
    k = Knowledge(4, 5)
    sense(m, k, (0, 0))
    rows = render_ascii(k, (0, 0), (3, 4))
    assert len(rows) == 13 and all(len(r) == 13 for r in rows)
    x = M.make_input(M.encode_map(rows), "ES")
    assert x.shape == (M.SEQ_LEN,)
    assert list(M.make_target("ES")) == [M.STOI["E"], M.STOI["S"], M.END_ID, M.IGNORE]


def test_webots_distance_conversion_matches_2d_sensor():
    """Webots'taki sensör geometrisi 2B sensör modeliyle aynı (n_open, hit) değerini vermeli."""
    max_center = SENSOR_MAX + SENSOR_OFFSET
    for k in range(6):
        wall_face = (k + 0.5) * CELL - WALL_T / 2
        reading = min(wall_face, max_center)
        for noise in (-0.2, 0.0, 0.2):  # drone hücre merkezinden +-20 cm sapmış olsa bile
            n, hit = distance_to_ray(reading + noise if reading < max_center else reading,
                                     CELL, WALL_T, max_center)
            expect = (k, True) if k < 3 else (3, False)
            assert (n, hit) == expect, (k, noise, n, hit)


def test_model_forward_shapes():
    p, cfg = M.init_params(d=16, n_layer=1, n_head=2, d_ff=32)
    idx = np.zeros((3, M.SEQ_LEN), dtype=np.int64)
    assert M.forward(p, cfg, idx).shape == (3, 4, len(M.VOCAB))


# ---- Bildirilen hatalar için regresyon testleri ----
from labirentgpt.pilot import (AT_GOAL, BLOCKED, GAVE_UP, UNREACHABLE, Navigator)  # noqa: E402


class _FixedPlanner:
    """Modelsiz test planlayıcısı: her zaman verilen planı yazar."""

    def __init__(self, plan="E"):
        self.p = plan

    def plan(self, know, pos, goal, temperature=0.0, rng=None, **_):
        return self.p, {"steps": []}


def test_four_walls_does_not_crash_and_recovers():
    nav = Navigator(_FixedPlanner("E"), 4, 4, (0, 3))
    nav.observe((2, 2), [(0, True)] * 4)          # hatalı okuma: 4 duvar
    assert nav.next_move() is None and nav.status == BLOCKED
    nav.observe((2, 2), [(0, True), (1, True), (0, True), (0, True)])  # düzgün okuma
    assert nav.next_move() == 1                    # en son ölçüm geçerli


def test_forget_cell_after_persistent_glitch():
    nav = Navigator(_FixedPlanner("E"), 4, 4, (0, 3))
    nav.observe((2, 2), [(0, True)] * 4)
    nav.forget_cell()
    assert nav.next_move() == 1


def test_move_limit():
    nav = Navigator(_FixedPlanner("EW"), 3, 3, (0, 0), max_moves=4)
    pos = (2, 1)
    nav.observe(pos, [(0, True), (1, True), (0, True), (1, True)])
    moves = []
    while (d := nav.next_move()) is not None:
        moves.append(d)
        pos = (pos[0], pos[1] + (1 if d == 1 else -1))
        nav.observe(pos, [(0, True), (2 - pos[1], True), (0, True), (pos[1], True)])
    assert len(moves) == 4 and nav.status == GAVE_UP


def test_unreachable_goal():
    nav = Navigator(_FixedPlanner("E"), 3, 3, (0, 2))
    nav.know.set_edge((0, 2), 3, 0)   # hedefin batısı ve güneyi duvar -> kapalı
    nav.know.set_edge((0, 2), 2, 0)
    nav.observe((2, 0), [(2, True), (2, True), (0, True), (0, True)])
    assert nav.next_move() is None and nav.status == UNREACHABLE


def test_displacement_clears_plan_and_new_goal_resets():
    nav = Navigator(_FixedPlanner("EEE"), 4, 4, (0, 3), commit=3)
    nav.observe((3, 0), [(3, True), (3, False), (0, True), (0, True)])
    assert nav.next_move() == 1 and len(nav.queue) == 2
    nav.observe((1, 1), [(1, True), (2, True), (2, True), (1, True)])  # elle taşındı: beklenen (3,1)
    assert nav.n_displaced == 1 and nav.queue == []
    nav.goal = nav.pos
    assert nav.next_move() is None and nav.status == AT_GOAL
    nav.set_goal((3, 3))
    assert nav.status != AT_GOAL and nav.n_moves == 0 and nav.know.visits.sum() == 1


def test_confirmed_wall_survives_single_bad_reading():
    from labirentgpt.maze import OPEN, WALL
    k = Knowledge(4, 4)
    k.apply_ray((1, 1), 1, 0, True)
    k.apply_ray((1, 1), 1, 0, True)
    k.apply_ray((1, 1), 1, 3, False)      # tek hatalı 'boş' okuma
    assert k.known[1, 1, 1] == WALL
    k.apply_ray((1, 1), 1, 3, False)      # ısrarla boşsa duvar silinir
    assert k.known[1, 1, 1] == OPEN
