"""Eğitim verisi: rastgele labirentlerde "gürültülü öğretmen" uçuşları.

Her bölümde rastgele boyut (3..6), rastgele döngü oranı, rastgele başlangıç ve
rastgele hedef seçilir (hedef her yönde olabilir). Drone harita bilmeden başlar,
sensörleriyle keşfeder. Uçuşun her adımında (ASCII harita -> doğru plan) çifti
kaydedilir. Öğretmen bazen bilerek yanlış hamle yapar (eps), böylece model
"hatadan sonra toparlanma" durumlarını da görür.
"""
from __future__ import annotations

import argparse

import numpy as np

from . import model as M
from .maze import (DC, DIRS, DR, OPEN, Knowledge, expert_plan, generate_maze,
                   optimistic_dist, policy_field, render_ascii, sense)

SIZES = [3, 4, 5, 6]
SIZE_P = [0.10, 0.20, 0.30, 0.40]
LOOPS = [0.0, 0.0, 0.05, 0.1, 0.2]


def random_task(rng):
    h = int(rng.choice(SIZES, p=SIZE_P))
    w = int(rng.choice(SIZES, p=SIZE_P))
    maze = generate_maze(h, w, rng, float(rng.choice(LOOPS)))
    cells = [(r, c) for r in range(h) for c in range(w)]
    i, j = rng.choice(len(cells), size=2, replace=False)
    return maze, cells[i], cells[j]


def state_to_example(know, pos, goal, plan, dist=None):
    rows = render_ascii(know, pos, goal)
    map_ids = M.encode_map(rows)
    aux = M.make_aux(policy_field(know, goal, dist))
    return (M.make_input(map_ids, plan).astype(np.uint8), M.make_target(plan).astype(np.int8),
            aux.astype(np.int8))


def rollout_states(rng, maze, start, goal, known_map: bool, eps: float, max_steps=200):
    know = Knowledge(maze.h, maze.w)
    if known_map:
        know.reveal_all(maze)
    pos = start
    know.visits[pos] += 1
    sense(maze, know, pos)
    out = []
    for _ in range(max_steps):
        if pos == goal:
            break
        dist = optimistic_dist(know, goal)
        plan = expert_plan(know, pos, goal, M.PLAN_LEN, dist)
        out.append(state_to_example(know, pos, goal, plan, dist))
        if rng.random() < eps:
            opts = [d for d in range(4) if know.known[pos[0], pos[1], d] == OPEN]
            d = opts[int(rng.integers(len(opts)))]
        else:
            d = DIRS.index(plan[0])
        pos = (pos[0] + DR[d], pos[1] + DC[d])
        know.visits[pos] += 1
        sense(maze, know, pos)
    return out


def make_dataset(n_episodes: int, seed: int, known_frac=0.2):
    rng = np.random.default_rng(seed)
    X, Y, A = [], [], []
    for _ in range(n_episodes):
        maze, s, g = random_task(rng)
        eps = float(rng.choice([0.0, 0.1, 0.2, 0.35]))
        for x, y, a in rollout_states(rng, maze, s, g, rng.random() < known_frac, eps):
            X.append(x)
            Y.append(y)
            A.append(a)
    return np.stack(X), np.stack(Y), np.stack(A)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="data/train.npz")
    a = ap.parse_args()
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    X, Y, A = make_dataset(a.episodes, a.seed)
    np.savez_compressed(a.out, X=X, Y=Y, A=A)
    print(f"{len(X)} örnek -> {a.out}")
