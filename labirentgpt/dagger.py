"""DAgger: modeli kendi uçuşlarında hata yaptığı durumlardan öğretmek.

1) Eğitilmiş MazeGPT labirentlerde kendi başına uçar.
2) Geçtiği her durum için öğretmen (iyimser BFS) doğru planı yazar.
3) Bu yeni örnekler eski verilere eklenir ve model ince ayar yapılır.

    python -m labirentgpt.dagger --episodes 1500 --out data/dagger.npz
"""
from __future__ import annotations

import argparse

import numpy as np

from . import model as M
from .data import random_task, state_to_example
from .maze import DC, DR, expert_plan, optimistic_dist, simulate_ray
from .pilot import MazeGPTPlanner, Navigator


def collect(planner, n_episodes, seed):
    rng = np.random.default_rng(seed)
    X, Y, A = [], [], []
    fails = 0
    for ep in range(n_episodes):
        maze, s, g = random_task(rng)
        known = rng.random() < 0.2
        nav = Navigator(planner, maze.h, maze.w, g, commit=int(rng.choice([1, 2])),
                        known_maze=maze if known else None, seed=ep)
        pos = s
        nav.observe(pos, [simulate_ray(maze, pos, d) for d in range(4)])
        for _ in range(6 * maze.h * maze.w):
            if pos == g:
                break
            dist = optimistic_dist(nav.know, g)
            plan = expert_plan(nav.know, pos, g, M.PLAN_LEN, dist)
            x, y, aux = state_to_example(nav.know, pos, g, plan, dist)
            X.append(x)
            Y.append(y)
            A.append(aux)
            d = nav.next_move()
            if d is None:
                break
            pos = (pos[0] + DR[d], pos[1] + DC[d])
            nav.observe(pos, [simulate_ray(maze, pos, dd) for dd in range(4)])
        fails += pos != g
    return np.stack(X), np.stack(Y), np.stack(A), fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/mazegpt.npz")
    ap.add_argument("--episodes", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--out", default="data/dagger.npz")
    a = ap.parse_args()
    X, Y, A, fails = collect(MazeGPTPlanner(a.ckpt), a.episodes, a.seed)
    np.savez_compressed(a.out, X=X, Y=Y, A=A)
    print(f"{len(X)} yeni örnek, {fails}/{a.episodes} bölümde hedefe ulaşılamadı -> {a.out}")


if __name__ == "__main__":
    main()
