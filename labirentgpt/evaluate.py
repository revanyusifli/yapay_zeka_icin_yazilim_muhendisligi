"""Görülmemiş labirentlerde değerlendirme + karşılaştırma yöntemleri.

    python -m labirentgpt.evaluate --n 200
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .maze import (DC, DIRS, DR, OPEN, expert_plan, generate_maze, simulate_ray,
                   true_shortest)
from .pilot import MazeGPTPlanner, Navigator


# --- karşılaştırma "planlayıcıları" (Navigator ile aynı arayüz) ---
class ExpertPlanner:
    """Öğretmen: iyimser BFS (modelin taklit etmeyi öğrendiği algoritma)."""

    def plan(self, know, pos, goal, temperature=0.0, rng=None, **_):
        return expert_plan(know, pos, goal, 4), {"steps": []}


class RandomPlanner:
    def plan(self, know, pos, goal, temperature=0.0, rng=None, **_):
        opts = [d for d in range(4) if know.known[pos[0], pos[1], d] == OPEN]
        return DIRS[opts[int(rng.integers(len(opts)))]], {"steps": []}


def run_wall_follower(maze, start, goal, max_steps):
    """Sağ el kuralı (klasik labirent çözme)."""
    pos, heading, steps = start, 0, 0
    while pos != goal and steps < max_steps:
        for turn in (1, 0, 3, 2):  # sağ, düz, sol, geri
            d = (heading + turn) % 4
            if maze.open_[pos[0], pos[1], d]:
                heading = d
                break
        pos = (pos[0] + DR[heading], pos[1] + DC[heading])
        steps += 1
    return pos == goal, steps


def run_episode(maze, start, goal, planner, known=False, commit=2, max_steps=None, seed=0, record=False):
    max_steps = max_steps or 6 * maze.h * maze.w
    nav = Navigator(planner, maze.h, maze.w, goal, commit=commit, known_maze=maze if known else None, seed=seed)
    pos = start
    nav.observe(pos, [simulate_ray(maze, pos, d) for d in range(4)])
    frames = []
    steps = 0
    while steps < max_steps:
        d = nav.next_move()
        if record:
            frames.append({"pos": pos, "known": nav.know.known.copy(), "visits": nav.know.visits.copy(),
                           "plan": nav.last_plan, "info": nav.last_info, "queue": list(nav.queue), "move": d})
        if d is None:
            break
        assert maze.open_[pos[0], pos[1], d], "duvara çarpma (olmamalı)"
        pos = (pos[0] + DR[d], pos[1] + DC[d])
        steps += 1
        nav.observe(pos, [simulate_ray(maze, pos, dd) for dd in range(4)])
    res = {"success": pos == tuple(goal), "steps": steps, "plans": nav.n_plans, "masked": nav.n_masked}
    if record:
        res["frames"] = frames
    return res


def make_suite(n, seed, sizes=(6,), loops=(0.0, 0.05, 0.1, 0.2)):
    rng = np.random.default_rng(seed)
    tasks = []
    for _ in range(n):
        h = int(rng.choice(sizes))
        w = int(rng.choice(sizes))
        maze = generate_maze(h, w, rng, float(rng.choice(loops)))
        while True:
            s = (int(rng.integers(h)), int(rng.integers(w)))
            g = (int(rng.integers(h)), int(rng.integers(w)))
            if s != g:
                break
        tasks.append((maze, s, g))
    return tasks


def summarize(results, tasks):
    ok = [r for r in results if r["success"]]
    ratios = [r["steps"] / true_shortest(t[0], t[1], t[2]) for r, t in zip(results, tasks) if r["success"]]
    return {"basari": f"{len(ok)}/{len(results)}", "basari_orani": round(len(ok) / len(results), 3),
            "yol_orani_ort": round(float(np.mean(ratios)), 2) if ratios else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/mazegpt.npz")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--commit", type=int, default=2)
    ap.add_argument("--out", default="runs/eval.json")
    a = ap.parse_args()

    gpt = MazeGPTPlanner(a.ckpt)
    suites = {
        "kesif_6x6": (make_suite(a.n, 12345), False),
        "bilinen_harita_6x6": (make_suite(a.n, 12345), True),
        "karisik_boyut_3-6": (make_suite(a.n, 777, sizes=(3, 4, 5, 6)), False),
    }
    report = {}
    for name, (tasks, known) in suites.items():
        report[name] = {}
        t0 = time.time()
        res = [run_episode(m, s, g, gpt, known=known, commit=a.commit, seed=i) for i, (m, s, g) in enumerate(tasks)]
        dt = time.time() - t0
        rep = summarize(res, tasks)
        n_plans = sum(r["plans"] for r in res)
        rep["plan_sayisi"] = n_plans
        rep["maske_gereken_harf_orani"] = round(sum(r["masked"] for r in res) / max(1, 4 * n_plans), 4)
        rep["plan_basi_ms"] = round(1000 * dt / max(1, n_plans), 1)
        report[name]["MazeGPT"] = rep
        report[name]["ogretmen_iyimser_BFS"] = summarize(
            [run_episode(m, s, g, ExpertPlanner(), known=known, commit=a.commit) for m, s, g in tasks], tasks)
        wf = []
        for m, s, g in tasks:
            ok, st = run_wall_follower(m, s, g, 6 * m.h * m.w)
            wf.append({"success": ok, "steps": st})
        report[name]["sag_el_kurali"] = summarize(wf, tasks)
        report[name]["rastgele"] = summarize(
            [run_episode(m, s, g, RandomPlanner(), known=known, commit=1, seed=i) for i, (m, s, g) in enumerate(tasks)],
            tasks)
        print(name, json.dumps(report[name], ensure_ascii=False, indent=1), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
