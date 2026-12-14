"""2B demo animasyonu: solda gerçek labirent ve drone'un bildiği kısım, sağda
modelin okuduğu ASCII metin ve yazdığı plan.

    python -m labirentgpt.render_demo --seed 3 --out runs/demo.gif
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
from PIL import Image

from .evaluate import make_suite, run_episode
from .maze import DC, DIRS, DR, WALL, Knowledge, render_ascii
from .pilot import MazeGPTPlanner

CS = 60  # hücre pikseli
BG = (250, 248, 244)
INK = (40, 40, 40)


def draw_frame(maze, goal, fr, step_no, total):
    h, w = maze.h, maze.w
    pad = 20
    W_left = w * CS + 2 * pad
    H = max(h * CS + 2 * pad + 40, 520)
    W_right = 420
    img = np.full((H, W_left + W_right, 3), BG, np.uint8)
    known = fr["known"]
    # hücre zeminleri: ziyaret edilen hücreler hafif mavi
    for r in range(h):
        for c in range(w):
            x0, y0 = pad + c * CS, pad + r * CS
            col = (235, 220, 200) if fr["visits"][r, c] > 0 else (255, 255, 255)
            cv2.rectangle(img, (x0, y0), (x0 + CS, y0 + CS), col, -1)
    # duvarlar: bilinen = koyu, henüz bilinmeyen gerçek duvar = açık gri
    for r in range(h):
        for c in range(w):
            x0, y0 = pad + c * CS, pad + r * CS
            seg = {0: ((x0, y0), (x0 + CS, y0)), 1: ((x0 + CS, y0), (x0 + CS, y0 + CS)),
                   2: ((x0, y0 + CS), (x0 + CS, y0 + CS)), 3: ((x0, y0), (x0, y0 + CS))}
            for d in range(4):
                if not maze.open_[r, c, d]:
                    k = known[r, c, d] == WALL
                    cv2.line(img, *seg[d], INK if k else (200, 200, 200), 4 if k else 2, cv2.LINE_AA)
    # hedef ve plan
    gy, gx = pad + goal[0] * CS + CS // 2, pad + goal[1] * CS + CS // 2
    cv2.circle(img, (gx, gy), CS // 3, (90, 190, 60), -1, cv2.LINE_AA)
    r, c = fr["pos"]
    pts = [(pad + c * CS + CS // 2, pad + r * CS + CS // 2)]
    upcoming = ([fr["move"]] if fr["move"] is not None else []) + fr["queue"]
    for d in upcoming:
        r, c = r + DR[d], c + DC[d]
        pts.append((pad + c * CS + CS // 2, pad + r * CS + CS // 2))
    for a, b in zip(pts, pts[1:]):
        cv2.arrowedLine(img, a, b, (40, 120, 240), 3, cv2.LINE_AA, tipLength=0.25)
    dy, dx = pad + fr["pos"][0] * CS + CS // 2, pad + fr["pos"][1] * CS + CS // 2
    cv2.circle(img, (dx, dy), CS // 4, (50, 50, 220), -1, cv2.LINE_AA)
    cv2.putText(img, f"adim {step_no}/{total}", (pad, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, INK, 1, cv2.LINE_AA)

    # sağ panel: ASCII metin (sabit aralıklı ızgara)
    know = Knowledge(h, w)
    know.known, know.visits = known, fr["visits"]
    rows = render_ascii(know, fr["pos"], goal)
    x0 = W_left + 10
    cv2.putText(img, "MazeGPT girdisi (ASCII):", (x0, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, INK, 1, cv2.LINE_AA)
    cw, ch_ = 18, 22
    for i, row in enumerate(rows[: 2 * h + 1]):
        for j, chh in enumerate(row[: 2 * w + 1]):
            color = {"D": (50, 50, 220), "G": (60, 160, 40), "?": (150, 150, 150), ".": (200, 130, 60)}.get(chh, INK)
            cv2.putText(img, chh, (x0 + j * cw, 60 + i * ch_), cv2.FONT_HERSHEY_DUPLEX, 0.6, color, 1, cv2.LINE_AA)
    yb = 60 + (2 * h + 1) * ch_ + 15
    cv2.putText(img, f"> {fr['plan']}", (x0, yb), cv2.FONT_HERSHEY_DUPLEX, 0.8, (40, 120, 240), 1, cv2.LINE_AA)
    if fr["info"] and fr["info"].get("steps"):
        s = fr["info"]["steps"][0]["probs"]
        txt = "  ".join(f"{k}:{v:.2f}" for k, v in s.items())
        cv2.putText(img, "ilk hamle olasiliklari:", (x0, yb + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1, cv2.LINE_AA)
        cv2.putText(img, txt, (x0, yb + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, INK, 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/mazegpt.npz")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--out", default="runs/demo.gif")
    a = ap.parse_args()
    maze, s, g = make_suite(a.index + 1, a.seed)[a.index]
    res = run_episode(maze, s, g, MazeGPTPlanner(a.ckpt), commit=2, record=True)
    frames = res["frames"]
    imgs = []
    for i, fr in enumerate(frames):
        im = draw_frame(maze, g, fr, i, len(frames) - 1)
        imgs.append(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
    imgs[0].save(a.out, save_all=True, append_images=imgs[1:] + [imgs[-1]] * 4, duration=450, loop=0)
    print(f"{'BAŞARILI' if res['success'] else 'başarısız'}: {res['steps']} adım, {res['plans']} plan -> {a.out}")


if __name__ == "__main__":
    main()
