"""MazeGPT eğitimi (sadece numpy). AdamW + ısınma + kosinüs öğrenme oranı.

    python -m labirentgpt.train --minutes 60
    python -m labirentgpt.train --data data/train.npz data/dagger.npz --init checkpoints/mazegpt.npz --minutes 15
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time

import numpy as np

from . import model as M
from .data import make_dataset


class AdamW:
    def __init__(self, p, lr=3e-3, betas=(0.9, 0.98), eps=1e-8, wd=0.01):
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.b1, self.b2, self.eps, self.wd, self.t = betas[0], betas[1], eps, wd, 0
        self.lr = lr

    def step(self, p, g, lr):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for k in p:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g[k] * g[k]
            upd = (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)
            if p[k].ndim == 2 and k not in ("row", "col", "pln", "tok"):
                upd = upd + self.wd * p[k]
            p[k] -= (lr * upd).astype(np.float32)


def evaluate_tokens(p, cfg, X, Y, bs=128):
    tot = cor = first = n_first = exact = 0
    for i in range(0, len(X), bs):
        logits = M.forward(p, cfg, X[i:i + bs].astype(np.int64))
        pred = logits.argmax(-1)
        y = Y[i:i + bs].astype(np.int64)
        valid = y != M.IGNORE
        tot += valid.sum()
        cor += ((pred == y) & valid).sum()
        first += (pred[:, 0] == y[:, 0]).sum()
        n_first += len(y)
        exact += (((pred == y) | ~valid).all(1)).sum()
    return cor / tot, first / n_first, exact / n_first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=None, help="hazır .npz veri dosyaları")
    ap.add_argument("--episodes", type=int, default=15000)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--steps", type=int, default=100000)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--init", default=None, help="kaldığı yerden devam / ince ayar")
    ap.add_argument("--out", default="checkpoints/mazegpt.npz")
    ap.add_argument("--log", default="runs/train_log.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aux-w", type=float, default=0.5, help="hücre-oku yardımcı görevinin ağırlığı")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    if a.data:
        parts = [np.load(f) for f in a.data]
        X = np.concatenate([z["X"] for z in parts])
        Y = np.concatenate([z["Y"] for z in parts])
        A = np.concatenate([z["A"] for z in parts])
    else:
        print("veri üretiliyor...")
        X, Y, A = make_dataset(a.episodes, seed=1000 + a.seed)
    Xv, Yv, _ = make_dataset(400, seed=999_999)
    print(f"eğitim örneği: {len(X)}, doğrulama: {len(Xv)}")

    if a.init:
        p, cfg = M.load(a.init)
    else:
        p, cfg = M.init_params(a.d, a.layers, a.heads, 4 * a.d, seed=a.seed)
    print(f"parametre sayısı: {M.n_params(p):,}  cfg={cfg}")
    opt = AdamW(p, lr=a.lr)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(a.log) or ".", exist_ok=True)
    logf = open(a.log, "a", newline="")
    log = csv.writer(logf)
    log.writerow(["step", "minutes", "lr", "train_loss", "train_acc", "val_tok_acc", "val_first_acc", "val_exact"])

    t0 = time.time()
    budget = a.minutes * 60
    warm = 200
    ema_loss = ema_acc = None
    best = -1
    step = 0
    while step < a.steps:
        el = time.time() - t0
        if el > budget:
            break
        frac = min(1.0, el / budget)
        lr = a.lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        bi = rng.integers(0, len(X), a.batch)
        loss, acc, g = M.loss_and_grads(p, cfg, X[bi].astype(np.int64), Y[bi].astype(np.int64),
                                        A[bi].astype(np.int64) if a.aux_w > 0 else None, a.aux_w)
        gn = math.sqrt(sum(float((v * v).sum()) for v in g.values()))
        if gn > 1.0:
            for k in g:
                g[k] *= 1.0 / gn
        opt.step(p, g, lr)
        ema_loss = loss if ema_loss is None else 0.98 * ema_loss + 0.02 * loss
        ema_acc = acc if ema_acc is None else 0.98 * ema_acc + 0.02 * acc
        step += 1
        if step % 250 == 0:
            va, vf, ve = evaluate_tokens(p, cfg, Xv, Yv)
            m = (time.time() - t0) / 60
            print(f"adım {step:6d} | {m:5.1f} dk | lr {lr:.2e} | kayıp {ema_loss:.3f} | "
                  f"doğruluk {ema_acc:.3f} | val token {va:.3f} | val ilk hamle {vf:.3f} | val tam plan {ve:.3f}",
                  flush=True)
            log.writerow([step, round(m, 2), lr, ema_loss, ema_acc, va, vf, ve])
            logf.flush()
            if vf > best:
                best = vf
                M.save(a.out, p, cfg, {"step": step, "val_first_acc": vf, "val_exact": ve})
    va, vf, ve = evaluate_tokens(p, cfg, Xv, Yv)
    if vf >= best:
        M.save(a.out, p, cfg, {"step": step, "val_first_acc": vf, "val_exact": ve})
    print(f"bitti: {step} adım, son val ilk hamle {vf:.3f}, en iyi {max(best, vf):.3f} -> {a.out}")


if __name__ == "__main__":
    main()
