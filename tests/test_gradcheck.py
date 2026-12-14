"""Elle yazılmış geri yayılımı sayısal türevle karşılaştırır."""
import numpy as np
from labirentgpt import model as M


def test_gradcheck():
    p, cfg = M.init_params(d=16, n_layer=2, n_head=2, d_ff=32, seed=3)
    rng = np.random.default_rng(0)
    for k in p:  # daha büyük ağırlıklar -> daha anlamlı test
        p[k] = (p[k] + rng.standard_normal(p[k].shape).astype(np.float32) * 0.2).astype(np.float64)
    idx = rng.integers(0, len(M.VOCAB), size=(2, M.SEQ_LEN))
    idx[idx == M.STOI["D"]] = 0
    idx[0, 40], idx[1, 100] = M.STOI["D"], M.STOI["D"]  # her örnekte tek bir D
    tgt = np.array([[7, 8, 11, -1], [9, 9, 10, 7]])
    aux = np.full((2, M.MAP_LEN), -1)
    aux[:, rng.choice(M.MAP_LEN, 30, replace=False)] = rng.integers(7, 11, size=(2, 30))
    _, _, g = M.loss_and_grads(p, cfg, idx, tgt, aux)
    eps = 1e-5
    worst = 0.0
    for name in ["tok", "row", "pln", "l0.Wqkv", "l1.Wo", "l0.W1", "l1.b2", "l0.ln1_g", "lnf_b", "Wout", "l0.rel", "l1.rel"]:
        for _ in range(4):
            i = tuple(rng.integers(s) for s in p[name].shape)
            old = p[name][i]
            p[name][i] = old + eps; lp, _, _ = M.loss_and_grads(p, cfg, idx, tgt, aux)
            p[name][i] = old - eps; lm, _, _ = M.loss_and_grads(p, cfg, idx, tgt, aux)
            p[name][i] = old
            num = (lp - lm) / (2 * eps)
            ana = float(g[name][i])
            err = abs(num - ana) / max(1e-6, abs(num) + abs(ana))
            worst = max(worst, err if abs(num) > 1e-7 else 0)
    print("en kötü bağıl hata:", worst)
    assert worst < 2e-3
