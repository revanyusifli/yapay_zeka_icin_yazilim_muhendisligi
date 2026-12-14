"""MazeGPT: sıfırdan, sadece numpy ile yazılmış küçük bir dil modeli (decoder
transformer). İleri ve geri yayılım elle yazıldı; PyTorch/HuggingFace yok.

Girdi metni  : 13x13 = 169 karakterlik ASCII harita + '>' + plan karakterleri
Çıktı metni  : sonraki hamleler, ör. "NNE$" (N/E/S/W hamle, '$' = plan bitti)

Dikkat maskesi "prefix-LM" tipindedir: harita karakterleri birbirini iki yönlü
görür (harita bir bütün olarak okunur), plan karakterleri ise haritayı ve
kendinden önceki plan karakterlerini görür (soldan sağa metin üretimi).
Konum bilgisi 2 boyutludur: satır gömmesi + sütun gömmesi.
"""
from __future__ import annotations

import math

import numpy as np

from .maze import GRID

VOCAB = ["#", " ", "?", ".", "D", "G", ">", "N", "E", "S", "W", "$"]
STOI = {ch: i for i, ch in enumerate(VOCAB)}
MAP_LEN = GRID * GRID          # 169
PLAN_LEN = 4                   # model en fazla 4 hamlelik plan yazar
SEQ_LEN = MAP_LEN + PLAN_LEN   # 173 = harita + '>' + 3 plan karakteri (girdi)
MOVE_IDS = [STOI[c] for c in "NESW"]
END_ID = STOI["$"]
IGNORE = -1


def encode_map(rows: list[str]) -> np.ndarray:
    return np.array([STOI[ch] for row in rows for ch in row], dtype=np.int64)


def make_input(map_ids: np.ndarray, plan: str) -> np.ndarray:
    """Harita + '>' + plan[:3] (eksik kısım '$' ile doldurulur; maske sayesinde etkisiz)."""
    tail = [STOI[">"]] + [STOI[ch] for ch in plan[: PLAN_LEN - 1]]
    tail += [END_ID] * (PLAN_LEN - len(tail))
    return np.concatenate([map_ids, np.array(tail, dtype=np.int64)])


def make_target(plan: str) -> np.ndarray:
    """Hedef: plan + '$', 4'e tamamlanır, '$' sonrası yok sayılır."""
    t = [STOI[ch] for ch in plan] + ([END_ID] if len(plan) < PLAN_LEN else [])
    t = t[:PLAN_LEN]
    t += [IGNORE] * (PLAN_LEN - len(t))
    return np.array(t, dtype=np.int64)


def make_aux(policy: np.ndarray) -> np.ndarray:
    """Yardımcı hedef: her hücre karakterinin konumuna öğretmenin okunu (N/E/S/W) koy."""
    aux = np.full(MAP_LEN, IGNORE, dtype=np.int64)
    h, w = policy.shape
    for r in range(h):
        for c in range(w):
            if policy[r, c] >= 0:
                aux[(2 * r + 1) * GRID + 2 * c + 1] = MOVE_IDS[policy[r, c]]
    return aux


# --------------------------------------------------------------------------
# Parametreler
# --------------------------------------------------------------------------
def init_params(d=64, n_layer=4, n_head=4, d_ff=256, seed=0, plan_pos=True):
    rng = np.random.default_rng(seed)
    V = len(VOCAB)

    def nrm(*shape, std=0.02):
        return (rng.standard_normal(shape) * std).astype(np.float32)

    p = {
        "tok": nrm(V, d), "row": nrm(GRID, d), "col": nrm(GRID, d), "pln": nrm(PLAN_LEN, d),
        "lnf_g": np.ones(d, np.float32), "lnf_b": np.zeros(d, np.float32),
        "Wout": nrm(d, V), "bout": np.zeros(V, np.float32),
    }
    proj_std = 0.02 / math.sqrt(2 * n_layer)
    for l in range(n_layer):
        p[f"l{l}.rel"] = np.zeros((n_head, N_REL), np.float32)
        p[f"l{l}.ln1_g"] = np.ones(d, np.float32)
        p[f"l{l}.ln1_b"] = np.zeros(d, np.float32)
        p[f"l{l}.Wqkv"] = nrm(d, 3 * d)
        p[f"l{l}.bqkv"] = np.zeros(3 * d, np.float32)
        p[f"l{l}.Wo"] = nrm(d, d, std=proj_std)
        p[f"l{l}.bo"] = np.zeros(d, np.float32)
        p[f"l{l}.ln2_g"] = np.ones(d, np.float32)
        p[f"l{l}.ln2_b"] = np.zeros(d, np.float32)
        p[f"l{l}.W1"] = nrm(d, d_ff)
        p[f"l{l}.b1"] = np.zeros(d_ff, np.float32)
        p[f"l{l}.W2"] = nrm(d_ff, d, std=proj_std)
        p[f"l{l}.b2"] = np.zeros(d, np.float32)
    cfg = {"d": d, "n_layer": n_layer, "n_head": n_head, "d_ff": d_ff, "plan_pos": int(plan_pos)}
    return p, cfg


def n_params(p):
    return int(sum(v.size for v in p.values()))


_ROW = np.repeat(np.arange(GRID), GRID)
_COL = np.tile(np.arange(GRID), GRID)
_I = np.arange(SEQ_LEN)
MASK_BIAS = np.where((_I[None, :] < MAP_LEN) | (_I[None, :] <= _I[:, None]), 0.0, -1e9).astype(np.float32)


# 2B göreli konum yanlılığı (Swin-tarzı): harita karakterleri arasındaki dikkat,
# iki karakterin (satır farkı, sütun farkı) ikilisine göre öğrenilen bir sayı alır.
# Böylece "D'nin hemen sağındaki karakter" gibi yerel ilişkiler kolay öğrenilir.
_NOFF = 2 * GRID - 1                       # -12..+12 -> 25
N_REL = _NOFF * _NOFF + 1 + PLAN_LEN       # 625 harita-harita + 1 plan->harita + 4 plan->plan
_REL = np.full((SEQ_LEN, SEQ_LEN), _NOFF * _NOFF + 1, dtype=np.int64)
_REL[:MAP_LEN, :MAP_LEN] = ((_ROW[:, None] - _ROW[None, :] + GRID - 1) * _NOFF
                            + (_COL[:, None] - _COL[None, :] + GRID - 1))
_REL[MAP_LEN:, :MAP_LEN] = _NOFF * _NOFF
for _i in range(PLAN_LEN):
    for _j in range(_i + 1):
        _REL[MAP_LEN + _i, MAP_LEN + _j] = _NOFF * _NOFF + 1 + (_i - _j)


def _positions(p):
    return np.concatenate([p["row"][_ROW] + p["col"][_COL], p["pln"]], axis=0)  # (T, d)


# "Konumlu plan harfleri": her plan harfi, drone'un o harfi yazarken bulunacağı
# hücrenin 2B konumunu taşır ('>' = D'nin hücresi, sonraki harfler = önceki
# hamleler uygulandıktan sonraki hücre). Böylece "şu anki hücremin doğusundaki
# karakter" gibi bilgiler sabit bir göreli konumdan okunabilir.
_MDR = np.zeros(len(VOCAB), dtype=np.int64)
_MDC = np.zeros(len(VOCAB), dtype=np.int64)
_MDR[STOI["N"]], _MDR[STOI["S"]], _MDC[STOI["E"]], _MDC[STOI["W"]] = -2, 2, 2, -2
_D_ID = STOI["D"]


def _plan_geometry(idx):
    B, T = idx.shape
    P = T - MAP_LEN
    dpos = (idx[:, :MAP_LEN] == _D_ID).argmax(1)
    r, c = _ROW[dpos].copy(), _COL[dpos].copy()
    rows = np.zeros((B, P), dtype=np.int64)
    cols = np.zeros((B, P), dtype=np.int64)
    for i in range(P):
        if i > 0:
            tok = idx[:, MAP_LEN + i]
            r = np.clip(r + _MDR[tok], 1, GRID - 2)
            c = np.clip(c + _MDC[tok], 1, GRID - 2)
        rows[:, i], cols[:, i] = r, c
    relp = ((rows[:, :, None] - _ROW[None, None, :] + GRID - 1) * _NOFF
            + (cols[:, :, None] - _COL[None, None, :] + GRID - 1))  # (B,P,MAP_LEN)
    return rows, cols, relp


# --------------------------------------------------------------------------
# Katmanlar (ileri + geri)
# --------------------------------------------------------------------------
def _ln_fwd(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xh = xc * rstd
    return xh * g + b, (xh, rstd, g)


def _ln_bwd(dy, cache):
    xh, rstd, g = cache
    dg = (dy * xh).reshape(-1, xh.shape[-1]).sum(0)
    db = dy.reshape(-1, xh.shape[-1]).sum(0)
    dxh = dy * g
    n = xh.shape[-1]
    dx = rstd / n * (n * dxh - dxh.sum(-1, keepdims=True) - xh * (dxh * xh).sum(-1, keepdims=True))
    return dx, dg, db


def _relu_fwd(u):
    m = u > 0
    return u * m, m


def _relu_bwd(dg, u, m):
    return dg * m


def forward(p, cfg, idx, need_cache=False, out_pos=None):
    """idx: (B, T) token id. Dönüş: logits (B, k, V) — sadece plan konumları için.
    out_pos: logit hesaplanacak konumlar (varsayılan: son 4 konum, yani '>' ve 3 plan karakteri)."""
    B, T = idx.shape
    d, H = cfg["d"], cfg["n_head"]
    hd = d // H
    scale = 1.0 / math.sqrt(hd)
    x = p["tok"][idx] + _positions(p)[None, :T]
    geo = None
    if cfg.get("plan_pos"):
        geo = _plan_geometry(idx)
        x[:, MAP_LEN:] += p["row"][geo[0]] + p["col"][geo[1]]
    caches = []
    for l in range(cfg["n_layer"]):
        pre = f"l{l}."
        h, c_ln1 = _ln_fwd(x, p[pre + "ln1_g"], p[pre + "ln1_b"])
        qkv = h.reshape(B * T, d) @ p[pre + "Wqkv"] + p[pre + "bqkv"]
        qkv = qkv.reshape(B, T, 3, H, hd).transpose(2, 0, 3, 1, 4)  # (3,B,H,T,hd)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(0, 1, 3, 2)) * scale + MASK_BIAS[:T, :T] + p[pre + "rel"][:, _REL[:T, :T]]
        if geo is not None:
            rel = p[pre + "rel"]
            att[:, :, MAP_LEN:, :MAP_LEN] += (rel[:, geo[2]].transpose(1, 0, 2, 3)
                                              - rel[:, _NOFF * _NOFF][None, :, None, None])
        att -= att.max(-1, keepdims=True)
        pr = np.exp(att)
        pr /= pr.sum(-1, keepdims=True)
        o = pr @ v                                            # (B,H,T,hd)
        om = o.transpose(0, 2, 1, 3).reshape(B * T, d)
        a = om @ p[pre + "Wo"] + p[pre + "bo"]
        x = x + a.reshape(B, T, d)
        h2, c_ln2 = _ln_fwd(x, p[pre + "ln2_g"], p[pre + "ln2_b"])
        u = h2.reshape(B * T, d) @ p[pre + "W1"] + p[pre + "b1"]
        gl, tt = _relu_fwd(u)
        m = gl @ p[pre + "W2"] + p[pre + "b2"]
        x = x + m.reshape(B, T, d)
        if need_cache:
            caches.append((h, c_ln1, q, k, v, pr, om, h2, c_ln2, u, gl, tt))
    if out_pos is None:
        out_pos = np.arange(T - PLAN_LEN, T)
    xo = x[:, out_pos]
    hf, c_lnf = _ln_fwd(xo, p["lnf_g"], p["lnf_b"])
    logits = hf @ p["Wout"] + p["bout"]
    if need_cache:
        return logits, (idx, caches, xo, hf, c_lnf, out_pos, geo)
    return logits


def _ce(logits, targets):
    """Ortalama çapraz entropi, doğruluk ve logit gradyanı (IGNORE hedefleri atlanır)."""
    z = logits - logits.max(-1, keepdims=True)
    ez = np.exp(z)
    probs = ez / ez.sum(-1, keepdims=True)
    valid = targets != IGNORE
    n_valid = max(int(valid.sum()), 1)
    tsafe = np.where(valid, targets, 0)
    logp = np.log(np.take_along_axis(probs, tsafe[..., None], -1)[..., 0] + 1e-12)
    loss = float(-(logp * valid).sum() / n_valid)
    acc = float(((logits.argmax(-1) == targets) & valid).sum() / n_valid)
    dlog = probs
    np.put_along_axis(dlog, tsafe[..., None], np.take_along_axis(dlog, tsafe[..., None], -1) - 1, -1)
    dlog *= (valid[..., None] / n_valid)
    return loss, acc, dlog.astype(np.float32)


def loss_and_grads(p, cfg, idx, targets, aux=None, aux_w=0.5):
    """Çapraz entropi kaybı + tüm parametre gradyanları (elle türetilmiş).

    targets: (B,4) plan harfleri. aux: (B,169) harita hücrelerine yazılacak oklar (isteğe bağlı)."""
    B, T = idx.shape
    if aux is None:
        logits, cache = forward(p, cfg, idx, need_cache=True)
        loss, acc, dlog = _ce(logits, targets)
    else:
        logits, cache = forward(p, cfg, idx, need_cache=True, out_pos=np.arange(T))
        loss, acc, dlog_p = _ce(logits[:, T - PLAN_LEN:], targets)
        aux_loss, _, dlog_a = _ce(logits[:, :MAP_LEN], aux)
        loss = loss + aux_w * aux_loss
        dlog = np.zeros_like(logits, dtype=np.float32)
        dlog[:, T - PLAN_LEN:] = dlog_p
        dlog[:, :MAP_LEN] = aux_w * dlog_a
    idx, caches, xo, hf, c_lnf, out_pos, geo = cache
    d, H = cfg["d"], cfg["n_head"]
    hd = d // H
    scale = 1.0 / math.sqrt(hd)

    g = {}
    g["Wout"] = hf.reshape(-1, d).T @ dlog.reshape(-1, dlog.shape[-1])
    g["bout"] = dlog.reshape(-1, dlog.shape[-1]).sum(0)
    dhf = dlog @ p["Wout"].T
    dxo, g["lnf_g"], g["lnf_b"] = _ln_bwd(dhf, c_lnf)
    dx = np.zeros((B, T, d), np.float32)
    dx[:, out_pos] = dxo

    for l in reversed(range(cfg["n_layer"])):
        pre = f"l{l}."
        (h, c_ln1, q, k, v, pr, om, h2, c_ln2, u, gl, tt) = caches[l]
        # MLP
        dm = dx.reshape(B * T, d)
        g[pre + "W2"] = gl.T @ dm
        g[pre + "b2"] = dm.sum(0)
        dgl = dm @ p[pre + "W2"].T
        du = _relu_bwd(dgl, u, tt)
        g[pre + "W1"] = h2.reshape(B * T, d).T @ du
        g[pre + "b1"] = du.sum(0)
        dh2 = (du @ p[pre + "W1"].T).reshape(B, T, d)
        dxl, g[pre + "ln2_g"], g[pre + "ln2_b"] = _ln_bwd(dh2, c_ln2)
        dx = dx + dxl
        # Dikkat
        da = dx.reshape(B * T, d)
        g[pre + "Wo"] = om.T @ da
        g[pre + "bo"] = da.sum(0)
        dom = (da @ p[pre + "Wo"].T).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        dpr = dom @ v.transpose(0, 1, 3, 2)
        dv = pr.transpose(0, 1, 3, 2) @ dom
        dlogit = pr * (dpr - (dpr * pr).sum(-1, keepdims=True))
        db = dlogit.sum(0)  # (H,T,T)
        relf = _REL[:T, :T].ravel()
        grel = np.stack([np.bincount(relf, weights=db[hh].ravel(), minlength=N_REL) for hh in range(H)])
        if geo is not None:
            blk = dlogit[:, :, MAP_LEN:, :MAP_LEN]
            grel[:, _NOFF * _NOFF] -= blk.sum((0, 2, 3))
            rp = geo[2].ravel()
            for hh in range(H):
                grel[hh] += np.bincount(rp, weights=blk[:, hh].ravel(), minlength=N_REL)
        g[pre + "rel"] = grel.astype(np.float32)
        ds = dlogit * scale
        dq = ds @ k
        dk = ds.transpose(0, 1, 3, 2) @ q
        dqkv = np.stack([dq, dk, dv]).transpose(1, 3, 0, 2, 4).reshape(B * T, 3 * d)
        g[pre + "Wqkv"] = h.reshape(B * T, d).T @ dqkv
        g[pre + "bqkv"] = dqkv.sum(0)
        dh = (dqkv @ p[pre + "Wqkv"].T).reshape(B, T, d)
        dxl, g[pre + "ln1_g"], g[pre + "ln1_b"] = _ln_bwd(dh, c_ln1)
        dx = dx + dxl

    # Gömmeler
    g["tok"] = np.zeros_like(p["tok"])
    np.add.at(g["tok"], idx.reshape(-1), dx.reshape(-1, d))
    dpos = dx.sum(0)  # (T, d)
    g["row"] = np.zeros_like(p["row"])
    g["col"] = np.zeros_like(p["col"])
    np.add.at(g["row"], _ROW, dpos[:MAP_LEN])
    np.add.at(g["col"], _COL, dpos[:MAP_LEN])
    g["pln"] = dpos[MAP_LEN:T].copy()
    if geo is not None:
        dpl = dx[:, MAP_LEN:].reshape(-1, d)
        np.add.at(g["row"], geo[0].ravel(), dpl)
        np.add.at(g["col"], geo[1].ravel(), dpl)
    g = {k_: v_.astype(np.float32) for k_, v_ in g.items()}
    return loss, acc, g


# --------------------------------------------------------------------------
# Kayıt / yükleme
# --------------------------------------------------------------------------
def save(path, p, cfg, meta=None):
    extra = {f"cfg.{k}": np.array(v) for k, v in cfg.items()}
    if meta:
        extra.update({f"meta.{k}": np.array(v) for k, v in meta.items()})
    np.savez_compressed(path, **p, **extra)


def load(path):
    z = np.load(path)
    cfg = {k[4:]: int(z[k]) for k in z.files if k.startswith("cfg.")}
    p = {k: z[k].astype(np.float32) for k in z.files if not k.startswith(("cfg.", "meta."))}
    return p, cfg
