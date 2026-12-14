"""Pilot: dil modelini drone'un "beyni" olarak kullanan döngü.

    sensörler -> harita belleği -> ASCII metin -> MazeGPT plan yazar -> hamleleri uygula -> ...

Aynı sınıf hem 2B simülasyonda (evaluate.py) hem Webots kontrolcüsünde çalışır.
Yol bulma kararlarının tamamını model verir; kod sadece
  * modelin duvara çarpacak bir harf yazmasını engeller (kısıtlı çözümleme),
  * plan bitince ya da yeni görülen bir duvar planı bozunca yeniden plan ister.
"""
from __future__ import annotations

import time

import numpy as np

from . import model as M
from .maze import DC, DIRS, DR, SENSOR_REACH, WALL, Knowledge, optimistic_dist, render_ascii


class MazeGPTPlanner:
    def __init__(self, ckpt_path: str):
        self.p, self.cfg = M.load(ckpt_path)

    def plan(self, know: Knowledge, pos, goal, temperature: float = 0.0, rng=None, visit_penalty: float = 0.0):
        """Modelden en fazla 4 hamlelik plan metni üretir.

        Dönüş: (plan, info). info: ASCII harita, her adımdaki olasılıklar,
        maskeleme gerekip gerekmediği, süre."""
        t0 = time.perf_counter()
        rows = render_ascii(know, pos, goal)
        map_ids = M.encode_map(rows)
        plan = ""
        steps = []
        r, c = pos
        for i in range(M.PLAN_LEN):
            if (r, c) == tuple(goal):
                plan += "$"
                break
            x = M.make_input(map_ids, plan)[None]
            logits = M.forward(self.p, self.cfg, x, out_pos=np.array([M.MAP_LEN + i]))[0, 0]
            raw_best = M.VOCAB[int(logits.argmax())]
            allowed = np.full(len(M.VOCAB), False)
            for d in range(4):
                nr, nc = r + DR[d], c + DC[d]
                if know.known[r, c, d] != WALL and 0 <= nr < know.h and 0 <= nc < know.w:
                    allowed[M.MOVE_IDS[d]] = True
            if i == 0 and visit_penalty > 0:
                # döngü kırıcı: modelin tercihlerini, çok gidilmiş komşu hücreler aleyhine kaydır
                logits = logits.copy()
                for d in range(4):
                    nr, nc = r + DR[d], c + DC[d]
                    if allowed[M.MOVE_IDS[d]]:
                        logits[M.MOVE_IDS[d]] -= visit_penalty * know.visits[nr, nc]
            z = np.where(allowed, logits, -1e9)
            z = z - z.max()
            pr = np.exp(z)
            pr /= pr.sum()
            if not allowed.any():
                break  # bu hücreden çıkış yok (sadece hatalı sensör verisinde olur)
            if temperature > 0 and rng is not None:
                q = np.where(allowed, np.exp((logits - logits[allowed].max()) / temperature), 0)
                tok = int(rng.choice(len(q), p=q / q.sum()))
            else:
                tok = int(pr.argmax())
            ch = M.VOCAB[tok]
            steps.append({"probs": {k: round(float(pr[M.STOI[k]]), 3) for k in "NESW"},
                          "raw": raw_best, "chosen": ch, "masked": raw_best != ch})
            plan += ch
            d = DIRS.index(ch)
            r, c = r + DR[d], c + DC[d]
        info = {"ascii": rows, "steps": steps, "ms": (time.perf_counter() - t0) * 1000}
        return plan.rstrip("$"), info


# Navigator durumları (next_move None döndürdüğünde nav.status bunlardan biridir)
FLYING = "ucuyor"
AT_GOAL = "hedefte"
BLOCKED = "sikisti"        # bulunulan hücrenin 4 tarafı da duvar görünüyor (sensör hatası)
UNREACHABLE = "ulasilamaz"  # bilinen duvarlara göre hedefe hiçbir yol yok
GAVE_UP = "vazgecti"        # hamle sınırı aşıldı


class Navigator:
    """Harita belleği + plan kuyruğu. Hücre-hücre çalışır.

    commit: modelin yazdığı plandan kaç hamle uygulandıktan sonra yeniden
    plan istenir (1 = her adımda; 4 = planın tamamı).
    max_moves: bir hedef için en fazla hamle (varsayılan 6 * hücre sayısı)."""

    def __init__(self, planner, h, w, goal, commit: int = 2, known_maze=None,
                 loop_visits: int = 3, seed: int = 0, max_moves=None):
        self.planner = planner
        self.know = Knowledge(h, w)
        if known_maze is not None:
            self.know.reveal_all(known_maze)
        self.goal = tuple(goal)
        self.commit = commit
        self.loop_visits = loop_visits
        self.max_moves = max_moves if max_moves is not None else 6 * h * w
        self.rng = np.random.default_rng(seed)
        self.queue: list[int] = []
        self.pos = None
        self.expected = None   # son hamleden sonra olmamız gereken hücre
        self.status = FLYING
        self.n_moves = 0
        self.n_plans = 0
        self.n_masked = 0
        self.n_displaced = 0
        self.last_info = None
        self.last_plan = ""

    # --- hedef ---
    def set_goal(self, goal):
        """Yeni hedef: plan silinir, hamle sayacı sıfırlanır."""
        self.goal = tuple(goal)
        self.queue = []
        self.n_moves = 0
        self.status = FLYING
        # Öğrenilen duvarlar korunur ama eski görevin izi ('.') silinir: model eğitimde
        # hep "bu görevde gidilen yerler" izini gördü; eski iz onu döngüye sokuyordu.
        self.know.visits[:] = 0
        if self.pos is not None:
            self.know.visits[self.pos] = 1

    # --- algı ---
    def observe(self, pos, rays):
        """pos: bulunulan hücre (konum ölçümünden); rays: 4 yön için (n_open, hit_wall) ya da None.

        pos beklenen hücre değilse (drone elle taşındı / rüzgâr / kayma) eski plan
        geçersizdir ve silinir."""
        pos = tuple(pos)
        if self.expected is not None and pos != self.expected:
            self.n_displaced += 1
            self.queue = []
        if pos != self.pos:
            self.know.visits[pos] += 1
        self.pos = pos
        self.expected = pos
        for d, ray in enumerate(rays):
            if ray is not None:          # None = bu yön bu sefer güvenilir ölçülemedi
                self.know.apply_ray(self.pos, d, *ray)

    def forget_cell(self, cell=None):
        self.know.forget_cell(cell if cell is not None else self.pos)
        self.queue = []

    # --- karar ---
    def _plan_still_valid(self):
        r, c = self.pos
        for d in self.queue:
            if self.know.known[r, c, d] == WALL:
                return False
            r, c = r + DR[d], c + DC[d]
        return True

    def next_move(self):
        """Sonraki hamle (0..3). Hamle yoksa None döner ve nedeni self.status'tadır."""
        if self.pos == self.goal:
            self.status = AT_GOAL
            return None
        r, c = self.pos
        if all(self.know.known[r, c, d] == WALL for d in range(4)):
            self.status = BLOCKED
            return None
        if self.n_moves >= self.max_moves:
            self.status = GAVE_UP
            return None
        if not self.queue or not self._plan_still_valid():
            if optimistic_dist(self.know, self.goal)[self.pos] >= 10 ** 6:
                self.status = UNREACHABLE
                return None
            stuck = self.know.visits[self.pos] >= self.loop_visits
            # aynı yere çok döndüyse: modelden örnekle, çok gidilen yönleri cezalandır, tek hamle uygula
            plan, info = self.planner.plan(self.know, self.pos, self.goal, temperature=1.0 if stuck else 0.0,
                                           rng=self.rng, visit_penalty=1.5 if stuck else 0.0)
            self.n_plans += 1
            self.n_masked += sum(s["masked"] for s in info["steps"])
            self.last_info, self.last_plan = info, plan
            self.queue = [DIRS.index(ch) for ch in plan[: 1 if stuck else self.commit] if ch in DIRS]
            if not self.queue:  # olmamalı; yine de çökme yerine "sıkıştı" de
                self.status = BLOCKED
                return None
        d = self.queue.pop(0)
        self.n_moves += 1
        self.status = FLYING
        self.expected = (self.pos[0] + DR[d], self.pos[1] + DC[d])
        return d


# --------------------------------------------------------------------------
# Webots: mesafe sensörü okumasını (n_open, hit_wall) bilgisine çevirme
# --------------------------------------------------------------------------
def distance_to_ray(dist_from_center: float, cell: float, wall_t: float, max_range: float,
                    reach: int = SENSOR_REACH):
    """Hücre merkezinden ölçülen duvar mesafesini 'kaç açık geçit + duvar var mı'
    bilgisine çevirir. k geçit sonraki duvarın yüzü (k+0.5)*cell - wall_t/2 uzaklıktadır."""
    if dist_from_center >= max_range * 0.98:
        return reach, False
    k = int(round((dist_from_center + wall_t / 2) / cell - 0.5))
    k = max(0, k)
    if k >= reach:
        return reach, False
    return k, True
