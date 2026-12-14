"""Labirent çekirdeği: üretim, drone'un bildiği (kısmi) harita, sensör modeli,
ASCII çizim ve eğitim etiketlerini üreten "iyimser" uzman planlayıcı.

Koordinatlar: hücre (r, c); r=0 en kuzey satır, c=0 en batı sütun.
Yönler: 0=N (kuzey), 1=E (doğu), 2=S (güney), 3=W (batı).

Bu dosya hem 2B simülasyonda (eğitim / değerlendirme) hem de Webots
kontrolcüsünde aynen kullanılır. Böylece modelin eğitimde gördüğü harita ile
uçuşta gördüğü harita birebir aynı kurallarla oluşur.
"""
from __future__ import annotations

from collections import deque

import numpy as np

DIRS = "NESW"
DR = (-1, 0, 1, 0)  # satır değişimi
DC = (0, 1, 0, -1)  # sütun değişimi
OPP = (2, 3, 0, 1)  # ters yön

MAX_CELLS = 6                 # modelin gördüğü en büyük labirent: 6x6 hücre
GRID = 2 * MAX_CELLS + 1      # ASCII ızgara boyutu: 13x13 karakter
SENSOR_REACH = 3              # bir lazer ışını en fazla 3 kenar (geçit/duvar) görür

UNKNOWN, WALL, OPEN = -1, 0, 1
WALL_CONF_MAX = 3


# --------------------------------------------------------------------------
# Labirent üretimi
# --------------------------------------------------------------------------
class Maze:
    """Gerçek labirent. open_[r, c, d] = (r,c) hücresinden d yönüne geçilebilir mi."""

    def __init__(self, h: int, w: int, open_: np.ndarray):
        self.h, self.w = h, w
        self.open_ = open_

    def neighbors(self, cell):
        r, c = cell
        for d in range(4):
            if self.open_[r, c, d]:
                yield d, (r + DR[d], c + DC[d])

    def to_dict(self):
        return {"h": self.h, "w": self.w, "open": self.open_.astype(int).tolist()}

    @staticmethod
    def from_dict(d):
        return Maze(d["h"], d["w"], np.array(d["open"], dtype=bool))


def _carve(open_, r, c, d):
    open_[r, c, d] = True
    open_[r + DR[d], c + DC[d], OPP[d]] = True


def generate_maze(h: int, w: int, rng: np.random.Generator, loop_frac: float = 0.0) -> Maze:
    """Rastgele derinlik öncelikli 'oyma' ile mükemmel labirent, ardından
    loop_frac oranında iç duvarı kaldırarak döngüler (birden fazla yol) ekler."""
    open_ = np.zeros((h, w, 4), dtype=bool)
    seen = np.zeros((h, w), dtype=bool)
    start = (int(rng.integers(h)), int(rng.integers(w)))
    stack = [start]
    seen[start] = True
    while stack:
        r, c = stack[-1]
        opts = [d for d in range(4)
                if 0 <= r + DR[d] < h and 0 <= c + DC[d] < w and not seen[r + DR[d], c + DC[d]]]
        if not opts:
            stack.pop()
            continue
        d = opts[int(rng.integers(len(opts)))]
        _carve(open_, r, c, d)
        nr, nc = r + DR[d], c + DC[d]
        seen[nr, nc] = True
        stack.append((nr, nc))

    if loop_frac > 0:
        walls = [(r, c, d) for r in range(h) for c in range(w) for d in (1, 2)
                 if 0 <= r + DR[d] < h and 0 <= c + DC[d] < w and not open_[r, c, d]]
        k = int(round(loop_frac * len(walls)))
        for i in rng.permutation(len(walls))[:k]:
            _carve(open_, *walls[i])
    return Maze(h, w, open_)


# --------------------------------------------------------------------------
# Drone'un bilgisi (kısmi harita)
# --------------------------------------------------------------------------
class Knowledge:
    """Drone'un labirent hakkında bildikleri.

    known[r, c, d] = UNKNOWN / WALL / OPEN. Dış sınır baştan bilinir (labirentin
    boyutunu biliyoruz), içerisi uçtukça sensörlerle keşfedilir."""

    def __init__(self, h: int, w: int):
        self.h, self.w = h, w
        self.known = np.full((h, w, 4), UNKNOWN, dtype=np.int8)
        self.known[0, :, 0] = WALL
        self.known[h - 1, :, 2] = WALL
        self.known[:, 0, 3] = WALL
        self.known[:, w - 1, 1] = WALL
        self.visits = np.zeros((h, w), dtype=np.int32)
        self.conf = np.zeros((h, w, 4), dtype=np.int8)  # duvar güveni (0..WALL_CONF_MAX)

    def set_edge(self, cell, d, state, conf=None):
        r, c = cell
        if conf is None:
            conf = 1 if state == WALL else 0
        self.known[r, c, d] = state
        self.conf[r, c, d] = conf
        nr, nc = r + DR[d], c + DC[d]
        if 0 <= nr < self.h and 0 <= nc < self.w:
            self.known[nr, nc, OPP[d]] = state
            self.conf[nr, nc, OPP[d]] = conf

    def _see_wall(self, cell, d):
        """'Duvar' ölçümü hemen kabul edilir; tekrarlandıkça güven artar."""
        r, c = cell
        self.set_edge(cell, d, WALL, min(int(self.conf[r, c, d]) + 1, WALL_CONF_MAX))

    def _see_open(self, cell, d) -> bool:
        """'Açık' ölçümü. Bilinen bir duvar ancak güveni sıfıra inince silinir, yani
        birkaç kez görülmüş duvar tek bir hatalı okumayla kaybolmaz."""
        r, c = cell
        if self.known[r, c, d] == WALL and self.conf[r, c, d] > 1:
            self.set_edge(cell, d, WALL, int(self.conf[r, c, d]) - 1)
            return False
        self.set_edge(cell, d, OPEN)
        return True

    def apply_ray(self, cell, d, n_open: int, hit_wall: bool):
        """Tek bir sensör ışınının sonucunu haritaya işler.
        n_open: duvara kadar arka arkaya kaç açık geçit var,
        hit_wall: menzil içinde duvar görüldü mü.

        Yanlışlıkla 'duvar' diye işlenmiş bir geçit sonraki ölçümlerle düzelir; tekrar
        tekrar görülmüş bir duvar ise tek bir 'açık' okumasıyla silinmez.
        Dış sınır her zaman duvar kalır."""
        r, c = cell
        for _ in range(n_open):
            if not (0 <= r < self.h and 0 <= c < self.w):
                return
            nr, nc = r + DR[d], c + DC[d]
            if not (0 <= nr < self.h and 0 <= nc < self.w):
                return  # dış sınır: açılamaz
            if not self._see_open((r, c), d):
                return  # duvar hâlâ geçerli: arkasını yorumlama
            r, c = nr, nc
        if hit_wall and 0 <= r < self.h and 0 <= c < self.w:
            self._see_wall((r, c), d)

    def forget_cell(self, cell):
        """Bir hücrenin iç kenarlarını 'bilinmiyor' yap (şüpheli sensör verisini sil)."""
        r, c = cell
        for d in range(4):
            nr, nc = r + DR[d], c + DC[d]
            if 0 <= nr < self.h and 0 <= nc < self.w:
                self.set_edge(cell, d, UNKNOWN)

    def reveal_all(self, maze: Maze):
        self.known[:] = np.where(maze.open_, OPEN, WALL)
        self.conf[:] = np.where(maze.open_, 0, WALL_CONF_MAX)

    def copy(self):
        k = Knowledge(self.h, self.w)
        k.known = self.known.copy()
        k.visits = self.visits.copy()
        k.conf = self.conf.copy()
        return k


def simulate_ray(maze: Maze, cell, d, reach: int = SENSOR_REACH):
    """2B simülasyondaki lazer: (n_open, hit_wall). Webots'taki gerçek mesafe
    sensörü de aynı (n_open, hit_wall) ikilisine çevrilir (bkz. pilot.py)."""
    r, c = cell
    n = 0
    while n < reach:
        if not maze.open_[r, c, d]:
            return n, True
        r, c = r + DR[d], c + DC[d]
        n += 1
    return n, False


def sense(maze: Maze, know: Knowledge, cell, reach: int = SENSOR_REACH):
    for d in range(4):
        n, hit = simulate_ray(maze, cell, d, reach)
        know.apply_ray(cell, d, n, hit)


# --------------------------------------------------------------------------
# Uzman (öğretmen) planlayıcı: iyimser BFS
# --------------------------------------------------------------------------
def optimistic_dist(know: Knowledge, goal) -> np.ndarray:
    """Hedefe olan mesafe alanı. Bilinmeyen geçitler 'açık' varsayılır
    (serbest-alan varsayımı). Ulaşılamayan hücreler = büyük sayı."""
    h, w = know.h, know.w
    INF = 10 ** 6
    dist = np.full((h, w), INF, dtype=np.int64)
    dist[goal] = 0
    q = deque([goal])
    while q:
        r, c = q.popleft()
        for d in range(4):
            if know.known[r, c, d] == WALL:
                continue
            nr, nc = r + DR[d], c + DC[d]
            if 0 <= nr < h and 0 <= nc < w and dist[nr, nc] == INF:
                dist[nr, nc] = dist[r, c] + 1
                q.append((nr, nc))
    return dist


def expert_plan(know: Knowledge, pos, goal, k: int = 4, dist=None) -> str:
    """Hedefe giden iyimser en kısa yolun ilk k hamlesi, ör. 'NNE' veya 'ES'.
    Eşitlikte sabit öncelik N > E > S > W kullanılır (öğrenilebilir, tutarlı etiket)."""
    if dist is None:
        dist = optimistic_dist(know, goal)
    plan = []
    r, c = pos
    while len(plan) < k and (r, c) != tuple(goal):
        best = None
        for d in range(4):
            if know.known[r, c, d] == WALL:
                continue
            nr, nc = r + DR[d], c + DC[d]
            if 0 <= nr < know.h and 0 <= nc < know.w and dist[nr, nc] == dist[r, c] - 1:
                best = d
                break
        if best is None:
            break
        plan.append(DIRS[best])
        r, c = r + DR[best], c + DC[best]
    return "".join(plan)


def policy_field(know: Knowledge, goal, dist=None) -> np.ndarray:
    """Her hücre için öğretmenin ilk hamlesi (0..3), hedef/ulaşılamaz = -1.
    Yardımcı eğitim hedefi: model haritadaki her hücreye bir 'ok' yazmayı öğrenir."""
    if dist is None:
        dist = optimistic_dist(know, goal)
    out = np.full((know.h, know.w), -1, dtype=np.int8)
    for r in range(know.h):
        for c in range(know.w):
            if dist[r, c] <= 0 or dist[r, c] >= 10 ** 6:
                continue
            for d in range(4):
                if know.known[r, c, d] == WALL:
                    continue
                nr, nc = r + DR[d], c + DC[d]
                if 0 <= nr < know.h and 0 <= nc < know.w and dist[nr, nc] == dist[r, c] - 1:
                    out[r, c] = d
                    break
    return out


def true_shortest(maze: Maze, start, goal) -> int:
    know = Knowledge(maze.h, maze.w)
    know.reveal_all(maze)
    return int(optimistic_dist(know, goal)[start])


# --------------------------------------------------------------------------
# ASCII harita: modelin "okuduğu" metin
# --------------------------------------------------------------------------
def render_ascii(know: Knowledge, pos, goal, visited=None) -> list[str]:
    """GRID x GRID karakterlik ASCII harita (küçük labirentler '#' ile doldurulur).

      #  duvar / köşe / labirent dışı       ?  henüz bilinmeyen geçit
      (boşluk) açık geçit / gidilmemiş hücre  .  daha önce gidilen hücre
      D  drone                              G  hedef
    """
    g = [["#"] * GRID for _ in range(GRID)]
    vis = know.visits if visited is None else visited
    for r in range(know.h):
        for c in range(know.w):
            ch = "." if vis[r, c] > 0 else " "
            if (r, c) == tuple(goal):
                ch = "G"
            if (r, c) == tuple(pos):
                ch = "D"
            g[2 * r + 1][2 * c + 1] = ch
            for d, (er, ec) in ((1, (2 * r + 1, 2 * c + 2)), (2, (2 * r + 2, 2 * c + 1))):
                s = know.known[r, c, d]
                if (d == 1 and c == know.w - 1) or (d == 2 and r == know.h - 1):
                    continue  # dış sınır zaten '#'
                g[er][ec] = "#" if s == WALL else (" " if s == OPEN else "?")
    return ["".join(row) for row in g]


def ascii_true_maze(maze: Maze, pos=None, goal=None) -> list[str]:
    k = Knowledge(maze.h, maze.w)
    k.reveal_all(maze)
    return render_ascii(k, pos if pos is not None else (-1, -1), goal if goal is not None else (-1, -1),
                        visited=np.zeros((maze.h, maze.w), dtype=np.int32))
