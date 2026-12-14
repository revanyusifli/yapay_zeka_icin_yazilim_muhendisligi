"""LabirentGPT - Webots Mavic 2 Pro kontrolcüsü.

Akış (her hücrede):
  1) hücre merkezinde dur, 4 lazer mesafe sensörünü oku
  2) okumaları haritaya işle  (labirentgpt.pilot.Navigator)
  3) MazeGPT ASCII haritayı okuyup birkaç hamlelik plan yazar
  4) planın sıradaki hamlesi -> komşu hücrenin merkezine uç
Hedef (yeşil disk) ve drone Webots içinde fareyle her yere taşınabilir:
  * hedef taşınırsa (uçarken ya da hedefe vardıktan sonra) yeniden plan yapar,
  * drone elle taşınırsa GPS'ten yeni hücresini bulur, önce o hücrenin merkezine
    gider, sonra yeniden plan yapar,
  * sensör dört tarafı da duvar görürse tekrar ölçer; düzelmezse o hücrenin
    duvar bilgisini silip devam eder,
  * hamle sınırı (--max-moves) aşılırsa ya da bilinen duvarlara göre hedefe yol
    kalmazsa durur, olduğu yere alçalır ve yeni hedef bekler.

Gerekenler: Webots R2023b+ (Python 3.9+), numpy.
"""
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

from controller import Supervisor  # noqa: E402

from labirentgpt.maze import DIRS, DR, DC, Maze  # noqa: E402
from labirentgpt.pilot import (AT_GOAL, BLOCKED, GAVE_UP, UNREACHABLE,  # noqa: E402
                               MazeGPTPlanner, Navigator, distance_to_ray)

# ---- Mavic 2 Pro sabitleri (Webots'un kendi mavic2pro örneğinden) ----
K_VERTICAL_THRUST = 68.5
K_VERTICAL_OFFSET = 0.6
K_VERTICAL_P = 3.0
K_VERTICAL_I = 0.4   # (eklendi) irtifa integrali: uçarken itki eksiğini zamanla telafi eder
I_LIMIT = 4.0        # integral sınırı (itki birimi)
K_ROLL_P = 50.0
K_PITCH_P = 30.0
G = 9.81

# ---- konum denetleyici kazançları (gerekirse buradan ayarlayın) ----
ALTITUDE = 1.0     # uçuş yüksekliği (m), duvarlar 2.0 m
KP_POS = 1.0       # konum hatası -> istenen hız (1/s)
V_MAX = 0.35       # en yüksek yatay hız (m/s)
KV = 1.6           # hız hatası -> istenen ivme (1/s)
A_MAX = 0.6        # en yüksek yatay ivme (m/s^2)
PITCH_DIST_MAX = 1.5  # Webots örneğinin klavye değerlerine yakın (yunuslama ±2, yuvarlanma ±1)
ROLL_DIST_MAX = 1.0
ALT_PRIORITY = 0.35   # hedef irtifanın bu kadar altına düşerse yatay hareketi durdur, önce yüksel
K_YAW = 0.3        # burnu doğuya (+x) tutar. Webots örneğindeki değere yakın, düşük tutuldu
K_YAW_D = 0.5      # yaw hız sönümü (jiroskop). Gerçek drone'da yaw neredeyse kendiliğinden sönmez
YAW_TOL = 0.2      # sensör, en yakın ana yönden bu kadar (rad, ~11°) sapmışsa o ölçüm atılır
TILT_TOL = 0.15    # ölçüm anında izin verilen en büyük eğim (rad, ~9°)
CRASH_TILT = 1.0   # bundan büyük roll/pitch (rad) = devrildi
MAX_FLIGHT_FAILS = 3  # art arda bu kadar uçuş hedefe varamazsa dur
ARRIVE_POS = 0.12  # hücre merkezine "vardı" toleransı (m)
ARRIVE_VEL = 0.12  # (m/s)
SETTLE_TIME = 0.4  # sensör okumadan önce bekleme (s)
JUMP_DIST = 0.25   # bir kontrol adımında bundan fazla yer değiştirme = elle taşındı (m)
BLOCKED_RETRIES = 3  # 4 duvar görülürse kaç kez yeniden ölçülsün


FLIGHT_FAIL = "ucus_sorunu"   # art arda başarısız uçuşlar


class Crashed(Exception):
    """Drone düştü/devrildi: plan yapmaya devam etmenin anlamı yok."""


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def parse_args(argv):
    a = {"rows": 6, "cols": 6, "cell": 1.5, "wall-t": 0.1, "sensor-offset": 0.3, "sensor-max": 4.1,
         "ckpt": os.path.join(ROOT, "checkpoints", "mazegpt.npz"), "commit": 2, "goal": None, "known-map": None, "max-moves": 0}
    for s in argv:
        if s.startswith("--") and "=" in s:
            k, v = s[2:].split("=", 1)
            a[k] = v
    for k in ("rows", "cols", "commit", "max-moves"):
        a[k] = int(a[k])
    for k in ("cell", "wall-t", "sensor-offset", "sensor-max"):
        a[k] = float(a[k])
    if not os.path.isabs(a["ckpt"]):
        a["ckpt"] = os.path.join(ROOT, a["ckpt"])
    return a


class LLMPilot(Supervisor):
    def __init__(self):
        super().__init__()
        self.args = parse_args(sys.argv[1:])
        self.dt_ms = int(self.getBasicTimeStep())
        self.dt = self.dt_ms / 1000.0
        self.h, self.w, self.cell = self.args["rows"], self.args["cols"], self.args["cell"]

        self.imu = self.getDevice("inertial unit")
        self.gps = self.getDevice("gps")
        self.gyro = self.getDevice("gyro")
        for dev in (self.imu, self.gps, self.gyro):
            dev.enable(self.dt_ms)
        cam = self.getDevice("camera")
        if cam:
            cam.enable(4 * self.dt_ms)
        self.ds = [self.getDevice(n) for n in ("ds_north", "ds_east", "ds_south", "ds_west")]  # N,E,S,W
        for d in self.ds:
            d.enable(self.dt_ms)
        self.motors = [self.getDevice(n) for n in ("front left propeller", "front right propeller",
                                                   "rear left propeller", "rear right propeller")]
        for m in self.motors:
            m.setPosition(float("inf"))
            m.setVelocity(1.0)

        self.goal_node = self.getFromDef("GOAL")
        known = None
        if self.args["known-map"]:
            import json
            with open(os.path.join(ROOT, self.args["known-map"])) as f:
                known = Maze.from_dict(json.load(f)["maze"])
        print(f"[LabirentGPT] model yükleniyor: {self.args['ckpt']}")
        self.planner = MazeGPTPlanner(self.args["ckpt"])
        self.nav = Navigator(self.planner, self.h, self.w, self.read_goal(), commit=self.args["commit"],
                             known_maze=known, max_moves=self.args["max-moves"] or None)
        self.vel = [0.0, 0.0]
        self.prev_xy = None
        self.jumped = False   # GPS bir adımda imkânsız bir sıçrama yaptı mı (elle taşıma)
        self.airborne = False  # en az bir kez uçuş yüksekliğine çıktı mı
        self.max_tilt = 0.0    # son uçuştaki en büyük eğim (tanı için)
        self.high_since = None  # uçuş yüksekliği emrinin başladığı an
        self.alt_i = 0.0        # irtifa integrali
        self.low_since = None   # yerin hemen üstünde ne zamandan beri
        self.tele = None        # uçuş başına telemetri (tanı)

    # ---------- koordinat yardımcıları ----------
    def cell_of(self, x, y):
        c = int(math.floor((x + self.w * self.cell / 2) / self.cell))
        r = int(math.floor((self.h * self.cell / 2 - y) / self.cell))
        return clamp(r, 0, self.h - 1), clamp(c, 0, self.w - 1)

    def center_of(self, r, c):
        return (c + 0.5 - self.w / 2) * self.cell, (self.h / 2 - r - 0.5) * self.cell

    def read_goal(self):
        if self.args["goal"]:
            return tuple(int(v) for v in self.args["goal"].split(","))
        if self.goal_node is None:
            raise RuntimeError("Dünyada 'DEF GOAL' düğümü yok; --goal=r,c argümanı verin")
        p = self.goal_node.getPosition()
        return self.cell_of(p[0], p[1])

    # ---------- uçuş denetimi ----------
    def control_step(self, target_xy, target_alt):
        roll, pitch, yaw = self.imu.getRollPitchYaw()
        x, y, z = self.gps.getValues()
        roll_rate, pitch_rate, yaw_rate = self.gyro.getValues()
        if z > ALTITUDE - 0.2:
            self.airborne = True
        self.max_tilt = max(self.max_tilt, abs(roll), abs(pitch))
        if abs(roll) > CRASH_TILT or abs(pitch) > CRASH_TILT:
            raise Crashed(f"devrildi (roll {math.degrees(roll):.0f}°, pitch {math.degrees(pitch):.0f}°)")
        if target_alt >= ALTITUDE - 0.1:
            if self.high_since is None:
                self.high_since = self.getTime()
            # yükselme emri verildikten 4 sn sonra hâlâ yerdeyse düşmüş demektir
            if self.airborne and z < 0.15 and self.getTime() - self.high_since > 4.0:
                self.low_since = self.low_since if self.low_since is not None else self.getTime()
                if self.getTime() - self.low_since > 2.0:
                    raise Crashed(f"yere indi ve kalkamıyor (yükseklik {z:.2f} m)")
            else:
                self.low_since = None
        else:
            self.high_since = None
        if self.prev_xy is not None:
            if math.hypot(x - self.prev_xy[0], y - self.prev_xy[1]) > JUMP_DIST:
                self.jumped = True          # elle taşındı: hız tahminini sıfırla
                self.vel = [0.0, 0.0]
            else:
                for i, cur in enumerate((x, y)):
                    raw = (cur - self.prev_xy[i]) / self.dt
                    self.vel[i] = 0.8 * self.vel[i] + 0.2 * raw
        self.prev_xy = (x, y)

        ax = ay = 0.0
        # konum tutma: kalkışta 0.5 m'ye kadar kapalı (yerden sürtünmesin diye),
        # bir kez havalandıktan sonra alçakta beklerken de açık (yoksa drone süzülüp kayar)
        low = self.airborne and target_alt >= ALTITUDE - 0.1 and z < target_alt - ALT_PRIORITY
        if low and target_xy is not None:
            # irtifa önceliği: yatayda sadece frenle (dur), önce yüksekliği geri kazan
            ax, ay = -KV * self.vel[0], -KV * self.vel[1]
            n = math.hypot(ax, ay)
            if n > A_MAX:
                ax, ay = ax * A_MAX / n, ay * A_MAX / n
        elif target_xy is not None and (z > 0.5 or self.airborne):
            ex, ey = target_xy[0] - x, target_xy[1] - y
            vx, vy = KP_POS * ex, KP_POS * ey
            n = math.hypot(vx, vy)
            if n > V_MAX:
                vx, vy = vx * V_MAX / n, vy * V_MAX / n
            ax, ay = KV * (vx - self.vel[0]), KV * (vy - self.vel[1])
            n = math.hypot(ax, ay)
            if n > A_MAX:
                ax, ay = ax * A_MAX / n, ay * A_MAX / n
        a_fwd = math.cos(yaw) * ax + math.sin(yaw) * ay
        a_left = -math.sin(yaw) * ax + math.cos(yaw) * ay
        pitch_dist = clamp(-a_fwd * K_PITCH_P / G, -PITCH_DIST_MAX, PITCH_DIST_MAX)
        roll_dist = clamp(a_left * K_ROLL_P / G, -ROLL_DIST_MAX, ROLL_DIST_MAX)
        yaw_err = math.atan2(math.sin(-yaw), math.cos(-yaw))
        yaw_dist = clamp(K_YAW * yaw_err - K_YAW_D * yaw_rate, -0.6, 0.6)

        roll_in = K_ROLL_P * clamp(roll, -1, 1) + roll_rate + roll_dist
        pitch_in = K_PITCH_P * clamp(pitch, -1, 1) + pitch_rate + pitch_dist
        vert_in = K_VERTICAL_P * clamp(target_alt - z + K_VERTICAL_OFFSET, -1, 1) ** 3
        if self.airborne:
            self.alt_i = clamp(self.alt_i + K_VERTICAL_I * (target_alt - z) * self.dt, -I_LIMIT, I_LIMIT)
        vert_in += self.alt_i
        fl = K_VERTICAL_THRUST + vert_in - yaw_dist + pitch_in - roll_in
        fr = K_VERTICAL_THRUST + vert_in + yaw_dist + pitch_in + roll_in
        rl = K_VERTICAL_THRUST + vert_in + yaw_dist - pitch_in - roll_in
        rr = K_VERTICAL_THRUST + vert_in - yaw_dist - pitch_in + roll_in
        if self.tele is not None:
            t = self.tele
            t["zmin"], t["zmax"] = min(t["zmin"], z), max(t["zmax"], z)
            t["mmin"], t["mmax"] = min(t["mmin"], fl, fr, rl, rr), max(t["mmax"], fl, fr, rl, rr)
            if low and not t["low_warned"]:
                t["low_warned"] = True
                print(f"[irtifa] uyarı: {z:.2f} m'ye düştü, yatay hareket durduruldu, yükseliyor "
                      f"(dikey girdi {vert_in:+.2f}, integral {self.alt_i:+.2f}, motorlar "
                      f"{fl:.1f}/{fr:.1f}/{rl:.1f}/{rr:.1f})")
        self.motors[0].setVelocity(fl)
        self.motors[1].setVelocity(-fr)
        self.motors[2].setVelocity(-rl)
        self.motors[3].setVelocity(rr)
        return x, y, z

    def fly_to(self, target_xy, alt=ALTITUDE, timeout=25.0):
        """Hedef noktaya uç ve dengelen. Dönüş: "ok", "tasindi" (elle taşındı) veya "zaman_asimi"."""
        t0 = self.getTime()
        settled_since = None
        self.jumped = False
        allowed = {self.gps_cell(), self.cell_of(*target_xy)}  # yavaş sürüklemeyi de yakalar
        while self.step(self.dt_ms) != -1:
            x, y, z = self.control_step(target_xy, alt)
            if self.jumped or self.cell_of(x, y) not in allowed:
                return "tasindi"
            err = math.hypot(target_xy[0] - x, target_xy[1] - y)
            ok = err < ARRIVE_POS and math.hypot(*self.vel) < ARRIVE_VEL and abs(z - alt) < 0.3
            if ok:
                settled_since = settled_since if settled_since is not None else self.getTime()
                if self.getTime() - settled_since > SETTLE_TIME:
                    return "ok"
            else:
                settled_since = None
            if self.getTime() - t0 > timeout:
                print(f"[LabirentGPT] uyarı: {target_xy} noktasına tam oturamadı (hata {err:.2f} m)")
                return "zaman_asimi"
        raise SystemExit(0)

    def hover(self, seconds, target_xy, alt=ALTITUDE):
        t0 = self.getTime()
        while self.getTime() - t0 < seconds:
            if self.step(self.dt_ms) == -1:
                raise SystemExit(0)
            self.control_step(target_xy, alt)

    def gps_cell(self):
        x, y, _ = self.gps.getValues()
        return self.cell_of(x, y)

    def go_to_cell_center(self):
        """GPS'e göre bulunduğu hücreyi bul ve o hücrenin merkezine otur (hücre içinde
        kaldığı için duvara çarpmadan yapılabilir). Taşınırsa baştan başlar."""
        for _ in range(10):
            cell = self.gps_cell()
            if self.fly_to(self.center_of(*cell)) != "tasindi" and self.gps_cell() == cell:
                return cell
            print("[LabirentGPT] drone yerinden oynatıldı, konum yeniden belirleniyor")
        return self.gps_cell()

    # ---------- algı ----------
    def pose(self):
        x, y, z = self.gps.getValues()
        roll, pitch, yaw = self.imu.getRollPitchYaw()
        return x, y, z, roll, pitch, yaw

    def pose_str(self):
        x, y, z, roll, pitch, yaw = self.pose()
        return (f"konum ({x:.2f}, {y:.2f}, {z:.2f}) yaw {math.degrees(yaw):.1f}° "
                f"roll {math.degrees(roll):.1f}° pitch {math.degrees(pitch):.1f}°")

    def read_rays(self, target_xy, cell=None):
        """4 sensörü oku ve dünya yönlerine (K, D, G, B) göre (n_open, hit) döndür.

        Sensörler gövdeye bağlı: drone'un burnu döndüyse (yaw) her sensörün baktığı
        dünya yönü hesaplanır. Ana yönden YAW_TOL'dan fazla sapan ölçüm atılır (None).
        Ölçümden önce drone'un eğimi ve dönüşü sakinleşene kadar (en fazla 3 sn) beklenir."""
        t0 = self.getTime()
        while self.getTime() - t0 < 3.0:
            _, _, _, roll, pitch, yaw = self.pose()
            yaw_off = abs(math.atan2(math.sin(yaw), math.cos(yaw)))
            if abs(roll) < TILT_TOL and abs(pitch) < TILT_TOL and yaw_off < YAW_TOL:
                break
            if self.step(self.dt_ms) == -1:
                raise SystemExit(0)
            self.control_step(target_xy, ALTITUDE)
        samples = [[], [], [], []]
        yaws = []
        for _ in range(6):
            if self.step(self.dt_ms) == -1:
                raise SystemExit(0)
            self.control_step(target_xy, ALTITUDE)
            for i, d in enumerate(self.ds):
                samples[i].append(d.getValue())
            yaws.append(self.imu.getRollPitchYaw()[2])
        yaw = math.atan2(sum(math.sin(a) for a in yaws), sum(math.cos(a) for a in yaws))
        mx = self.args["sensor-max"] + self.args["sensor-offset"]
        rays = [None] * 4
        raw = []
        body_angles = (math.pi / 2, 0.0, -math.pi / 2, math.pi)   # ds_north, ds_east, ds_south, ds_west (gövde)
        world_dir_of = {0: 1, 1: 0, 2: 3, 3: 2}                     # açı/90° (0=D,1=K,2=B,3=G) -> N,E,S,W indeksi
        for i in range(4):
            dist = statistics.median(samples[i]) + self.args["sensor-offset"]
            ang = body_angles[i] + yaw
            k = round(ang / (math.pi / 2))
            if abs(ang - k * math.pi / 2) > YAW_TOL:
                raw.append(f"{'NESW'[i]}:{dist:.2f}m(atıldı)")
                continue
            wd = world_dir_of[k % 4]
            rays[wd] = distance_to_ray(dist, self.cell, self.args["wall-t"], mx)
            raw.append(f"{'NESW'[i]}->{'NESW'[wd]}:{dist:.2f}m")
        if cell is not None:
            res = " ".join("?" if r is None else ("duvar" if r == (0, True) else f"{r[0]}{'+duvar' if r[1] else ''}")
                           for r in rays)
            print(f"[sensör] {cell} {' '.join(raw)} -> K/D/G/B: {res} | {self.pose_str()}")
        return rays

    def check_goal(self):
        g = self.read_goal()
        if g != self.nav.goal:
            print(f"[LabirentGPT] hedef taşındı: {self.nav.goal} -> {g}, yeniden plan")
            self.nav.set_goal(g)
            return True
        return False

    # ---------- gezinme ----------
    def navigate(self):
        """Hedefe varana kadar hücre hücre uç. Dönüş: Navigator durumu (AT_GOAL, GAVE_UP, UNREACHABLE)."""
        blocked = 0
        forgets = 0
        flight_fails = 0
        unreachable_retry = False
        cell = self.go_to_cell_center()
        while True:
            self.check_goal()
            if self.gps_cell() != cell:                 # hücre her zaman GPS'ten
                cell = self.go_to_cell_center()
            center = self.center_of(*cell)
            rays = self.read_rays(center, cell)
            if self.gps_cell() != cell:                 # ölçüm sırasında taşındı: okumayı at
                continue
            self.nav.observe(cell, rays)
            n_before = self.nav.n_plans
            d = self.nav.next_move()
            if self.nav.n_plans != n_before:
                self.print_plan()
            if d is None:
                st = self.nav.status
                if st == BLOCKED:
                    blocked += 1
                    if blocked <= BLOCKED_RETRIES:
                        print(f"[LabirentGPT] sensörler 4 tarafı da duvar görüyor, yeniden ölçülüyor "
                              f"({blocked}/{BLOCKED_RETRIES})")
                        self.hover(1.0, center)
                    elif forgets >= BLOCKED_RETRIES:
                        return st
                    else:
                        forgets += 1
                        print("[LabirentGPT] ölçüm düzelmedi: bu hücrenin duvar bilgisi siliniyor")
                        self.nav.forget_cell(cell)
                        blocked = 0
                    continue
                if st == UNREACHABLE and not unreachable_retry:
                    # yanlış ölçülmüş bir duvar olabilir: bir kez daha ölç
                    unreachable_retry = True
                    self.hover(1.0, center)
                    continue
                return st
            blocked = forgets = 0
            unreachable_retry = False
            nxt = (cell[0] + DR[d], cell[1] + DC[d])
            t_fly = self.getTime()
            self.max_tilt = 0.0
            self.tele = {"zmin": 9.0, "zmax": 0.0, "mmin": 1e9, "mmax": -1e9, "low_warned": False}
            res = self.fly_to(self.center_of(*nxt))
            t = self.tele
            self.tele = None
            print(f"[uçuş] {cell} -> {nxt} ({DIRS[d]}): {res}, {self.getTime() - t_fly:.1f} s, "
                  f"en büyük eğim {math.degrees(self.max_tilt):.1f}°, irtifa {t['zmin']:.2f}-{t['zmax']:.2f} m, "
                  f"motor {t['mmin']:.1f}-{t['mmax']:.1f}, irtifa integrali {self.alt_i:+.2f} | {self.pose_str()}")
            if res == "tasindi":
                print("[LabirentGPT] drone uçuş sırasında taşındı, konum GPS'ten yeniden belirleniyor")
                cell = self.go_to_cell_center()
                continue
            cell = self.gps_cell()   # zaman aşımında bile gerçek konuma güven
            if res == "zaman_asimi":
                flight_fails += 1
                self.nav.queue = []  # plan bozuldu, yeni ölçümle yeniden düşün
                if flight_fails >= MAX_FLIGHT_FAILS:
                    return FLIGHT_FAIL
            else:
                flight_fails = 0

    def sensors_look_ok(self):
        """Sensörler artık en az bir yönde açık geçit görüyor mu? (Alçakta da çalışır: duvarlar yerden başlar.)"""
        mx = self.args["sensor-max"] + self.args["sensor-offset"]
        rays = [distance_to_ray(d.getValue() + self.args["sensor-offset"], self.cell, self.args["wall-t"], mx)
                for d in self.ds]
        return any(n > 0 or not hit for n, hit in rays)

    def wait_on_ground_spot(self, cell, retry_sensors=False):
        """Hücrenin üstüne alçal; hedef değişene, drone taşınana ya da (sensör arızasıyla
        inildiyse) sensörler düzelene kadar bekle."""
        center = self.center_of(*cell)
        t_check = self.getTime() + 5.0
        while True:
            if self.step(self.dt_ms) == -1:
                raise SystemExit(0)
            self.control_step(center, 0.35)
            if int(self.getTime() / self.dt) % 25:      # ~0.2 s'de bir kontrol et
                continue
            if self.check_goal():
                return
            if retry_sensors and self.getTime() >= t_check:
                t_check = self.getTime() + 5.0
                if self.sensors_look_ok():
                    print("[LabirentGPT] sensörler düzeldi, uçuşa devam ediliyor")
                    self.nav.forget_cell(cell)
                    return
            if self.jumped or self.gps_cell() != cell:
                self.jumped = False
                if self.gps_cell() != self.nav.goal:
                    print("[LabirentGPT] drone taşındı, hedefe yeniden gidiliyor")
                    self.nav.set_goal(self.nav.goal)
                    return
                cell = self.gps_cell()
                center = self.center_of(*cell)

    # ---------- ana döngü ----------
    def run(self):
        try:
            self._run()
        except Crashed as e:
            print(f"[LabirentGPT] DRONE DÜŞTÜ: {e}. {self.pose_str()}. Motorlar durduruldu; "
                  f"simülasyonu sıfırlayın (Ctrl+Shift+T).")
            for m in self.motors:
                m.setVelocity(0.0)
            while self.step(self.dt_ms) != -1:
                pass

    def _run(self):
        self.step(self.dt_ms)
        x, y, _ = self.gps.getValues()
        print(f"[LabirentGPT] kalkış. başlangıç hücresi {self.cell_of(x, y)}, hedef {self.nav.goal}")
        self.hover(3.0, (x, y))                      # dikey kalkış
        while True:
            t0, m0, p0 = self.getTime(), self.nav.n_moves, self.nav.n_plans
            st = self.navigate()
            cell = self.gps_cell()
            if st == AT_GOAL:
                print(f"[LabirentGPT] HEDEF BULUNDU! {self.nav.n_moves} hamle, {self.nav.n_plans - p0} plan, "
                      f"{self.getTime() - t0:.1f} s. Yeşil diski taşırsanız yeni hedefe gider.")
            elif st == GAVE_UP:
                print(f"[LabirentGPT] HEDEF BULUNAMADI: {self.nav.max_moves} hamle sınırı aşıldı. "
                      f"{cell} hücresine iniliyor, yeni hedef bekleniyor.")
            elif st == BLOCKED:
                print(f"[LabirentGPT] SENSÖR ARIZASI: ölçümler düzelmiyor. {cell} hücresine iniliyor.")
            elif st == FLIGHT_FAIL:
                print(f"[LabirentGPT] UÇUŞ SORUNU: art arda {MAX_FLIGHT_FAILS} uçuşta hücre merkezine varılamadı "
                      f"(bir şeye takılıyor olabilir). {cell} hücresine iniliyor, yeni hedef bekleniyor.")
            elif st == UNREACHABLE:
                print(f"[LabirentGPT] HEDEF BULUNAMADI: bilinen duvarlara göre {self.nav.goal} hücresine yol yok. "
                      f"{cell} hücresine iniliyor, yeni hedef bekleniyor.")
            self.wait_on_ground_spot(cell, retry_sensors=(st == BLOCKED))

    def print_plan(self):
        info = self.nav.last_info
        lines = [f"--- MazeGPT plan #{self.nav.n_plans}: '{self.nav.last_plan}'  ({info['ms']:.0f} ms) ---"]
        lines += ["   " + row[: 2 * self.w + 1] for row in info["ascii"][: 2 * self.h + 1]]
        for i, s in enumerate(info["steps"]):
            pr = " ".join(f"{k}:{v:.2f}" for k, v in s["probs"].items())
            lines.append(f"   adım {i + 1}: {s['chosen']}  [{pr}]" + ("  (duvar maskesi)" if s["masked"] else ""))
        print("\n".join(lines))


LLMPilot().run()
