"""Webots olmadan llm_pilot.py kontrolcüsünü uçtan uca çalıştıran kaba "sahte Webots".

Gerçek fizik değildir; amaç kontrolcünün MANTIĞINI sınamak: koordinat dönüşümleri,
sensör okuması -> harita, durum makinesi, plan -> hedef hücre, yön işaretleri.
Basit dinamik: motor hız farkları -> yunuslama/yuvarlanma torku, eğim -> yatay ivme.

    python tests/mock_webots_run.py webots/worlds/labirent_6x6.wbt
"""
import json
import math
import os
import re
import runpy
import sys
import types

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from labirentgpt.maze import Maze  # noqa: E402

G = 9.81


class Sim:
    def __init__(self, maze, cell, wall_t, start_xy, goal_xy, t_max):
        self.m, self.cell, self.wall_t = maze, cell, wall_t
        self.pos = np.array([start_xy[0], start_xy[1], 0.07])
        self.vel = np.zeros(3)
        self.att = np.zeros(3)   # roll, pitch, yaw
        self.rate = np.zeros(3)
        self.motor = [0.0] * 4
        self.teleporting = False
        self.yaw_damping = 0.02       # gerçek drone'da yaw neredeyse sönümsüz
        self.lift_loss = 0.0          # (1/(m/s)) yatay hız başına itki kaybı oranı
        self.min_z_flying = 9.0
        self.crashed = None           # düşme nedeni (metin) ya da None
        self.t = 0.0
        self.t_max = t_max
        self.goal_xy = goal_xy
        self.min_clear = 9.0
        self.trace = []
        self.wall_crossings = 0       # drone kapalı bir kenardan geçti mi (duvara çarpma)
        self.prev_cell = self.cell_of(*start_xy)
        self.glitch = lambda t: False  # True iken tüm sensörler 0 okur (arıza)
        self.on_step = None            # senaryo kancası: on_step(sim)
        self.extra_wall = None

    # --- labirent geometrisi ---
    def cell_of(self, x, y):
        h, w = self.m.h, self.m.w
        c = int(math.floor((x + w * self.cell / 2) / self.cell))
        r = int(math.floor((h * self.cell / 2 - y) / self.cell))
        return min(max(r, 0), h - 1), min(max(c, 0), w - 1)

    def ray(self, x, y, d, max_d):
        """Dünya yönü d (0=N,1=E,2=S,3=W) boyunca en yakın duvar yüzüne uzaklık."""
        h, w = self.m.h, self.m.w
        r, c = self.cell_of(x, y)
        dist = 0.0
        while True:
            if d == 1:
                edge = (c + 1 - w / 2) * self.cell
                base = edge - x
            elif d == 3:
                edge = (c - w / 2) * self.cell
                base = x - edge
            elif d == 0:
                edge = (h / 2 - r) * self.cell
                base = edge - y
            else:
                edge = (h / 2 - r - 1) * self.cell
                base = y - edge
            if not self.m.open_[r, c, d]:
                return min(base - self.wall_t / 2, max_d)
            if base > max_d + 1:
                return max_d
            r += (-1, 0, 1, 0)[d]
            c += (0, 1, 0, -1)[d]

    def in_wall(self, x, y):
        h, w, cs, t = self.m.h, self.m.w, self.cell, self.wall_t / 2
        u = (x + w * cs / 2) / cs
        v = (h * cs / 2 - y) / cs
        if u < -t / cs or v < -t / cs or u > w + t / cs or v > h + t / cs:
            return True
        cb, rb = round(u), round(v)
        near_v = abs(u - cb) * cs < t      # dikey bir sınır çizgisine yakın
        near_h = abs(v - rb) * cs < t      # yatay bir sınır çizgisine yakın
        if near_v and near_h:
            return True                    # köşe (direk)
        if near_v:
            r = min(max(int(math.floor(v)), 0), h - 1)
            return cb in (0, w) or not self.m.open_[r, cb - 1, 1]
        if near_h:
            c = min(max(int(math.floor(u)), 0), w - 1)
            return rb in (0, h) or not self.m.open_[rb - 1, c, 2]
        return False

    def cast(self, x, y, ang, max_d, step=0.01):
        ca, sa = math.cos(ang), math.sin(ang)
        d = 0.0
        while d < max_d:
            if self.in_wall(x + ca * d, y + sa * d):
                return d
            d += step
        return max_d

    def clearance_any(self):
        x, y = self.pos[0], self.pos[1]
        return min(self.cast(x, y, k * math.pi / 8, 0.6, 0.02) for k in range(16))

    def clearance(self):
        x, y, _ = self.pos
        return min(self.ray(x, y, d, 10) for d in range(4))

    def step(self, dt):
        fl, fr, rl, rr = abs(self.motor[0]), abs(self.motor[1]), abs(self.motor[2]), abs(self.motor[3])
        thrust = (fl + fr + rl + rr) / 4
        # gövde torkları: ön motorlar (x>0) burnu kaldırır (negatif pitch), sol motorlar (y>0) sol tarafı kaldırır
        tau_pitch = -((fl + fr) - (rl + rr)) / 4
        tau_roll = ((fl + rl) - (fr + rr)) / 4
        # pervane tepki torku hızın karesiyle orantılı: yaw komutuna ek olarak
        # yunuslama x yuvarlanma komutlarının çarpımı da yaw torku üretir
        tau_yaw = ((fr ** 2 + rl ** 2) - (fl ** 2 + rr ** 2)) / (8 * 68.5)
        damp = np.array([0.5, 0.5, self.yaw_damping])
        acc_att = np.array([tau_roll, tau_pitch, tau_yaw]) * np.array([2.0, 2.0, 1.0]) - damp * self.rate
        self.rate += acc_att * dt
        self.att += self.rate * dt
        roll, pitch, yaw = self.att
        a_fwd, a_left = G * math.sin(pitch), -G * math.sin(roll)
        ax = math.cos(yaw) * a_fwd - math.sin(yaw) * a_left
        ay = math.sin(yaw) * a_fwd + math.cos(yaw) * a_left
        # isteğe bağlı: yatay hızla artan itki kaybı (gerçek Webots'ta görülen irtifa kaybını taklit eder)
        thrust *= 1.0 - self.lift_loss * math.hypot(self.vel[0], self.vel[1])
        az = 1.2 * (thrust - 68.5 - 3.0 * 0.6 ** 3) - 1.5 * self.vel[2]  # Webots örneğindeki gibi ~1 m'de asılı kalır
        self.vel += np.array([ax - 0.1 * self.vel[0], ay - 0.1 * self.vel[1], az]) * dt
        self.pos += self.vel * dt
        if self.pos[2] < 0.07:
            self.pos[2], self.vel[2] = 0.07, max(0.0, self.vel[2])
        self.t += dt
        if self.on_step:
            self.on_step(self)          # senaryo kancası (sürükleme vb.) önce çalışır
        if self.crashed is None and self.pos[2] > 0.3 and not self.teleporting:
            if abs(roll) > 1.2 or abs(pitch) > 1.2:
                self.crashed = f"t={self.t:.1f}s devrildi (roll {roll:.2f}, pitch {pitch:.2f})"
            elif self.clearance_any() < 0.25:
                self.crashed = f"t={self.t:.1f}s duvara çarptı (gövde-duvar {self.clearance_any():.2f} m)"
        if self.crashed is not None:     # düşen drone yere iner ve kıpırdamaz
            self.vel[:] = 0
            self.rate[:] = 0
            self.pos[2] = 0.07
        cell = self.cell_of(self.pos[0], self.pos[1])
        if cell != self.prev_cell and not self.teleporting:
            pr, pc = self.prev_cell
            for d in range(4):
                if (pr + (-1, 0, 1, 0)[d], pc + (0, 1, 0, -1)[d]) == cell and not self.m.open_[pr, pc, d]:
                    self.wall_crossings += 1
        self.teleporting = False
        self.prev_cell = cell
        self.max_yaw = max(getattr(self, "max_yaw", 0.0), abs(yaw))
        if self.t > 10 and self.crashed is None:
            self.min_z_flying = min(self.min_z_flying, self.pos[2])
        if self.pos[2] > 0.5:
            self.min_clear = min(self.min_clear, self.clearance())
        if int(self.t / dt) % 50 == 0:
            self.trace.append(self.pos.copy())


def make_controller_module(sim, sensor_offset, sensor_max):
    mod = types.ModuleType("controller")

    class Dev:
        def __init__(self, name):
            self.name = name

        def enable(self, *_):
            pass

        def setPosition(self, *_):
            pass

        def setVelocity(self, v):
            i = ["front left propeller", "front right propeller", "rear left propeller",
                 "rear right propeller"].index(self.name)
            sim.motor[i] = v

        def getRollPitchYaw(self):
            return list(sim.att)

        def getValues(self):
            if self.name == "gps":
                return list(sim.pos)
            if self.name == "gyro":
                return list(sim.rate)
            return [0, 0, 0]

        def getValue(self):
            if sim.glitch(sim.t):
                return 0.0
            body = {"ds_east": 0.0, "ds_north": math.pi / 2, "ds_west": math.pi, "ds_south": -math.pi / 2}[self.name]
            ang = body + sim.att[2]
            if sim.crashed is not None:
                return 0.05          # yerde/devrik: ışın hemen bir şeye çarpar
            x = sim.pos[0] + sensor_offset * math.cos(ang)
            y = sim.pos[1] + sensor_offset * math.sin(ang)
            return min(sim.cast(x, y, ang, sensor_max + 0.01), sensor_max)

    class Node:
        def getPosition(self):
            return [sim.goal_xy[0], sim.goal_xy[1], 0.01]

    class Supervisor:
        def __init__(self):
            pass

        def getBasicTimeStep(self):
            return 8

        def getDevice(self, name):
            return None if name == "camera" else Dev(name)

        def getFromDef(self, name):
            return Node() if name == "GOAL" else None

        def getTime(self):
            return sim.t

        def step(self, ms):
            if sim.t > sim.t_max:
                return -1
            for _ in range(4):
                sim.step(ms / 1000 / 4)
            return 0

    mod.Supervisor = Supervisor
    return mod


def teleport(sim, cell):
    h, w = sim.m.h, sim.m.w
    r, c = cell
    sim.pos[0] = (c + 0.5 - w / 2) * sim.cell + 0.15
    sim.pos[1] = (h / 2 - r - 0.5) * sim.cell - 0.1
    sim.vel[:2] = 0
    sim.teleporting = True


def cell_xy(sim, cell):
    r, c = cell
    return ((c + 0.5 - sim.m.w / 2) * sim.cell, (sim.m.h / 2 - r - 0.5) * sim.cell)


def main(world_path, t_max=900.0, scenario=None, extra_argv=(), maze_edit=None):
    txt = open(world_path).read()
    meta = json.load(open(world_path.replace(".wbt", ".json")))
    maze = Maze.from_dict(meta["maze"])
    if maze_edit:
        maze_edit(maze)
    args = re.search(r"controllerArgs \[(.*?)\]", txt).group(1)
    argv = re.findall(r'"([^"]+)"', args)
    drone = re.search(r"DEF DRONE Mavic2Pro \{\s*translation ([-\d.]+) ([-\d.]+)", txt)
    goal = re.search(r"DEF GOAL Solid \{\s*translation ([-\d.]+) ([-\d.]+)", txt)
    kv = dict(a[2:].split("=", 1) for a in argv)
    sim = Sim(maze, float(kv["cell"]), float(kv["wall-t"]),
              (float(drone.group(1)) + 0.2, float(drone.group(2)) - 0.15),  # bilerek merkezden kaydırılmış bırakış
              (float(goal.group(1)), float(goal.group(2))), t_max)
    if scenario:
        scenario(sim)
    sys.modules["controller"] = make_controller_module(sim, float(kv["sensor-offset"]), float(kv["sensor-max"]))
    sys.argv = ["llm_pilot.py"] + argv + list(extra_argv)
    ctrl = os.path.join(ROOT, "webots", "controllers", "llm_pilot", "llm_pilot.py")
    try:
        runpy.run_path(ctrl, run_name="__main__")
    except SystemExit:
        pass
    end_cell = sim.cell_of(sim.pos[0], sim.pos[1])
    goal_cell = sim.cell_of(*sim.goal_xy)
    print(f"\n[SAHTE WEBOTS] süre {sim.t:.0f} s, son hücre {end_cell}, hedef {goal_cell}, "
          f"son yükseklik {sim.pos[2]:.2f} m, duvara en yakın geçiş {sim.min_clear:.2f} m, "
          f"duvardan geçme (çarpma) sayısı {sim.wall_crossings}, "
          f"en büyük |yaw| {math.degrees(sim.max_yaw):.1f}°, düşme: {sim.crashed or 'yok'}")
    return end_cell == goal_cell, sim


if __name__ == "__main__":
    ok, _ = main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "webots/worlds/labirent_6x6.wbt"),
                 float(sys.argv[2]) if len(sys.argv) > 2 else 900.0)
    print("SONUÇ:", "HEDEF BULUNDU" if ok else "BAŞARISIZ")
