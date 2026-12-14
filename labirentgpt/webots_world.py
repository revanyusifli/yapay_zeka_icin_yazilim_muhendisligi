"""Webots dünyası (.wbt) üretici: rastgele labirent + Mavic 2 Pro + hedef işareti.

    python -m labirentgpt.webots_world --rows 6 --cols 6 --seed 7 --start 5,0 --goal 0,5

Çıktı: webots/worlds/labirent_<seed>.wbt ve aynı adla .json (labirentin kendisi;
sadece "--known-map" modunda veya rapor için kullanılır, drone normalde bilmez).

Drone'u ve yeşil hedef diskini Webots içinde fareyle istediğiniz hücreye
sürükleyebilirsiniz: kontrolcü başlangıcı GPS'ten, hedefi GOAL düğümünden okur.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

from .maze import ascii_true_maze, generate_maze

CELL = 1.5       # hücre kenarı (m)
WALL_T = 0.1     # duvar kalınlığı (m)
WALL_H = 2.0     # duvar yüksekliği (m), drone 1.0 m'de uçar
SENSOR_OFFSET = 0.3   # mesafe sensörlerinin gövde merkezine uzaklığı (m)
SENSOR_MAX = 4.1      # sensör menzili (m) -> merkezden 4.4 m: 3 geçit görür, 4.'yü göremez


def cell_center(r, c, h, w, cell=CELL):
    return (c + 0.5 - w / 2) * cell, (h / 2 - r - 0.5) * cell


def _axis_angle(R):
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if ang < 1e-9:
        return (0.0, 0.0, 1.0, 0.0)
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
    return (*ax.tolist(), ang)


def _viewpoint(h, w, cell):
    """Güneyden, yukarıdan eğik bakan kamera (Webots kamerası yerel +x yönüne bakar)."""
    span = max(h, w) * cell
    pitch = math.radians(62)
    dist = span * 1.25
    pos = (0.0, -dist * math.cos(pitch), dist * math.sin(pitch))
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)          # +x -> +y (kuzeye bak)
    Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0],
                   [-math.sin(pitch), 0, math.cos(pitch)]], float)    # burnu aşağı eğ
    return pos, _axis_angle(Rz @ Ry)


def _wall(name, x, y, sx, sy):
    return f"""Solid {{
  translation {x:.4f} {y:.4f} {WALL_H / 2:.3f}
  children [
    Shape {{
      appearance USE WALL_APP
      geometry Box {{ size {sx:.4f} {sy:.4f} {WALL_H} }}
    }}
  ]
  name "{name}"
  boundingObject Box {{ size {sx:.4f} {sy:.4f} {WALL_H} }}
}}
"""


def proto_url(path, version=None):
    """version verilirse (ör. R2025a) o sürümün GitHub adresi, yoksa webots:// (kurulu sürüm)."""
    if version:
        return f"https://raw.githubusercontent.com/cyberbotics/webots/{version}/{path}"
    return f"webots://{path}"


def build_world(maze, start, goal, seed, ckpt_rel="", extra_args=(), webots_version=None):
    h, w, cell = maze.h, maze.w, CELL
    first_wall = True
    walls = []
    # Yatay duvarlar (satır sınırları, kuzeyden güneye)
    for rb in range(h + 1):
        y = (h / 2 - rb) * cell
        c = 0
        while c < w:
            def present(cc):
                return rb in (0, h) or not maze.open_[rb - 1, cc, 2]
            if present(c):
                c0 = c
                while c < w and present(c):
                    c += 1
                x = ((c0 + c) / 2 - w / 2) * cell
                walls.append((x, y, (c - c0) * cell + WALL_T, WALL_T))
            else:
                c += 1
    # Dikey duvarlar (sütun sınırları, batıdan doğuya)
    for cb in range(w + 1):
        x = (cb - w / 2) * cell
        r = 0
        while r < h:
            def present(rr):
                return cb in (0, w) or not maze.open_[rr, cb - 1, 1]
            if present(r):
                r0 = r
                while r < h and present(r):
                    r += 1
                y = (h / 2 - (r0 + r) / 2) * cell
                walls.append((x, y, WALL_T, (r - r0) * cell + WALL_T))
            else:
                r += 1

    wall_txt = ""
    for i, (x, y, sx, sy) in enumerate(walls):
        t = _wall(f"wall_{i}", x, y, sx, sy)
        if first_wall:
            t = t.replace("appearance USE WALL_APP",
                          "appearance DEF WALL_APP PBRAppearance { baseColor 0.85 0.8 0.7 roughness 1 metalness 0 }")
            first_wall = False
        wall_txt += t

    sx_, sy_ = cell_center(*start, h, w)
    gx, gy = cell_center(*goal, h, w)
    vp_pos, vp_rot = _viewpoint(h, w, cell)
    args = [f'"--rows={h}"', f'"--cols={w}"', f'"--cell={cell}"', f'"--wall-t={WALL_T}"',
            f'"--sensor-offset={SENSOR_OFFSET}"', f'"--sensor-max={SENSOR_MAX}"']
    if ckpt_rel:
        args.append(f'"--ckpt={ckpt_rel}"')
    args += [f'"{a}"' for a in extra_args]

    def ds(name, ang):
        ca, sa = math.cos(ang), math.sin(ang)
        return f"""      DistanceSensor {{
        translation {SENSOR_OFFSET * ca:.3f} {SENSOR_OFFSET * sa:.3f} 0
        rotation 0 0 1 {ang:.6f}
        name "{name}"
        lookupTable [ 0 0 0, {SENSOR_MAX} {SENSOR_MAX} 0 ]
        type "laser"
      }}"""

    sensors = "\n".join([ds("ds_east", 0.0), ds("ds_north", math.pi / 2),
                         ds("ds_west", math.pi), ds("ds_south", -math.pi / 2)])
    floor = max(h, w) * cell + 2
    v = webots_version
    return f"""#VRML_SIM {v or "R2023b"} utf8

EXTERNPROTO "{proto_url("projects/objects/backgrounds/protos/TexturedBackground.proto", v)}"
EXTERNPROTO "{proto_url("projects/objects/backgrounds/protos/TexturedBackgroundLight.proto", v)}"
EXTERNPROTO "{proto_url("projects/objects/floors/protos/RectangleArena.proto", v)}"
EXTERNPROTO "{proto_url("projects/robots/dji/mavic/protos/Mavic2Pro.proto", v)}"

WorldInfo {{
  info [ "LabirentGPT: MazeGPT dil modeli ile labirentte yol bulan drone" "seed {seed}" ]
  title "LabirentGPT"
  basicTimeStep 8
  defaultDamping Damping {{
    linear 0.5
    angular 0.5
  }}
}}
Viewpoint {{
  orientation {vp_rot[0]:.5f} {vp_rot[1]:.5f} {vp_rot[2]:.5f} {vp_rot[3]:.5f}
  position {vp_pos[0]:.3f} {vp_pos[1]:.3f} {vp_pos[2]:.3f}
}}
TexturedBackground {{
}}
TexturedBackgroundLight {{
}}
RectangleArena {{
  floorSize {floor} {floor}
  floorTileSize 1.5 1.5
  wallHeight 0.05
}}
DEF GOAL Solid {{
  translation {gx:.4f} {gy:.4f} 0.01
  children [
    Shape {{
      appearance PBRAppearance {{ baseColor 0.1 0.85 0.3 roughness 0.6 metalness 0 emissiveColor 0 0.4 0.1 }}
      geometry Cylinder {{ height 0.02 radius {cell * 0.3:.3f} }}
    }}
    Pose {{
      translation 0 0 1.0
      children [
        Shape {{
          appearance PBRAppearance {{ baseColor 0.1 0.9 0.3 transparency 0.75 roughness 1 metalness 0 }}
          geometry Cylinder {{ height 1.6 radius 0.08 }}
        }}
      ]
    }}
  ]
  name "goal"
}}
{wall_txt}DEF DRONE Mavic2Pro {{
  translation {sx_:.4f} {sy_:.4f} 0.1
  rotation 0 0 1 0
  controller "llm_pilot"
  controllerArgs [ {' '.join(args)} ]
  supervisor TRUE
  bodySlot [
{sensors}
  ]
}}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--loops", type=float, default=0.1)
    ap.add_argument("--start", default=None, help="r,c (varsayılan: rastgele)")
    ap.add_argument("--goal", default=None, help="r,c (varsayılan: rastgele)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--outdir", default="webots/worlds")
    ap.add_argument("--webots-version", default=None,
                    help="Webots sürümünüz, ör. R2025a (Help > About). Verilirse PROTO adresleri o sürüme sabitlenir")
    a = ap.parse_args()
    assert 2 <= a.rows <= 6 and 2 <= a.cols <= 6, "model en fazla 6x6 labirent görür"
    rng = np.random.default_rng(a.seed)
    maze = generate_maze(a.rows, a.cols, rng, a.loops)

    def parse(s):
        return tuple(int(v) for v in s.split(","))
    start = parse(a.start) if a.start else (int(rng.integers(a.rows)), int(rng.integers(a.cols)))
    goal = parse(a.goal) if a.goal else (int(rng.integers(a.rows)), int(rng.integers(a.cols)))
    name = a.name or f"labirent_{a.rows}x{a.cols}_s{a.seed}"
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, name + ".wbt"), "w") as f:
        f.write(build_world(maze, start, goal, a.seed, webots_version=a.webots_version))
    with open(os.path.join(a.outdir, name + ".json"), "w") as f:
        json.dump({"maze": maze.to_dict(), "start": start, "goal": goal, "cell": CELL}, f)
    print("\n".join(ascii_true_maze(maze, start, goal)[: 2 * a.rows + 1]))
    print(f"-> {a.outdir}/{name}.wbt  (başlangıç {start}, hedef {goal})")


if __name__ == "__main__":
    main()
