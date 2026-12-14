"""Kullanıcının bildirdiği hatalar için sahte-Webots senaryoları.

    python tests/hata_senaryolari.py [senaryo_adı]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mock_webots_run as MW  # noqa: E402

W6 = os.path.join(MW.ROOT, "webots/worlds/labirent_6x6.wbt")


def s1_sensor_arizasi():
    """1) Sensörler 4 tarafı duvar görüyor: önce kısa arıza (yeniden ölçüm düzeltir),
    sonra 8 sn süren uzun arıza (hücre bilgisi silinir). Çökmemeli, hedefe ulaşmalı."""
    def sc(sim):
        sim.glitch = lambda t: 15.0 < t < 15.8 or 40.0 < t < 48.0
    return MW.main(W6, 260, sc)


def s2_hedef_varistan_sonra_tasindi():
    """2) Hedefe vardıktan sonra yeşil disk (5,0)'a taşınıyor: oraya gitmeli."""
    state = {"moved": False}

    def hook(sim):
        if not state["moved"] and sim.cell_of(*sim.pos[:2]) == (0, 5) and sim.pos[2] < 0.5:
            state["moved"] = True
            sim.goal_xy = MW.cell_xy(sim, (5, 0))
            print(f"\n[SENARYO] t={sim.t:.0f}s: hedef (5, 0)'a taşındı\n")

    def sc(sim):
        sim.on_step = hook
    ok, sim = MW.main(W6, 420, sc)
    return state["moved"] and sim.cell_of(*sim.pos[:2]) == (5, 0), sim


def s3_ucarken_elle_tasindi():
    """3) Uçuş sırasında drone başka bir hücreye (2,3) taşınıyor: GPS'ten fark etmeli,
    duvardan geçmemeli ve hedefe ulaşmalı."""
    state = {"done": False}

    def hook(sim):
        if not state["done"] and sim.t > 30 and abs(sim.vel[0]) + abs(sim.vel[1]) > 0.2:
            state["done"] = True
            print(f"\n[SENARYO] t={sim.t:.0f}s: drone uçarken {sim.cell_of(*sim.pos[:2])} -> (2, 3) taşındı\n")
            MW.teleport(sim, (2, 3))

    def sc(sim):
        sim.on_step = hook
    ok, sim = MW.main(W6, 300, sc)
    return ok and state["done"] and sim.wall_crossings == 0, sim


def s4a_hamle_siniri():
    """4a) --max-moves=5 ile uzaktaki hedef: sınırda durup alçalmalı, sonsuza kadar dolaşmamalı."""
    ok, sim = MW.main(W6, 200, None, ["--max-moves=5"])
    return (not ok) and sim.pos[2] < 0.5, sim


def s4b_ulasilamaz_hedef():
    """4b) Hedef hücresinin etrafı tamamen duvarla kapatılıyor: keşfettikçe yol
    kalmadığını anlayıp durmalı."""
    def edit(m):
        r, c = 0, 5
        for d in range(4):
            if m.open_[r, c, d]:
                m.open_[r, c, d] = False
                m.open_[r + (-1, 0, 1, 0)[d], c + (0, 1, 0, -1)[d], (d + 2) % 4] = False
    ok, sim = MW.main(W6, 900, None, (), edit)
    return (not ok) and sim.pos[2] < 0.5, sim


def s5_yavas_surukleme():
    """5) Drone 3 saniyede sürüklenerek (küçük adımlarla) taşınıyor; 12 farklı durum."""
    total, all_ok, sim = 0, True, None
    for t0 in (20, 31, 45):
        for target in ((0, 0), (2, 4), (4, 2), (5, 5)):
            def sc(sim, t0=t0, target=target):
                st = {}

                def hook(s):
                    if t0 <= s.t < t0 + 3:
                        a = st.setdefault("a", (s.pos[0], s.pos[1]))
                        b, f = MW.cell_xy(s, target), (s.t - t0) / 3
                        s.pos[0], s.pos[1] = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f
                        s.vel[:2] = 0
                        s.teleporting = True   # sürükleme sırasındaki geçişler çarpma sayılmaz
                sim.on_step = hook
            ok, sim = MW.main(W6, 320, sc)  # bazı sürüklemeler uzun bir yola bırakır
            total += sim.wall_crossings
            all_ok = all_ok and ok
    sim.wall_crossings = total
    return all_ok and total == 0, sim


def s6_kalici_sensor_arizasi():
    """6) Sensörler hiç düzelmiyor: sonsuza kadar denemek yerine inip beklemeli."""
    def sc(sim):
        sim.glitch = lambda t: t > 15.0
    ok, sim = MW.main(W6, 200, sc)
    return sim.pos[2] < 0.5, sim


def s7_gecici_uzun_ariza():
    """7) Sensörler 30 sn bozuk kalıyor (drone 'arıza' deyip iniyor), sonra düzeliyor:
    kendiliğinden kalkıp hedefe gitmeli."""
    def sc(sim):
        sim.glitch = lambda t: 15.0 < t < 45.0
    return MW.main(W6, 260, sc)


def s8_gorunmez_engel():
    """8) Kullanıcının Webots log'undaki durum: drone (4,1)'den doğuya giderken 0.4 m sonra
    görünmeyen bir şeye takılıyor. Sonsuz döngüye girmemeli: 3 başarısız uçuştan sonra durmalı."""
    def hook(sim):
        if -3.0 < sim.pos[1] < -1.5 and sim.pos[0] > -1.84 and sim.pos[0] < -1.0:
            sim.pos[0] = -1.84
            sim.vel[0] = min(sim.vel[0], 0.0)

    def sc(sim):
        sim.on_step = hook
    ok, sim = MW.main(W6, 250, sc)
    return (not ok) and sim.pos[2] < 0.5, sim


def s9_yaw_darbesi():
    """9) Uçarken drone'un burnu sert bir darbeyle dönüyor (2 rad/s). Sensörler yanlış yöne
    bakarken harita bozulmamalı, drone toparlanıp hedefi bulmalı."""
    state = {"done": False}

    def hook(sim):
        if not state["done"] and sim.t > 28:
            state["done"] = True
            sim.rate[2] = 2.0
            print(f"\n[SENARYO] t={sim.t:.0f}s: yaw darbesi\n")

    def sc(sim):
        sim.on_step = hook
    return MW.main(W6, 200, sc)


def s10_devrilme():
    """10) Drone uçarken devriliyor: 'DRONE DÜŞTÜ' deyip durmalı, plan yapmaya devam etmemeli."""
    def hook(sim):
        if 30 < sim.t < 30.02:
            sim.att[0] = 1.4

    def sc(sim):
        sim.on_step = hook
    ok, sim = MW.main(W6, 120, sc)
    return (not ok) and sim.crashed is not None, sim


def s11_irtifa_kaybi():
    """11) Kullanıcının 2. Webots log'u: drone yatay uçarken itki kaybedip alçalıyor
    (hızla orantılı %4 itki kaybı). Düşmeden hedefe ulaşmalı."""
    def sc(sim):
        sim.lift_loss = 0.09
    ok, sim = MW.main(W6, 200, sc)
    print(f"[s11] uçuşta en düşük irtifa: {sim.min_z_flying:.2f} m")
    return ok and sim.crashed is None, sim


ALL = {f.__name__: f for f in (s1_sensor_arizasi, s2_hedef_varistan_sonra_tasindi, s3_ucarken_elle_tasindi,
                               s4a_hamle_siniri, s4b_ulasilamaz_hedef,
                               s5_yavas_surukleme, s6_kalici_sensor_arizasi, s7_gecici_uzun_ariza,
                               s8_gorunmez_engel, s9_yaw_darbesi, s10_devrilme, s11_irtifa_kaybi)}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    for n in names:
        print(f"\n================ {n} ================")
        ok, sim = ALL[n]()
        print(f"[{n}] {'GEÇTİ' if ok else 'KALDI'}  (duvardan geçme: {sim.wall_crossings})")
