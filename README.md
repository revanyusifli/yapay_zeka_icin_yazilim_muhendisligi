# LabirentGPT — Dil modeliyle labirentte yol bulan drone (Webots)

> *"Drone olacak, içine LLM gömeceğiz, bırakınca içinde herhangi bir yeri bulacak.
> Drone'un yol bulma işini LLM yapacak."*

Bu projede bir **Mavic 2 Pro** drone, Webots'ta bilmediği bir labirentin
**herhangi bir hücresinden** bırakılıyor ve **herhangi bir hedef hücreyi**
buluyor. Yön kararlarını **sıfırdan eğitilmiş küçük bir dil modeli (MazeGPT)**
veriyor; bilinen duvarları engelleyen ve drone aynı yerde dönerse devreye giren
iki elle yazılmış kural ona yardım eder (aşağıda açıklanıyor):

1. Drone 4 lazer mesafe sensörüyle etrafını ölçer ve öğrendiklerini bir
   haritaya işler.
2. Harita **ASCII metne** çevrilir (13×13 karakter).
3. MazeGPT bu metni okur ve **sonraki birkaç hamlelik bir planı metin olarak
   yazar**, örneğin `> NNE$`.
4. Drone planı uçar, yeni duvarlar görür ve yeniden plan ister.

```
#############       #  duvar            ?  henüz görülmemiş geçit
#. .# ? ? ? #       .  gidilen hücre    D  drone
# ###?#?#?#?#       G  hedef            (boşluk) açık geçit
#D  # ? ? ? #
# #?#?#?#?#?#   ──►  MazeGPT  ──►  "> ESE$"
#.# ? ? ? ?G#
#############
```

![2B demo](runs/demo.gif)

---

## Örnek repodan (mazepilot) farkı

Örnek repo ödevin ne olduğunu anlamak için kullanıldı. Bu projede neredeyse her
tasarım kararı bilerek farklı seçildi:

| | mazepilot (örnek) | **LabirentGPT (bu proje)** |
|---|---|---|
| Simülatör | Gazebo + X3 drone | **Webots + Mavic 2 Pro** |
| Model | Hazır TinyStories-8M (HuggingFace), ince ayar | **Sıfırdan yazılmış GPT, sadece numpy** (PyTorch yok, ileri ve geri yayılım elle yazıldı) |
| Modelin çıktısı | 4 sınıflı yön olasılığı (metin üretmez) | **Metin üretir**: birkaç hamlelik plan (`NNE$`) |
| Girdi | Yerel durumun kısa metin açıklaması | **Haritanın tamamı ASCII olarak** (169 karakter) |
| Öğretmen algoritma | DFS + geri izleme | **İyimser BFS**: bilinmeyen geçitler açık varsayılır, yeni duvar görülünce yeniden plan |
| Algılama | 360° LiDAR | **4 tek ışınlı lazer** (K/D/G/B) |
| Başlangıç/hedef | Eğitimde hep güneybatı → kuzeydoğu | **Her yer, her yön** (eğitimde de rastgele) |
| Eğitim yöntemi | Uzman etiketleriyle sınıflandırma | **Taklit öğrenme + DAgger** (model kendi uçuşlarındaki hatalarından öğrenir) |
| Ek özellik | — | Uçuş sırasında hedef taşınırsa drone yeniden plan yapar |

## MazeGPT modeli

* **Tip:** decoder transformer (GPT), *prefix-LM* dikkat maskesi. Harita
  karakterleri birbirini iki yönlü görür, plan karakterleri soldan sağa üretilir.
* **Sözlük (12 karakter):** `# ␣ ? . D G > N E S W $`
* **Dizi:** 169 harita karakteri + `>` + plan (en fazla 4 hamle, `$` = bitti)
* **Boyut:** 4 katman, 4 dikkat başı, d=64, **~214 bin parametre**
* **Labirent boyutu:** en fazla 6×6 hücre (daha küçükler `#` ile doldurulur)

İki önemli tasarım fikri (ikisi de ilk denemelerde modelin takıldığı yerden çıktı):

1. **2B göreli konum yanlılığı (Swin-tarzı).** İki karakter arasındaki dikkat,
   aralarındaki (satır farkı, sütun farkı) ikilisine göre öğrenilen bir sayı alır.
2. **Konumlu plan harfleri.** Her plan harfi, drone'un o harfi yazarken
   bulunacağı hücrenin konumunu taşır. `>` harfi D'nin üstündedir, `E` yazıldıktan
   sonraki harf bir hücre doğudadır. Böylece model "şu an durduğum hücrenin
   doğusundaki karakter `#` mi?" sorusunu sabit bir göreli konumdan okuyabilir.
   Bu değişiklik ilk hamle doğruluğunu aynı adım sayısında %48'den %82'ye çıkardı
   (bkz. `runs/train_log_v*.csv`).

Ek olarak eğitimde bir **yardımcı görev** var: model haritadaki her hücreye "buradan
hangi yöne gidilir" okunu (N/E/S/W) da yazmayı öğrenir. Bu, her örnekten 4 yerine
~40 denetim sinyali alınmasını sağlar. Uçuşta kullanılan çıktı yine plan metnidir.

### Güvenlik katmanı (kısıtlı çözümleme)
Kod, modelin **bilinen bir duvarın içine** bir harf yazmasını engeller (o harfin
olasılığı sıfırlanır ve modelin kalan seçenekleri arasından seçim yapılır).
Hangi koridora girileceğine, ne zaman geri dönüleceğine ve hedefe nasıl
gidileceğine yine model karar verir. Bir hücreye 3 kez dönülürse döngü kırıcı
devreye girer: modelin dağılımından örnekleme yapılır, çok gidilmiş komşu
hücrelere doğru giden harflerin puanı düşürülür ve plandan sadece 1 hamle
uygulanır.

### Döngü kırıcının katkısı (dürüst not)

Döngü kırıcıdaki "çok gidilen yönü cezalandır" kısmı modele ait değil, elle yazılmış bir
kuraldır. Ayrı bir 150 labirentlik sette (6×6, keşif modu, tohum 31337):

| | Başarı | Yol oranı (sadece başarılılar) |
|---|---|---|
| Model + döngü kırıcı | 149/150 | 1.71 |
| Döngü kırıcı kapalı | 134/150 | 1.37 |

Yani yön tercihini model yapar, takıldığı durumlardan çıkmasına bu kural yardım eder.

## Hata durumları (sağlamlık)

| Durum | Davranış | Test |
|---|---|---|
| Sensörler yanlışlıkla 4 tarafı duvar görür | Çökmez. 3 kez yeniden ölçer düzelmezse o hücrenin duvar bilgisini silip devam eder. Art arda 3 silmede de düzelmezse inip bekler, 5 sn'de bir sensörlere bakar ve düzelince kendiliğinden devam eder | `s1_sensor_arizasi`, `s6_kalici_sensor_arizasi`, `s7_gecici_uzun_ariza` |
| Hedefe vardıktan sonra yeşil disk taşınır | Yeniden kalkar ve yeni hedefe gider. Öğrenilen duvarlar korunur, eski iz (`.`) silinir | `s2_hedef_varistan_sonra_tasindi` |
| Drone uçarken elle taşınır | GPS sıçramasını fark eder, hücresini GPS'ten bulur, önce o hücrenin merkezine oturur, sonra yeniden plan yapar. Yavaş sürükleme de, drone beklenen iki hücrenin dışına çıkınca yakalanır | `s3_ucarken_elle_tasindi` |
| Sensör arada yanlış 'boş' okur | Birkaç kez görülmüş duvar tek okumayla silinmez; her lazer 6 örneğin ortancasıyla okunur | `test_confirmed_wall_survives_single_bad_reading` |
| Drone bir yere takılır, hücre merkezine varamaz | Her başarısız uçuştan sonra yeniden ölçüp plan yapar. Art arda 3 başarısız uçuşta "UÇUŞ SORUNU" der, iner ve yeni hedef bekler (eskiden sonsuza kadar aynı planı yazıyordu) | `s8_gorunmez_engel` |
| Drone'un burnu döner (yaw) | Yaw'a hız sönümü eklendi. Sensörler drone'un gerçek yönelimine göre dünya yönlerine eşlenir; ana yönden 11°'den fazla sapan ölçüm atılır. Ölçümden önce eğim ve dönüşün sakinleşmesi beklenir | `s9_yaw_darbesi` |
| Drone uçarken irtifa kaybeder (gerçek Webots'ta görüldü) | İrtifa denetimine integral terimi eklendi; itki eksiği zamanla telafi edilir. Hedef irtifanın 0.35 m altına düşerse yatay hareketi durdurup önce yükselir ve `[irtifa]` uyarısı yazar | `s11_irtifa_kaybi` |
| Drone devrilir ya da yere düşer | "DRONE DÜŞTÜ" der, nedenini ve konumunu yazar, motorları durdurur, plan yapmayı bırakır | `s10_devrilme` |
| Hedef bulunamaz | Hamle sınırı (`--max-moves`, varsayılan 6 × hücre sayısı) aşılınca ya da bilinen duvarlara göre hedefe yol kalmayınca durur, olduğu yere alçalır ve yeni hedef bekler | `s4a_hamle_siniri`, `s4b_ulasilamaz_hedef` |

```bash
python tests/hata_senaryolari.py      # 12 senaryo, sahte Webots'ta (duvardan geçme sayısı da ölçülür)
python -m pytest tests                # birim testleri (gradyan kontrolü + bu hatalar için regresyon testleri)
```

Ayrıca 2B simülasyonda 60 labirentte "hedefe var, sonra yeni rastgele hedefe git"
testi yapıldı: ikinci hedefte başarı düzeltmeden önce 54/60 (yol oranı 2.67),
düzeltmeden sonra 60/60 (yol oranı 1.96).

## Sonuçlar (görülmemiş labirentler, 2B simülasyon)

Her grupta daha önce görülmemiş 100 labirent var. Başlangıç ve hedef rastgele seçildi, döngü oranı %0–20.

| Yöntem | Keşif 6×6: başarı | Keşif 6×6: yol oranı | Bilinen harita 6×6: başarı | Bilinen harita: yol oranı | Karışık 3–6: başarı | Karışık: yol oranı |
|---|---|---|---|---|---|---|
| **MazeGPT (son sürüm)** | **100/100** | **1.69** | **100/100** | **1.47** | **100/100** | **1.45** |
| MazeGPT (DAgger sonrası, eski döngü kırıcı) | 99/100 | 1.85 | 98/100 | 1.52 | 99/100 | 1.46 |
| MazeGPT (DAgger öncesi) | 99/100 | 2.17 | 99/100 | 1.52 | 99/100 | 1.49 |
| Öğretmen: iyimser BFS | 100/100 | 1.53 | 100/100 | 1.00 | 100/100 | 1.33 |
| Sağ el kuralı | 84/100 | 4.33 | 84/100 | 4.33 | 90/100 | 3.66 |
| Rastgele | 72/100 | 11.35 | 72/100 | 11.35 | 74/100 | 8.33 |

* Doğrulama verisinde ilk hamle doğruluğu **%97.5**, 4 harflik planın tamamının doğru olma oranı **%96**.
* Plan başına süre ~16 ms (CPU, numpy).
* Modelin en olası harfinin bilinen bir duvara denk gelip maskelendiği harf oranı: keşifte %2.4.
* Sağ el kuralı, hedefin bir "ada" üstünde kaldığı döngülü labirentlerde başarısız olur.

**Gerçek Webots testi:** Webots R2027a'da (Linux, ekransız) `labirent_6x6`
14 hamlede, `labirent_5x5` 6 hamlede çözüldü. Vardıktan sonra hedef diskini
taşıma ve drone'u uçarken başka hücreye sürükleme de denendi; ikisinde de drone
hedefe ulaştı. `tests/mock_webots_run.py` ise hata senaryoları için kullanılan
kaba bir sahte simülatördür, gerçek fiziğin yerini tutmaz.

* **Keşif:** drone labirenti bilmiyor, sensörleriyle öğreniyor (asıl görev).
* **Bilinen harita:** labirent baştan biliniyor.
* **Yol oranı:** atılan adım / gerçek en kısa yol (1.00 = mükemmel). Keşif
  modunda haritayı bilmeden en iyi algoritma bile 1'in üstündedir.
* **Öğretmen:** modelin taklit etmeyi öğrendiği iyimser BFS algoritması (üst sınır).

## Kurulum

```bash
pip install numpy            # tek zorunlu bağımlılık
pip install opencv-python pillow pytest   # isteğe bağlı: demo GIF ve testler
```

Eğitilmiş model `checkpoints/mazegpt.npz` içinde hazır gelir (~0.8 MB).

## Webots'ta çalıştırma

1. **Webots** kurun (bu proje R2027a ile denendi).
2. Webots'un kullandığı Python'da numpy olmalı:
   `Tools → Preferences → Python command` alanındaki Python ile `pip install numpy`.
3. `webots/worlds/labirent_6x6.wbt` dosyasını açın ve ▶ ile başlatın.
4. Konsolda modelin okuduğu ASCII haritayı, yazdığı planı ve her hamlenin
   olasılıklarını görürsünüz:

```
--- MazeGPT plan #3: 'NNE'  (9 ms) ---
   #############
   #       #  G#
   ...
   adım 1: N  [N:0.94 E:0.06 S:0.00 W:0.00]
```

**Bırak, bulsun:** simülasyonu durdurun, drone'u (Mavic) ve yeşil hedef diskini
fareyle istediğiniz hücrelere sürükleyin (Shift + sürükle), tekrar başlatın.
Yeşil diski uçuş sırasında ya da drone hedefe vardıktan sonra taşırsanız drone yeni hedefe gider.
Drone'u uçarken sürüklerseniz yeni konumunu GPS'ten bulup oradan devam eder.

### Yeni labirent üretmek

```bash
python -m labirentgpt.webots_world --rows 6 --cols 6 --seed 42 --loops 0.1
python -m labirentgpt.webots_world --rows 5 --cols 4 --start 4,0 --goal 0,3 --name benim_labirentim
```

Kontrolcü argümanları (`.wbt` içindeki `controllerArgs`):
`--commit=2` (plandan kaç hamle uygulanınca yeniden plan istenir),
`--known-map=webots/worlds/labirent_6x6.json` (labirenti baştan bilerek uç),
`--goal=r,c` (hedefi elle ver),
`--max-moves=N` (bir hedef için en fazla hamle; 0 = 6 × hücre sayısı).

### Webots konsolundaki tanı satırları

Her hücrede ve her uçuştan sonra kısa bir satır yazılır. Bir sorun olursa nedenini buradan görebilirsiniz:

```
[sensör] (4, 1) N->N:0.71m E->E:2.19m S->S:0.70m W->W:2.22m -> K/D/G/B: duvar 1+duvar duvar 1+duvar | konum (-2.23, -2.25, 1.00) yaw 0.0° roll -0.1° pitch -0.9°
[uçuş] (4, 1) -> (4, 2) (E): ok, 4.8 s, en büyük eğim 6.2° | konum (-0.73, -2.25, 1.00) yaw -0.0° ...
```

`irtifa 0.95-1.05 m` o uçuştaki en düşük ve en yüksek irtifadır; `irtifa integrali` büyüyorsa drone ek itkiyle havada kalıyordur. `N->N` gövdedeki kuzey sensörünün dünyada hangi yöne baktığını gösterir. Drone dönmüşse burada `N->E` gibi bir eşleşme ya da `(atıldı)` görürsünüz.

### "URL changed by fallback mechanism" hataları

Bu satırlar, dünya dosyasındaki PROTO adreslerinin kurulu Webots sürümüne uymadığını söyler. Webots doğru dosyayı kendisi bulduğu için zararsızdır. İsterseniz dünyayı kendi sürümünüzle yeniden üretmeyi deneyebilirsiniz (sürüm: Help > About):

```bash
python -m labirentgpt.webots_world --rows 6 --cols 6 --seed 7 --loops 0.1 --start 5,0 --goal 0,5 --name labirent_6x6 --webots-version R2025a
```

## Modeli yeniden eğitmek (isteğe bağlı)

**Dikkat:** eğitim komutu hazır modelin (`checkpoints/mazegpt.npz`) üstüne yazar. Önce yedek alın.

```bash
python -m labirentgpt.data --episodes 20000 --out data/train.npz       # ~25 sn, ~220 bin örnek
python -m labirentgpt.train --data data/train.npz --minutes 60         # sadece CPU
python -m labirentgpt.dagger --episodes 2500 --out data/dagger.npz     # modelin kendi uçuşları
python -m labirentgpt.train --data data/train.npz data/dagger.npz --init checkpoints/mazegpt.npz --minutes 20 --lr 1e-3
python -m labirentgpt.evaluate --n 200                                 # runs/eval.json
python -m labirentgpt.render_demo --seed 3 --out runs/demo.gif
python -m pytest tests                                                 # gradyan testi dahil
```

## Proje yapısı

```
labirentgpt/
  maze.py          labirent üretimi, kısmi harita, sensör modeli, ASCII, iyimser BFS öğretmen
  model.py         MazeGPT: numpy transformer, elle geri yayılım, kayıt/yükleme
  data.py          gürültülü öğretmen uçuşlarından veri üretimi
  train.py         AdamW + ısınma + kosinüs eğitim döngüsü
  dagger.py        modelin kendi uçuşlarından yeni veri toplama
  pilot.py         Navigator: sensör -> harita -> ASCII -> plan -> hamle (2B sim ve Webots ortak)
  evaluate.py      başarı oranı, yol oranı, karşılaştırma yöntemleri
  render_demo.py   2B demo GIF
  webots_world.py  .wbt dünya üretici
webots/
  worlds/          hazır dünyalar (.wbt) + labirent dosyaları (.json)
  controllers/llm_pilot/llm_pilot.py   Mavic 2 Pro kontrolcüsü
checkpoints/mazegpt.npz                eğitilmiş model
runs/                                  eğitim kayıtları, değerlendirme sonuçları, demo
tests/                                 birim testleri + gradyan kontrolü
```

## Bilinen sınırlamalar ve dürüst notlar

* Model en fazla **6×6** hücrelik labirentlerde eğitildi. Daha büyük labirent
  için `maze.py` içindeki `MAX_CELLS` artırılıp yeniden eğitim gerekir.
* Labirent **ızgara** tipindedir (hücre 1.5 m). Duvar konumları serbest olan
  labirentler bu sürümde yok.
* Drone'un yükseklik ve konum denetleyicisi Webots'un kendi Mavic örneğindeki
  sabitlerle yazıldı. Bilgisayarınızda drone hücre merkezine oturmakta zorlanırsa
  `llm_pilot.py` başındaki `KP_POS`, `KV`, `V_MAX` değerlerini küçültün.
* Drone'u bir duvarın *içine* bırakırsanız (hücre merkezine giderken) duvara sürtünebilir; hücrenin herhangi bir boş yerine bırakmak sorunsuzdur.
* Model küçüktür ve uzun yollarda zorlanır; bazı hedeflerde drone bir süre aynı
  hücreler arasında gidip gelip sonra yolu bulur ya da hamle sınırında durur.
* Kısıtlı çözümleme sadece *bilinen* duvarları engeller. Asıl yön seçimini
  model yapar ve model hata yapabilir (yukarıdaki tablodaki yol oranı bunu gösterir).

## Gerçek Webots notu (R2027a)

Dünya dosyalarında `WorldInfo` içindeki `defaultDamping` (linear 0.5, angular 0.5) zorunludur.
Webots'un resmi Mavic dünyasında da vardır; olmayınca drone ilk hamlede devriliyordu.
Sahte simülatör sönümlemeyi kendi içinde varsaydığı için bu hatayı göstermiyordu.
