# Ortak Karar Forumu Proje Raporu (v2)
## Ortak Karar Forumu: Oylamayla Yönetilen, Ontoloji Tabanlı Tartışma Platformu

- **GitHub:** https://github.com/revanyusifli/yapay_zeka_icin_yazilim_muhendisligi
- **Canlı Web Sitesi:** https://revanyusifli.github.io/yapay_zeka_icin_yazilim_muhendisligi/
- **Geliştirici:** Ravan Yusifli
- **Ders:** Yapay Zeka İçin Yazılım Mühendisliği

---

### 1. Amaç
Konu açma, düzenleme, silme ve kapatma dahil tüm değişiklikler oylamayla yapılır; kararları yalnızca konudan etkilenen paydaşlar verir ve her karar defterde denetlenebilir kalır.

---

### 2. İşlevler
* **Kayıt ve güvenlik:** Ad, soyad, doğum tarihi, adres, takma ad, şifre ve en az 3 ilgi alanı alınır. Şifreler tuzlanıp SHA-256 ile saklanır; genele yalnızca takma ad açıktır.
* **Konu hiyerarşisi ve ontoloji:** Konular alt başlıklı ağaçtır; üst alan alt alanı kapsar, ancak alt alandaki konuya yalnızca o alanın üyeleri oy verir.
* **Oylama:** Silme, gizleme ve kapatmada 2/3, diğerlerinde basit çoğunluk; her oylamada %25 katılım şartı. Fiziksel silme yoktur, içerik yalnızca gizlenir.
* **Likit demokrasi:** Oy, ilgili alandaki bilirkişiye (taban oy 10) veya YZ ajanına devredilebilir.
* **Yönetmelik denetimi:** Hakaret, 3'ten fazla açık öneri ve mevcut başlığa %60 ve üzeri Jaccard benzerliği otomatik engellenir.
* **Blok defteri:** Her işlem önceki bloğun SHA-256 özetini taşıyan zincire yazılır; bütünlük tek tıkla doğrulanır.

---

### 3. Çoğunluk azınlığı ezmesin
1. Nitelikli eşik (2/3) ve 2. %25 katılım şartı.
2. %20 güç tavanı: Tek bir bilirkişi veya YZ, arkasına ne kadar oy devri alırsa alsın toplam gücün %20'sinden (en az 10 puan) fazlasını kullanamaz.
3. Ontolojik alan kısıtı: yalnızca etkilenenler oy verir.
4. Silme yok: her karar defterde kalır ve karşı oylamayla geri alınabilir.

---

### 4. Konu kalabalığı
Jaccard benzerlik filtresi (başlık açmak yerine mevcut konuya ek metin önerilir), kullanıcı başına en fazla 3 açık öneri, ilgi alanına göre filtrelenmiş akış ve hareketsiz konuların oylamayla arşivlenmesi.

---

### 5. Yazılım mühendisliği (ders planına göre)
Mantık, tek dosyalık katmanlı yapıda sınıflara ayrılmıştır; sayfadaki Tasarım Desenleri, Sınıf Diyagramı ve Birim Testler sekmeleri bunu gösterir.
* **SOLID:** Sayım (TallyPipeline), denetim (RuleChain) ve kayıt (Ledger) ayrı sınıflardır; yeni eşik veya kural mevcut kodu değiştirmeden eklenir; durum StateRepository soyutlamasının arkasındadır.
* **Uygulanan GoF desenleri (23'ten 12'si):** Singleton, Factory Method (Registry), Builder, Composite, Decorator (uzman ×10), Facade, Proxy (delegasyon), Strategy (eşikler), Observer, Command, Memento, Chain of Responsibility (yönetmelik zinciri). Kalan 11 desen yalnızca anlatılmış, bilerek uygulanmamıştır (over-engineering'den kaçınmak için).
* **YZ/veri desenleri:** Oy sayımı dört aşamalı bir Pipeline'dır; defter Medallion mimarisinin ham (bronz) katmanına karşılık gelir.
* **Anti-desenler:** Sabitler Config 'te toplandı, iç içe if zinciri kural zincirine dönüştü. Kalan risk: global durum ve Singleton kullanımı.
* **Test:** Sahte depo ve sahte kurallarla yazılmış 12 birim testin tamamı geçmektedir.