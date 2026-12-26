# Semaglutid Projesi

Üç modül, tek masaüstü arayüzü ve terminal menüsü.

```
semaglutid_projesi/
├── app.py                   # Gradio arayüzü
├── ana_menu.py              # terminal menüsü
├── kilo_modulu/             # NHANES + STEP: ön kontrol, kilo tahmini, sızıntı, anomali, sentetik veri
│   ├── README.md            # ayrıntılar, varsayımlar, kaynaklar
│   ├── veri/  cikti/
│   └── *.py
├── makale_modulu/           # dijital iğne: 14 çalışmadan öğrenen doz -> ilaç düzeyi -> kilo/HbA1c
│   ├── makale_verisi.csv  model.py  calistir.py  igne.py  README.md
│   └── cikti/
└── istah_modulu/            # food-pics: yemek görselinden istek puanı (Colab, GPU)
    ├── istah.py             # bütün fonksiyonlar
    ├── cpu_analiz.py        # GPU/internet gerektirmeyen kısım (CSV özellikleri, gerçek veri)
    ├── cikti_cpu/           # cpu_analiz.py sonuçları (gerçek veriyle üretildi)
    ├── istah_colab.ipynb    # derin ağ öznitelikleri; Colab'da sırayla çalıştırılır
    ├── foto_modulu_temiz.ipynb  # temizlenmiş foto defteri (CV ile seçim, profil modeli)
    └── modeller/            # arayüzün okuduğu .joblib modeller (Colab'dan kopyalanır)
```

## Kurulum ve çalıştırma
    pip install numpy pandas scipy scikit-learn matplotlib "gradio>=5"
    python app.py          # tarayıcıda arayüz: http://127.0.0.1:7860
    python ana_menu.py     # aynı işlemler terminalden

### Arayüz (`app.py`, Gradio)
| Sekme | Ne yapar |
|---|---|
| 1 · Hasta değerlendir | Öykü ve kan değerleriyle ön kontrol, sonra 68. hafta kilo tahmini ve haftalık kilo grafiği. Profil 2. sekmeye aktarılır. |
| 2 · Dijital iğne | Doz takvimi, atlanan haftalar ve bırakma haftasıyla ilaç düzeyi, kilo ve HbA1c; kesintisiz takvimle karşılaştırma |
| 3 · Foto ile istek | Yemek fotoğrafı yüklenince yemek olasılığı, istek puanı, katılımcı profiline göre puan ve semaglutid senaryosu. `istah_modulu/modeller/` klasöründeki modelleri ve torch + transformers'ı gerektirir. |
| 4 · Sonuçlar | Sızıntı karşılaştırmaları, STEP doğrulaması, makale anomalileri ve bütün grafikler |

Colab'da çalıştırıp başkasına göstermek için: `python app.py --paylas` (geçici herkese açık bağlantı verir).

Menü:
1. **Hasta değerlendir:** önce ön kontrol (öykü + kan değerleri). Prospektüste engel varsa durur; yoksa kilo tahmini yapar.
2. **Yalnız kilo tahmini**
3. **Kilo modülü analizini baştan çalıştır** (`kilo_modulu/cikti/` yeniden üretilir)
4. **İştah modülü sonuçlarını göster**
5. **Dijital iğne:** profil + doz takvimi (atlanan haftalar, bırakma dahil) → haftalık ilaç düzeyi, kilo ve HbA1c
6. **Makale modelini baştan öğren ve doğrula** (~2 dk)

## İştah modülü: CPU kısmı
    pip install xgboost shap
    cd istah_modulu
    python cpu_analiz.py "<FoodPics_extended_2026 klasörünün yolu>"      # yaklaşık 1 dakika

Gerçek veride bulunanlar (`cikti_cpu/`):
- 328 yemek görselinde makro besinler "data not acquired" (boş); yalnız kcal_100g ve Kcal_total dolu.
- Kalori tutarlılığı (100 g kalori × gram): tutarsız kayıt yok. 47 aşırı uç kalorili görselin çoğu bütün pasta, kaz, ekmek; hata değil.
- 15 ve 120 numaralı görseller aynı kruvasan fotoğrafı, puanları 42,3 ve 33,8. Puanlardaki ölçüm gürültüsüne doğrudan örnek.
- Palatability puanını girdiye koymak R²'yi 0,32'den 0,74'e çıkarıyor (sızıntı: yeni görselde bu puan yoktur).

## İştah modülünü çalıştırma (Colab)
1. Bu klasörü Drive'ın ana dizinine yükle: `MyDrive/semaglutid_projesi`
2. `FoodPics_extended_2026.zip` de `MyDrive` içinde olsun.
3. `istah_modulu/istah_colab.ipynb`'yi Colab'da aç, Çalışma zamanı → GPU, hücreleri sırayla çalıştır.
4. Sonuçlar `istah_modulu/cikti/` klasörüne yazılır. Menüde görmek için bu klasörü bilgisayardaki projeye kopyala.
5. food-pics görsellerini bu projeyle birlikte paylaşma; veri setinin kullanım koşullarını kontrol et.

## Hangi sonuç ne?
| Çıktı | Niteliği |
|---|---|
| NHANES profilleri, kan değerleri, `tutarsiz_kayitlar.csv` | Gerçek ölçüm |
| Kilo sonuçları (`sanal_hastalar.csv`, `tahmin.py`) | STEP'e göre ayarlanmış **simülasyon** |
| `sentetik_kisiler.csv` | Üretilmiş profil + simülasyon |
| Ön kontrol | Prospektüs kuralları; `GENEL` yazan eşikler prospektüsten değildir |
| İstek puanı tahmini | food-pics puanlarıyla eğitilmiş model (ilaç kullanan kimse yok) |
| İştah modülündeki `SENARYO` sütunları | **Varsayım**: görsel puanı, yayınlarda ölçülen enerji alımı azalması kadar düşer |

## Kilo modülü ile makale modülü farkı
| | Kilo modülü | Makale modülü (dijital iğne) |
|---|---|---|
| Veri | 3 STEP çalışması + NHANES profilleri | 14 çalışma, 37 kol (SUSTAIN + STEP + faz 2) |
| Yöntem | Elle kalibre edilmiş formül | Makale tablosundan öğrenilen model |
| Verdiği | 68. hafta, kişiler arası dağılım | Hafta hafta seyir, doz takvimi, HbA1c |
| Cinsiyet | Var | Yok |
İkisi aynı profile biraz farklı sayı verebilir; farkın nedeni farklı veri ve yöntemdir.

## Neden iştah modülü kilo tahminine bağlı değil
- Hasta ile görsel arasında ortak anahtar yok: NHANES'teki kişiler food-pics görsellerini puanlamadı.
- STEP'teki kilo kaybı iştahın azalmasını zaten içerir; iştah etkisini kilo tahminine eklemek aynı etkiyi iki kez saymak olur.

## Projenin ortak temaları
| Tema | Kilo modülü | İştah modülü |
|---|---|---|
| Veri sızıntısı | Satıra göre bölme (R² 0,32 → 0,82); önce çoğaltıp sonra bölme | Test setine bakarak seçme (+0,03 R²); Palatability puanını girdiye koyma (0,32 → 0,74); kopya görseller |
| Anomali tespiti | Boy/kilo/BMI tutarlılığı, Isolation Forest, söylenen–ölçülen HbA1c | Kalori tutarlılığı (100 g kalori × gram), 3×IQR aşırı uç |

## İştah senaryosunun kaynakları
- Blundell ve ark., 2017, *Diabetes Obes Metab* 19:1242 (semaglutid 1,0 mg, 12. hafta; gün boyu enerji alımı −%24)
- Friedrichsen ve ark., 2021, *Diabetes Obes Metab* 23:754 (semaglutid 2,4 mg, 20. hafta; öğle öğünü enerji alımı −%35)

---

> **Dikkat:** Bu proje yalnızca eğitim amaçlıdır. Uygulamada yer alan simülasyonlar, grafikler ve tahminler bir doktor görüşü, tıbbi tanı, tedavi veya doz önerisi değildir; sağlık sorunları ve ilaç kullanımıyla ilgili kararlar için mutlaka bir hekime danışılmalıdır.
