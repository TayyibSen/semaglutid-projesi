# Makale modülü: dijital iğne

Ozempic ve Wegovy çalışmalarının yayımlanmış sonuçlarından **öğrenen** doz → ilaç düzeyi → etki modeli.
Eğitim amaçlıdır; grup ortalaması verir, doz veya tedavi kararı için kullanılamaz.

## Çalıştırma
    python calistir.py        # öğren, doğrula, grafikler (~2 dk; cikti/)
    python igne.py            # profil + doz takvimi -> haftalık tablo

## Veri: `makale_verisi.csv` (14 çalışma, 37 kol)
| Çalışma | Kaynak | Ne katıyor |
|---|---|---|
| Faz 2 doz çalışması | Nauck 2016, Diabetes Care 39:231 | 0,1–1,6 mg doz–etki eğrisi (12 hafta) |
| SUSTAIN 1–5, FORTE | Ozempic ABD prospektüsü, bölüm 14 | Ozempic dozları 0,5 / 1 / 2 mg; kilo ve HbA1c |
| SUSTAIN 6 | Marso 2016, NEJM 375:1834 | 104 hafta |
| SUSTAIN 7 | Pratley 2018, Lancet Diabetes Endocrinol 6:275 | 0,5 ve 1 mg, 40 hafta |
| STEP 1, 2, 3 | Wegovy ABD prospektüsü, bölüm 14 | 2,4 mg; diyabetli ve diyabetsiz; yoğun program |
| STEP 4 | Rubino 2021, JAMA | 20. haftada bırakma (ilacı bırakınca ne olur) |
| STEP 8 | Rubino 2022, JAMA 327:138 | 2,4 mg, ayrı bir çalışma |

## Model
1. **İlaç düzeyi:** haftada bir enjeksiyon, yarı ömür yaklaşık 1 hafta (Ozempic prospektüsü 12.3). "Doz eşdeğeri" olarak verilir.
2. **Kilo:** Emax eğrisi; plasebo düzeyi programa göre (standart / yaşam tarzı / yoğun); diyabet ve BMI etkisi; vücut hedefe haftalık bir hızla yaklaşır.
3. **HbA1c:** Emax eğrisi; başlangıç HbA1c'si yüksek olanlarda daha büyük düşüş.
4. Parametreler, kişi sayısıyla ağırlıklı en küçük kareler ile tablodan öğrenilir. Belirsizlik: çalışmalar yeniden örneklenir (300 kez).

## Doğrulama (`cikti/dogrulama.csv`)
| Kurulum | Kilo hatası (% puan) |
|---|---|
| Eğitim verisine uyum (aynı veriyle ölçmek) | 0,54 |
| Bir çalışmayı tamamen dışarıda bırakma (doğru) | 0,97 |
| Karşılaştırma: yalnızca doz ortalaması | 1,81 |

HbA1c, dışarıda bırakma: 0,25 puan. Tek kolu dışarıda bırakmak (1,07) sonucu iyileştirmedi: model çalışma kimliğini kullanmadığı için aynı çalışmanın kollarından sızıntı oluşmuyor. Asıl iyimserlik, eğitim verisiyle ölçmekten geliyor (0,54'e karşı 0,97).

## Varsayımlar ve sınırlar
- Farklı analiz yöntemleri (ITT, tedavide) aynı tabloda; `anomali.csv` hangisinin nerede olduğunu listeler.
- SUSTAIN sonuçları kg; yüzdeye kol ortalama kilosuna bölünerek çevrildi (yaklaşık).
- FORTE, SUSTAIN 6 ve STEP 4'te BMI yok; kilodan tahmin edildi.
- Faz 2'de ilaç kollarının değerleri "plasebo + makaledeki fark" olarak türetildi.
- **HbA1c hızı varsayımdır** (yarılanma ~4 hafta); en erken veri 12. haftada olduğu için veriden belirlenemiyor.
- "Yoğun program" plasebo etkisi yalnızca STEP 3'ten gelir; belirsizliği çok geniştir.
- İlacı bırakınca model kilonun STEP 4'tekinden hızlı geri geldiğini tahmin ediyor (−5,0'a karşı −2,9).
- Cinsiyet ve yaş yok (kol ortalamalarında yeterli fark yok). Kişiden kişiye fark modellenmez.
- Doz unutmada prospektüs kuralı (5 gün içinde yap, sonra atla) modellenmez; atlanan hafta yalnızca 0 doz sayılır.
