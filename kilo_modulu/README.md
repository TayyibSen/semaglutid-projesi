# Semaglutid kilo simülasyonu (yarı sentetik)

NHANES'ten **gerçek başlangıç profilleri** + STEP çalışmalarının özet sonuçlarından üretilmiş **simüle kilo sonuçları**.
Eğitim amaçlıdır; doz veya tedavi önerisi vermez.

## Çalıştırma
    pip install numpy pandas scipy scikit-learn matplotlib
    python calistir.py        # yaklaşık 1 dakika, sonuçlar cikti/ klasörüne
    python tahmin.py          # boy, kilo vb. sorar, BMI'yi kendisi hesaplar

## Dosyalar
- `simulasyon.py`: veri okuma, kişi seçimi, kalibrasyon, simülasyon
- `calistir.py`: doğrulama, modeller, sızıntı ve anormal kayıt deneyleri, grafikler
- `tahmin.py`: tek profil için tahmin (makine öğrenmesi değil, kalibre edilen formül)
- `sentetik.py`: az temsil edilen gruplar için sentetik profil, kalite ve etki testi
- `kan_analizi.py`: ölçülmüş HbA1c ve eGFR ile ön kontrol, gerçek tutarsız kayıtlar
- `on_kontrol.py`: öykü ve kan değerlerinden prospektüse dayalı uyarı (kural tabanlı; onay vermez, `[GENEL]` yazan eşikler prospektüsten değildir)
- `veri/step_ozet.csv`: STEP sayıları ve kaynakları
- `cikti/`: tablolar, grafikler, `sanal_hastalar.csv`

## Yayından gelenler
- Kol ortalamaları ve standart sapmalar: STEP 1 (EudraCT 2017-003436-36), STEP 2 (EudraCT 2017-003414-10)
- Kadın −%18,4, erkek −%12,9 (STEP 1 post hoc; haber özetinden alındı, asıl tablodan teyit edin)
- BMI <35 −%16,2, ≥35 −%14,0 (STEP 1 post hoc, PMID 36876594)
- Eğrinin hızı: 20. haftada −%10,6, 68. haftada −%17,4 (STEP 4)
- Dış doğrulama: STEP 8 (Rubino 2022, JAMA)

## Bizim varsayımlarımız (raporda belirtin)
1. Diyabetlilerde cinsiyet ve BMI etkisi, ortalama etkiyle orantılı küçülür.
2. Plaseboda cinsiyet ve BMI etkisi yoktur.
3. Kilo eğrisinin şekli bütün gruplarda aynıdır.
4. Kişiden kişiye fark normal dağılır (plasebo kolunda zayıf bir varsayım).
5. Ölçümler arası oynama 1 yüzde puandır.
6. NHANES diyabet yanıtı tip 2 sayıldı; 30 yaşından önce tanı alıp insülin kullananlar çıkarıldı.

## Kan değerleri (P_GHB, P_BIOPRO)
- Kilo tahminine girmez; hasta seçimi ve ön kontrol içindir.
- Tanısı olmayıp HbA1c'si 6,5 ve üstü olanlar çıkarıldı (STEP 1 ölçütü). HbA1c'si ölçülmemiş diyabetsizler tutuldu.
- STEP 2'nin HbA1c 7–10 şartı uygulanmadı.
- eGFR, tek kreatinin ölçümünden CKD-EPI 2021 ile hesaplandı; kronik böbrek hastalığı tanısı değildir.
- Kalsitonin, lipaz ve öykü soruları NHANES dosyalarında yok; ön kontrol bu yüzden eksiktir.
- Söylenen ve ölçülen HbA1c farklı tarihlere ait olabilir; fark, hatayı kanıtlamaz.

## Sentetik kişiler (`cikti/sentetik_kisiler.csv`)
- Yumuşatılmış bootstrap; her satırın `kaynak_SEQN` değeri türetildiği gerçek kişidir. Bir gerçek kişiden ortalama en fazla 5 kat üretilir.
- **Eğitim/test ayrımını `kaynak_SEQN`'e göre yapın, sentetik satırı teste koymayın.** Gerçek kişi sayısına eklemeyin.
- `sanal_hastalar.csv`: gerçek profil + simüle sonuç. `sentetik_kisiler.csv`: profil de sonuç da üretilmiş.
- BMI 50 ve üstünde kilo sonucu bilerek boş bırakıldı.
- Yeni bilgi üretmez; `tahmin.py` sonuçlarını değiştirmez.

## Sınırlar
- Model, simülasyona koyulan ilişkileri geri öğrenir; ilaç hakkında yeni bilgi üretmez.
- Diyabeti olmayanlarda BMI 27–30 grubu ve 1,0 mg doz yoktur.
- 2,4 mg Wegovy'nin dozudur. Ozempic adıyla kullanılan dozlardan burada yalnız 1,0 mg (diyabetli) vardır.
- `tahmin.py` BMI 30–50 (diyabetlide 27–50) arasında çalışır. BMI etkisi iki geniş gruptan doğrusal çıkarıldığı için 50 üstünde güvenilir değildir; `sanal_hastalar.csv` içinde bu uçta az sayıda kişi vardır.
- NHANES örneklem ağırlıkları (`agirlik`) analizde kullanılmadı; sonuçlar ABD nüfusuna genellenmez.
