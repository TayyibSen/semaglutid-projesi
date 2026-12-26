"""Dijital igne: profil + doz takvimi -> haftalik ilac duzeyi, kilo ve HbA1c (grup ortalamasi).

Kullanim:  python igne.py          (sorular sorar)
EGITIM AMACLIDIR: doz secimi veya tedavi karari icin kullanilamaz; karar hekimindir.
"""
import sys
from pathlib import Path
import numpy as np
import model as M

UYARI = "Grup ortalamasidir; kisiye ozel degildir. Doz secimi veya tedavi karari icin kullanilamaz."
TAKVIMLER = {
    "1": ("Ozempic, 0,5 mg'a kadar", "ozempic", 0.5), "2": ("Ozempic, 1 mg'a kadar", "ozempic", 1.0),
    "3": ("Ozempic, 2 mg'a kadar", "ozempic", 2.0), "4": ("Wegovy, 2,4 mg'a kadar", "wegovy", 2.4),
}


def hesapla(dozlar, diyabet, bmi, bas_kilo, bas_hba1c=8.2, program="standart"):
    pk, pa, BK, BA = M.parametreleri_yukle()
    s = M.simule_et(pk, pa if diyabet else None, dozlar, diyabet, bmi, bas_hba1c, program)
    b = M.simule_et(BK, BA if diyabet else None, dozlar, diyabet, bmi, bas_hba1c, program)
    s["kilo_alt"], s["kilo_ust"] = np.percentile(b["kilo"], [10, 90], axis=0)
    s["kilo"] = s["kilo"][0]; s["kg"] = bas_kilo * (1 + s["kilo"] / 100)
    if "hba1c" in s:
        s["hba1c"] = s["hba1c"][0]
    return s


def uyarilar(dozlar, diyabet, bmi, program):
    u = []
    if max(dozlar) > 2.4: u.append("2,4 mg uzeri doz makale verisinde yok; tahmin uzatmadir.")
    if len(dozlar) > 104: u.append("104 haftadan uzun sure makale verisinde yok.")
    if not diyabet and max(dozlar) < 2.4: u.append("Diyabeti olmayanlarda yalniz 2,4 mg calisilmis; dusuk dozlar uzatmadir.")
    if diyabet and max(dozlar) > 2.0: u.append("Diyabetlilerde 2,4 mg yalniz STEP 2'de calisilmis.")
    if not 27 <= bmi <= 45: u.append("BMI makalelerdeki aralik disinda (kol ortalamalari 29-39).")
    if program == "yasam tarzi": u.append("'Yasam tarzi' plasebo etkisi STEP calismalarindan; programsiz kullanimda daha az olabilir.")
    return u


def tablo(s, diyabet, aralik=4):
    print(f"\n{'Hafta':>5} {'Doz':>5} {'Ilac duz.':>9} {'Kilo %':>8} {'%80 ar. (ort.)':>16} {'Kilo kg':>8}" + (f" {'HbA1c':>7}" if diyabet else ""))
    for i in sorted(set(list(range(aralik - 1, len(s['hafta']), aralik)) + [len(s['hafta']) - 1])):
        print(f"{s['hafta'][i]:>5} {s['doz'][i]:>5.2f} {s['ilac_duzeyi'][i]:>9.2f} {s['kilo'][i]:>8.1f} "
              f"{s['kilo_alt'][i]:>7.1f} / {s['kilo_ust'][i]:<6.1f} {s['kg'][i]:>8.1f}" + (f" {s['hba1c'][i]:>+7.2f}" if diyabet else ""))


def etkilesimli(diyabet=None, boy=None, kilo=None, hba1c=None):
    sys.path.insert(0, str(Path(__file__).parent.parent / "kilo_modulu"))
    from tahmin import sor, sayi, EH, BOY, KILO
    print("\n--- Dijital igne (makale modeli) ---")
    if diyabet is None:
        diyabet = sor("Tip 2 diyabet var mi (evet/hayir): ", EH, lambda v: True, "evet ya da hayir yaz")
    boy = boy or sor("Boy (cm): ", sayi, *BOY); kilo = kilo or sor("Kilo (kg): ", sayi, *KILO)
    bmi = kilo / (boy / 100) ** 2
    a1c = (hba1c if hba1c and 5 <= hba1c <= 14 else
           sor("Baslangic HbA1c (%, ornek 8,2): ", sayi, lambda v: 5 <= v <= 14, "5-14 arasinda yaz")) if diyabet else 8.2
    pr = sor("Diyet + egzersiz programi var mi (evet/hayir): ", EH, lambda v: True, "evet ya da hayir yaz")
    print("Takvim:"); [print(f"  {k}) {v[0]}") for k, v in TAKVIMLER.items()]; print("  5) Kendi takvimim (haftalik dozlar)")
    t = sor("Secim: ", str.strip, lambda v: v in list(TAKVIMLER) + ["5"], "1-5 arasinda sec")
    hafta = int(sor("Kac hafta (1-104): ", sayi, lambda v: 1 <= v <= 156 and v == int(v), "tam sayi yaz, ornek 68"))
    if t == "5":
        x = sor("Haftalik dozlar, virgulle (ornek 0.25,0.25,0.5; son doz tekrarlanir): ",
                lambda v: [sayi(y) for y in v.split(",") if y.strip()], lambda v: len(v) > 0 and min(v) >= 0, "sayi listesi yaz")
        dozlar = np.array((x + [x[-1]] * hafta)[:hafta])
    else:
        dozlar = M.takvim(TAKVIMLER[t][1], TAKVIMLER[t][2], hafta)
    at = input("Atlanan haftalar varsa virgulle (ornek 10,11) yoksa Enter: ").strip()
    for w in [int(sayi(y)) for y in at.split(",") if y.strip()]:
        if 1 <= w <= hafta: dozlar[w - 1] = 0
    br = input("Ilac bir haftada birakildiysa o hafta (yoksa Enter): ").strip()
    if br: dozlar[max(int(sayi(br)) - 1, 0):] = 0
    program = "yasam tarzi" if pr else "standart"
    s = hesapla(dozlar, diyabet, bmi, kilo, a1c, program)
    print(f"\nBMI {bmi:.1f} | {'tip 2 diyabetli' if diyabet else 'diyabetsiz'} | {program}")
    tablo(s, diyabet)
    for u in uyarilar(dozlar, diyabet, bmi, program): print("  ! " + u)
    print("  'Ilac duz.' = doz esdegeri (ayni dozu uzun sure alan birindeki ortalama duzey).")
    print("  %80 araligi grup ORTALAMASININ belirsizligidir; kisiden kisiye fark cok daha genistir.")
    print(UYARI)


if __name__ == "__main__":
    try: etkilesimli()
    except (EOFError, KeyboardInterrupt): print("\nCikildi.")
