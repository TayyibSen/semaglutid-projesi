"""Tek profil icin SIMULASYON tahmini (egitim amacli; tibbi oneri degildir).

Soru sorarak:   python tahmin.py
Tek satirda:    python tahmin.py --cinsiyet kadin --boy 165 --kilo 95 --diyabet hayir --doz 2.4
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
from simulasyon import egri, OLCUM_GURULTUSU

# BMI etkisi yayindaki iki gruptan (<35, >=35) dogrusal cikarildi. 50 ustune uzatilinca
# mantiksiz sonuc verir (diyabetli erkek, 1.0 mg, BMI ~56: ilac plasebodan kotu).
UST_BMI = 50

def tahmin(kadin, bmi, diyabet, doz, hafta=68):
    par = json.load(open(Path(__file__).parent / "cikti" / "parametreler.json"))
    k = f"{int(diyabet)}|{float(doz)}"
    if k not in par:
        raise ValueError("Bu doz icin STEP verisi yok. Diyabetsiz: 0 veya 2.4; diyabetli: 0, 1.0 veya 2.4.")
    alt = 27 if diyabet else 30
    if bmi < alt:
        raise ValueError(f"BMI {alt} altinda: bu profil simulasyonda yok.")
    if bmi > UST_BMI:
        raise ValueError(f"BMI {UST_BMI} ustunde: BMI etkisi bu uca uzatilinca guvenilir degil.")
    if not 0 < hafta <= 68:
        raise ValueError("Hafta 1-68 arasinda olmali (STEP suresi 68 hafta).")
    p = par[k]; e = float(egri(hafta))
    m = (p["kesisim"] + p["b_kadin"] * kadin + p["b_bmi"] * (bmi - 37)) * e
    ss = np.hypot(p["ss_kisi"] * e, OLCUM_GURULTUSU)
    return dict(ortalama=m, alt80=m - 1.2816 * ss, ust80=m + 1.2816 * ss, p5=norm.cdf(-5, m, ss), p10=norm.cdf(-10, m, ss))

def sayi(metin):
    return float(str(metin).strip().replace(",", "."))


def sor(soru, cevir, uygun, hata):
    while True:
        try:
            v = cevir(input(soru))
            if uygun(v): return v
        except ValueError: pass
        print("  ->", hata)


def secim(harita):
    def f(x):
        x = x.strip().lower().replace("\u0131", "i").replace("\u0307", "")
        if x not in harita: raise ValueError
        return harita[x]
    return f


CINS = secim({"k": 1, "kadin": 1, "e": 0, "erkek": 0})
EH = secim({"e": 1, "evet": 1, "h": 0, "hayir": 0})
BOY = (lambda v: 120 <= v <= 220, "Boyu santimetre yaz, ornek: 165")
KILO = (lambda v: 30 <= v <= 300, "Kiloyu kg yaz, ornek: 95")

if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Argumansiz calistirirsan sorulari tek tek sorar.")
    a.add_argument("--cinsiyet"); a.add_argument("--boy", type=sayi, help="cm"); a.add_argument("--kilo", type=sayi, help="kg")
    a.add_argument("--diyabet"); a.add_argument("--doz", type=sayi, help="mg: 0, 1.0 veya 2.4"); a.add_argument("--hafta", type=int, default=68)
    x = a.parse_args()
    try:
        kadin = CINS(x.cinsiyet) if x.cinsiyet else sor("Cinsiyet (kadin/erkek): ", CINS, lambda v: True, "kadin ya da erkek yaz")
        boy = x.boy if x.boy is not None else sor("Boy (cm): ", sayi, *BOY)
        kilo = x.kilo if x.kilo is not None else sor("Kilo (kg): ", sayi, *KILO)
        if not BOY[0](boy): sys.exit(BOY[1])
        if not KILO[0](kilo): sys.exit(KILO[1])
        diy = EH(x.diyabet) if x.diyabet else sor("Tip 2 diyabet var mi (evet/hayir): ", EH, lambda v: True, "evet ya da hayir yaz")
        doz_l = [0, 1.0, 2.4] if diy else [0, 2.4]
        yazi = " / ".join("0 (plasebo)" if d == 0 else str(d) for d in doz_l)
        doz = x.doz if x.doz is not None else sor(f"Haftalik doz, mg ({yazi}): ", sayi, lambda v: v in doz_l, f"STEP verisi olan dozlar: {yazi}")
    except ValueError: sys.exit("Cinsiyet icin kadin/erkek, diyabet icin evet/hayir yaz.")
    except (EOFError, KeyboardInterrupt): sys.exit("\nCikildi.")
    bmi = kilo / (boy / 100) ** 2
    print(f"\nBMI: {bmi:.1f}")
    try: r = tahmin(kadin, bmi, diy, doz, x.hafta)
    except ValueError as h: sys.exit(f"Tahmin verilemedi: {h}")
    kg = kilo * r["ortalama"] / 100
    print(f"{x.hafta}. haftada bu profildeki kisilerin ortalama kilo degisimi: %{r['ortalama']:.1f}  (yaklasik {kg:.0f} kg: {kilo:.0f} -> {kilo + kg:.0f})")
    print(f"10 kisiden 8'inin beklendigi aralik: %{r['alt80']:+.0f} ile %{r['ust80']:+.0f}")
    print(f"En az %5 kilo verme olasiligi: %{100*r['p5']:.0f}   en az %10: %{100*r['p10']:.0f}")
    print("SIMULASYONDUR: doz secimi veya tedavi karari icin kullanilamaz; karar hekimindir.")
