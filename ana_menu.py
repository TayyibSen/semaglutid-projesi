"""Semaglutid projesi: tek giris noktasi.   Calistirma:  python ana_menu.py

EGITIM AMACLIDIR. Tedavi, doz veya recete karari icin kullanilamaz; karar hekimindir.
"""
import json, subprocess, sys
from pathlib import Path

KOK = Path(__file__).parent
KILO, ISTAH, MAKALE = KOK / "kilo_modulu", KOK / "istah_modulu", KOK / "makale_modulu"
sys.path.insert(0, str(KILO)); sys.path.insert(1, str(MAKALE))

from on_kontrol import SORULAR, ENGEL, HEKIM, BILGI, oku, sonuc          # noqa: E402
from tahmin import tahmin, sor, sayi, CINS, EH, BOY, KILO as KILO_KURAL  # noqa: E402

UYARI = "Simulasyondur; tedavi karari icin kullanilamaz. Karar hekimindir."


def kilo_tahmini(diyabet=None):
    kadin = sor("Cinsiyet (kadin/erkek): ", CINS, lambda v: True, "kadin ya da erkek yaz")
    boy = sor("Boy (cm): ", sayi, *BOY)
    kilo = sor("Kilo (kg): ", sayi, *KILO_KURAL)
    if diyabet is None:
        diyabet = sor("Tip 2 diyabet var mi (evet/hayir): ", EH, lambda v: True, "evet ya da hayir yaz")
    dozlar = [0, 1.0, 2.4] if diyabet else [0, 2.4]
    yazi = " / ".join("0 (plasebo)" if d == 0 else str(d) for d in dozlar)
    doz = sor(f"Haftalik doz, mg ({yazi}): ", sayi, lambda v: v in dozlar, f"STEP verisi olan dozlar: {yazi}")
    bmi = kilo / (boy / 100) ** 2
    print(f"\nBMI: {bmi:.1f}")
    try:
        r = tahmin(kadin, bmi, diyabet, doz)
    except ValueError as h:
        print("Tahmin verilemedi:", h); return diyabet, boy, kilo
    kg = kilo * r["ortalama"] / 100
    print(f"68. haftada bu profildeki kisilerin ortalama kilo degisimi: %{r['ortalama']:.1f}"
          f"  (yaklasik {kg:.0f} kg: {kilo:.0f} -> {kilo + kg:.0f})")
    print(f"10 kisiden 8'inin beklendigi aralik: %{r['alt80']:+.0f} ile %{r['ust80']:+.0f}")
    print(f"En az %5 kilo verme olasiligi: %{100 * r['p5']:.0f}   en az %10: %{100 * r['p10']:.0f}")
    print(UYARI)
    return diyabet, boy, kilo


def hasta_degerlendir():
    print("\n--- 1. Adim: On kontrol (bilmedigin soruda Enter'a bas) ---")
    h = {a: oku(s, t, a) for a, s, t in SORULAR}
    karar, bulgular, eksik = sonuc(h)
    print("\nON KONTROL:", karar)
    for duzey in (ENGEL, HEKIM, BILGI):
        for d, m, k in bulgular:
            if d == duzey:
                print(f"  [{d}] {m}\n          kaynak: {k}")
    if eksik:
        ad = {a: q for a, q, _ in SORULAR}
        print("  Yanitlanmayan temel sorular:", "; ".join(ad[a] for a in eksik))
    if any(d == ENGEL for d, _, _ in bulgular):
        print("\nProspektuste engel oldugu icin kilo tahmini gosterilmiyor.")
        return
    if any(d == HEKIM for d, _, _ in bulgular) or eksik:
        print("\nNot: Asagidaki tahmin, hekim degerlendirmesi veya eksik bilgi tamamlanmadan yorumlanmamali.")
    print("\n--- 2. Adim: Kilo tahmini ---")
    diyabet = None if h.get("tip2") is None else bool(h["tip2"])
    diyabet, boy, kilo = kilo_tahmini(diyabet)
    if sor("\nHaftalik doz takvimiyle dijital igneyi de gormek ister misin (evet/hayir): ", EH, lambda v: True, "evet ya da hayir yaz"):
        dijital_igne(diyabet, boy, kilo, h.get("hba1c"))


def dijital_igne(diyabet=None, boy=None, kilo=None, hba1c=None):
    if not (MAKALE / "cikti" / "parametreler.npz").exists():
        print("Makale modeli henuz ogrenilmemis; once 6. secenegi calistir."); return
    import igne
    igne.etkilesimli(diyabet, boy, kilo, hba1c)


def makale_ogren():
    print("Makale modeli ogreniliyor ve dogrulaniyor (yaklasik 2 dakika)...")
    subprocess.run([sys.executable, "calistir.py"], cwd=MAKALE, check=False)
    print(f"Sonuclar: {MAKALE / 'cikti'}")


def analiz_calistir():
    print("Kilo modulu analizi calisiyor (yaklasik 1-2 dakika)...")
    subprocess.run([sys.executable, "calistir.py"], cwd=KILO, check=False)
    print(f"Sonuclar: {KILO / 'cikti'}")


def istah_sonuclari():
    import pandas as pd
    pd.set_option("display.width", 160)
    cpu = ISTAH / "cikti_cpu"
    if (cpu / "sizinti.csv").exists():
        print("--- CPU analizi (gercek veri, CSV ozellikleri) ---")
        r = json.load(open(cpu / "veri_raporu.json"))
        print(f"Yemek {r['yemek']}, esya {r['esya']}; asiri uc kalori {r['kalori_asiri_uc']}; kopya gorsel {r['piksel_kopyasi_olan_gorsel']}")
        print("\nIstek puani (20 bolme ortalamasi):\n", pd.read_csv(cpu / "gorev2_istek_puani.csv").to_string(index=False))
        print("\nVeri sizintisi:\n", pd.read_csv(cpu / "sizinti.csv").to_string(index=False))
    c = ISTAH / "cikti"
    if not (c / "gorev2_istek_puani.csv").exists():
        print("\nDerin ag sonuclari yok. istah_modulu/istah_colab.ipynb dosyasini Colab'da (GPU) calistir;\n"
              "sonuclar Drive'daki istah_modulu/cikti klasorune yazilir. O klasoru buraya kopyalayinca burada gorunur.")
        return
    print("\n--- Colab analizi (derin ag oznitelikleri) ---")
    if (c / "veri_raporu.json").exists():
        print("Veri ve anomali:", json.load(open(c / "veri_raporu.json")))
    print("\nGorev 1 (yemek mi esya mi):\n", pd.read_csv(c / "gorev1_siniflandirma.csv").round(3).to_string(index=False))
    print("\nGorev 2 (istek puani):\n", pd.read_csv(c / "gorev2_istek_puani.csv").fillna("").round(3).to_string(index=False))
    if (c / "test_tahminleri.csv").exists():
        print("\nOrnek test tahminleri (SENARYO sutunlari olcum degildir):\n",
              pd.read_csv(c / "test_tahminleri.csv").head(8).to_string(index=False))


MENU = [("Hasta degerlendir (on kontrol -> kilo tahmini)", hasta_degerlendir),
        ("Yalniz kilo tahmini", kilo_tahmini),
        ("Kilo modulu analizini bastan calistir", analiz_calistir),
        ("Istah modulu sonuclarini goster", istah_sonuclari),
        ("Dijital igne: doz takvimiyle haftalik kilo ve HbA1c (makale modeli)", dijital_igne),
        ("Makale modelini bastan ogren ve dogrula", makale_ogren)]

if __name__ == "__main__":
    print("SEMAGLUTID PROJESI (egitim amacli)")
    try:
        while True:
            print()
            for i, (ad, _) in enumerate(MENU, 1):
                print(f"  {i}) {ad}")
            print("  0) Cikis")
            s = input("Secim: ").strip()
            if s == "0":
                break
            if s.isdigit() and 1 <= int(s) <= len(MENU):
                MENU[int(s) - 1][1]()
            else:
                print("  -> 0 ile", len(MENU), "arasinda bir sayi yaz")
    except (EOFError, KeyboardInterrupt):
        print("\nCikildi.")
