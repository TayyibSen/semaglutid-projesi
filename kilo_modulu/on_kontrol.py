"""Semaglutid (Ozempic) on kontrol: prospektuse dayali UYARI sistemi.

Kural tabanlidir, yapay zeka degildir. "Kullanilabilir" ONAYI VERMEZ: yalnizca bilinen
engelleri ve hekimin bakmasi gereken durumlari isaretler. Egitim amaclidir.

Calistirma:  python on_kontrol.py     (bilmedigin soruda Enter'a bas)
Kaynaklar :  [FDA] ABD prospektusu, DailyMed setid adec4fd2-6858-4c99-91d4-531f5f2a2d79
             [EMA] AB urun bilgisi (SmPC), Ozempic
             [GENEL] prospektuste yok; yaygin klinik esik, bizim ekledigimiz kural
"""
from tahmin import sayi, EH

ENGEL, HEKIM, BILGI = "ENGEL", "HEKIM", "BILGI"

# alan, soru, tur
SORULAR = [
    ("yas", "Yas", "sayi"),
    ("mtk", "Kendisinde/ailesinde meduller tiroid kanseri ya da MEN 2 var mi", "eh"),
    ("alerji", "Semaglutide ciddi alerji oldu mu", "eh"),
    ("gebe", "Gebelik var mi / kanda beta-hCG pozitif mi", "eh"),
    ("gebelik_plani", "2 ay icinde gebelik plani var mi", "eh"),
    ("emzirme", "Emziriyor mu", "eh"),
    ("tip1", "Tip 1 diyabet var mi", "eh"),
    ("pankreatit", "Pankreatit gecirdi mi", "eh"),
    ("gastroparezi", "Agir mide bosalma sorunu (gastroparezi) var mi", "eh"),
    ("nyha4", "Ileri kalp yetmezligi (NYHA IV) var mi", "eh"),
    ("retinopati", "Diyabete bagli goz hasari (retinopati) var mi", "eh"),
    ("insulin_su", "Insulin ya da sulfonilure kullaniyor mu", "eh"),
    ("tip2", "Tip 2 diyabet tanisi var mi", "eh"),
    ("hba1c", "KAN: HbA1c (%)", "sayi"),
    ("egfr", "KAN: eGFR (mL/dk/1.73m2)", "sayi"),
    ("kalsitonin", "KAN: Kalsitonin (ng/L = pg/mL)", "sayi"),
    ("lipaz", "KAN: Lipaz (U/L)", "sayi"),
    ("lipaz_ust", "KAN: Raporda yazan lipaz UST SINIRI (U/L)", "sayi"),
]
ARALIK = {"yas": (0, 120), "hba1c": (3, 20), "egfr": (1, 200), "kalsitonin": (0, 100000), "lipaz": (0, 50000), "lipaz_ust": (10, 1000)}
ZORUNLU = ["yas", "mtk", "alerji", "gebe", "tip1", "pankreatit", "gastroparezi", "nyha4"]   # bilinmiyorsa sonuc "eksik"


def degerlendir(h):
    """h: alan -> deger (bilinmeyen None). (duzey, mesaj, kaynak) listesi doner."""
    g = h.get; b = []
    def ekle(kosul, duzey, mesaj, kaynak):
        if kosul: b.append((duzey, mesaj, kaynak))
    ekle(g("mtk"), ENGEL, "Meduller tiroid kanseri / MEN 2 oykusu", "FDA: kontrendikasyon")
    ekle(g("alerji"), ENGEL, "Semaglutide ciddi alerji", "FDA ve EMA: kontrendikasyon")
    ekle(g("gebe"), ENGEL, "Gebelik", "EMA: gebelikte kullanilmamali (FDA: yalniz yarar riski asarsa)")
    ekle(g("emzirme"), ENGEL, "Emzirme", "EMA: kullanilmamali")
    ekle(g("tip1"), ENGEL, "Tip 1 diyabet", "EMA: kullanilmamali")
    ekle(g("yas") is not None and g("yas") < 18, HEKIM, "18 yas alti: guvenlilik ve etkinlik gosterilmemis", "FDA ve EMA")
    ekle(g("gebelik_plani"), HEKIM, "Planlanan gebelikten en az 2 ay once birakilmali", "FDA ve EMA")
    ekle(g("pankreatit"), HEKIM, "Pankreatit oykusu", "EMA: dikkatli kullan")
    ekle(g("gastroparezi"), HEKIM, "Agir gastroparezi: onerilmiyor", "FDA")
    ekle(g("nyha4"), HEKIM, "NYHA IV kalp yetmezligi: onerilmiyor", "EMA")
    ekle(g("retinopati"), HEKIM, "Retinopati: goz takibi gerekir", "FDA ve EMA")
    ekle(g("insulin_su"), HEKIM, "Insulin/sulfonilure ile dusuk seker riski; o ilacin dozu gozden gecirilir", "FDA ve EMA")
    # --- kan degerleri ---
    k = g("kalsitonin")
    ekle(k is not None and k > 50, HEKIM, f"Kalsitonin {k} ng/L: meduller tiroid kanserinde genelde >50 gorulur, once arastirilmali", "FDA 5.1")
    ekle(k is not None and 10 < k <= 50, HEKIM, f"Kalsitonin {k} ng/L: yuksek olabilir, laboratuvar sinirina gore degerlendirilmeli", "FDA 5.1 (yuksekse arastir); 10 siniri GENEL")
    e = g("egfr")
    ekle(e is not None and e < 15, HEKIM, f"eGFR {e}: son donem bobrek hastaligi duzeyi, deneyim sinirli", "EMA; 15 siniri GENEL. FDA: doz ayari onerilmiyor")
    ekle(e is not None and 15 <= e < 60, BILGI, f"eGFR {e}: tek basina engel degil; kusma/ishalde sivi kaybi bobregi bozabilir", "FDA ve EMA; 60 siniri GENEL")
    l, u = g("lipaz"), g("lipaz_ust")
    if l is not None and u:
        ekle(l >= 3 * u, HEKIM, f"Lipaz ust sinirin {l/u:.1f} kati: pankreatit acisindan degerlendirilmeli", "GENEL (3 kat kurali; karin agrisiyla birlikte)")
        ekle(u < l < 3 * u, BILGI, f"Lipaz ust sinirin {l/u:.1f} kati: tek basina engel degil", "FDA: ilac lipazi zaten ortalama %22 yukseltiyor")
    elif l is not None:
        ekle(True, BILGI, "Lipaz degerlendirilemedi: rapordaki ust siniri da gir", "GENEL")
    a = g("hba1c")
    ekle(a is not None and a >= 6.5 and g("tip2") is False and not g("tip1"), HEKIM, f"HbA1c %{a}: diyabet duzeyinde ama tani yok, once tani netlesmeli", "GENEL (tani esigi 6.5)")
    ekle(a is not None and a < 6.5 and g("tip2") is False, BILGI, "Tip 2 diyabet yok: Ozempic'in onayli kullanimi tip 2 diyabettir", "EMA")
    return b


def sonuc(h):
    b = degerlendir(h); d = {x[0] for x in b}; eksik = [a for a in ZORUNLU if h.get(a) is None]
    if ENGEL in d: s = "KULLANILMAMALI: prospektuste engel var"
    elif HEKIM in d: s = "HEKIM DEGERLENDIRMELI"
    elif eksik: s = "KARAR VERILEMEZ: temel bilgi eksik"
    else: s = "GIRILEN BILGILERDE ENGEL BULUNMADI (kullanilabilir demek degildir)"
    return s, b, eksik


def oku(soru, tur, alan):
    while True:
        x = input(soru + (" (evet/hayir): " if tur == "eh" else ": ")).strip()
        if x == "": return None
        try:
            if tur == "eh": return bool(EH(x))
            v = sayi(x); lo, hi = ARALIK[alan]
            if lo <= v <= hi: return v
            print(f"  -> {lo}-{hi} arasinda olmali; birimi kontrol et")
        except ValueError: print("  -> anlasilmadi; bilmiyorsan Enter'a bas")


if __name__ == "__main__":
    print("Semaglutid on kontrol (egitim amacli). Bilmedigin soruda Enter'a bas.\n")
    try: h = {a: oku(s, t, a) for a, s, t in SORULAR}
    except (EOFError, KeyboardInterrupt): raise SystemExit("\nCikildi.")
    s, b, eksik = sonuc(h)
    print("\nSONUC:", s)
    for duzey in (ENGEL, HEKIM, BILGI):
        for d, m, k in b:
            if d == duzey: print(f"  [{d}] {m}\n          kaynak: {k}")
    if eksik:
        ad = {a: q for a, q, _ in SORULAR}; print("  Yanitlanmayan temel sorular:"); [print("   -", ad[a]) for a in eksik]
    print("\nBu bir uyari listesidir, recete karari degildir. Karari hekim verir.")
