"""Dijital igne: makale verisinden ogrenen semaglutid doz -> ilac duzeyi -> etki modeli.

EGITIM AMACLIDIR. Grup ortalamasi verir; kisiye ozel tedavi veya doz karari icin kullanilamaz.

1) Ilac duzeyi (farmakokinetik): haftada bir enjeksiyon, yari omur ~1 hafta (Ozempic prospektusu 12.3).
   Gunluk hesaplanir; "doz esdegeri" olarak verilir: ayni dozu uzun sure alan birinde ortalama duzey = o doz.
2) Etki (farmakodinamik): ilac duzeyi -> Emax egrisi -> hedef kilo ve HbA1c degisimi.
   Vucut hedefe hemen degil, haftalik bir hizla (k) yaklasir. Ilac birakilinca hedef plasebo duzeyine doner.
3) Parametreler makale tablosundaki 37 koldan agirlikli en kucuk kareler ile OGRENILIR.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

KOK = Path(__file__).parent
YARI_OMUR_GUN = 7.0
SS_KILO, SS_A1C = 6.0, 1.0          # kol icindeki tipik standart sapma (agirlik icin)

# ------------------------------------------------------------------ doz takvimleri
def takvim(ad, hedef, hafta, birakma=None, atlanan=()):
    """Haftalik doz listesi (mg). ad: yok | sabit | ozempic | wegovy | faz2_08E | faz2_16E | liste"""
    d = np.zeros(int(hafta))
    if ad == "yok" or hedef == 0:
        pass
    elif ad == "sabit":
        d[:] = hedef
    elif ad in ("ozempic", "wegovy"):
        basamak = [0.25, 0.5, 1.0, 2.0] if ad == "ozempic" else [0.25, 0.5, 1.0, 1.7, 2.4]
        b = [x for x in basamak if x < hedef] + [hedef]
        for i in range(len(d)):
            d[i] = b[min(i // 4, len(b) - 1)]
    elif ad == "faz2_08E":
        d[:] = hedef; d[0] = 0.4
    elif ad == "faz2_16E":
        d[:] = hedef; d[0], d[1:2] = 0.4, 0.8
    else:
        raise ValueError(ad)
    if birakma is not None and not pd.isna(birakma):
        d[int(birakma):] = 0
    for a in atlanan:
        if 0 <= a < len(d):
            d[a] = 0
    return d


def ilac_duzeyi(dozlar):
    """Haftalik dozlardan haftalik ortalama ilac duzeyi (doz esdegeri, mg)."""
    gun = len(dozlar) * 7
    f = 0.5 ** (1 / YARI_OMUR_GUN); A = 0.0; c = np.zeros(gun)
    for t in range(gun):
        if t % 7 == 0:
            A += dozlar[t // 7]
        c[t] = A
        A *= f
    c *= np.log(2) / 7 * YARI_OMUR_GUN            # uzun sure ayni dozda ortalama = doz
    return c.reshape(-1, 7).mean(1)


# ------------------------------------------------------------------ veri
def veri_oku(yol=KOK / "makale_verisi.csv"):
    d = pd.read_csv(yol)
    d["kilo_hedef"] = d.kilo_yuzde.fillna(100 * d.kilo_kg / d.bas_kilo)     # kg -> % (yaklasik)
    d["kilo_birimi"] = np.where(d.kilo_yuzde.notna(), "yuzde (makale)", "kg'dan cevrildi")
    oran = (d.bas_bmi / d.bas_kilo).groupby(d.diyabet).median()
    eksik = d.bas_bmi.isna()
    d.loc[eksik, "bas_bmi"] = (d.bas_kilo * d.diyabet.map(oran))[eksik].round(1)
    d.loc[eksik, "bas_bmi_kaynak"] = "kilodan tahmin"
    d["_C"] = [ilac_duzeyi(takvim(r.takvim, r.doz_mg, r.hafta, r.birakma_haftasi)) for r in d.itertuples()]
    return d


# ------------------------------------------------------------------ model
PROGRAM = {"standart": 0, "yasam tarzi": 1, "yogun program": 2}
K_AD = ["Emax_kilo", "EC50_kilo", "hiz_kilo", "plasebo_standart", "plasebo_yasam", "plasebo_yogun", "diyabet_azaltma", "bmi_egimi"]
A_AD = ["Emax_hba1c", "EC50_hba1c", "hiz_hba1c", "plasebo_hba1c", "bas_hba1c_egimi"]
K_BAS = np.array([18, 0.8, 0.10, -1.0, -3.0, -6.0, 0.4, 0.0]); K_ALT = [1, .02, .01, -6, -10, -15, 0, -.1]; K_UST = [40, 10, 1.0, 3, 3, 3, .9, .1]
# HbA1c hizi veriden belirlenemiyor (en erken olcum 12. hafta): VARSAYIM olarak sabit, yarilanma ~4 hafta
# (HbA1c son 2-3 ayin ortalama sekerini yansitir). Dar sinirla sabitlenir.
HBA1C_HIZ = np.log(2) / 4
A_BAS = np.array([1.8, 0.3, HBA1C_HIZ, -0.2, 0.3]); A_ALT = [.2, .005, HBA1C_HIZ - 1e-6, -1.5, -1]; A_UST = [4, 10, HBA1C_HIZ + 1e-6, 1, 2]


def _seyir(C, hedef_fn, hiz):
    """Haftalik adim: W <- W + (1 - e^-k)(hedef - W). C: (kol, hafta)."""
    W = np.zeros(C.shape[0]); a = 1 - np.exp(-hiz); yol = np.zeros_like(C)
    for w in range(C.shape[1]):
        W = W + a * (hedef_fn(C[:, w]) - W); yol[:, w] = W
    return yol


def kilo_hedefi(p, C, diyabet, bmi, program):
    Em, EC, _, ps, pl, pi, dm, b = p
    plasebo = np.select([program == 0, program == 1], [ps, pl], pi)
    return plasebo - Em * C / (EC + C) * (1 - dm * diyabet) * np.exp(b * (bmi - 35))


def hba1c_hedefi(p, C, a1c0):
    Em, EC, _, pa, c = p
    return pa - Em * C / (EC + C) * np.maximum(1 + c * (a1c0 - 8.2), 0.1)


def _matris(d):
    H = int(d.hafta.max()); C = np.zeros((len(d), H))
    for i, c in enumerate(d._C): C[i, :len(c)] = c
    return C


def tahmin_et(d, pk=None, pa=None):
    C = _matris(d); son = d.hafta.to_numpy().astype(int) - 1; i = np.arange(len(d)); out = {}
    if pk is not None:
        dm, bmi, pr = d.diyabet.to_numpy(), d.bas_bmi.to_numpy(), d.program.map(PROGRAM).to_numpy()
        out["kilo"] = _seyir(C, lambda c: kilo_hedefi(pk, c, dm, bmi, pr), pk[2])[i, son]
    if pa is not None:
        a0 = d.bas_hba1c.fillna(8.2).to_numpy()
        out["hba1c"] = _seyir(C, lambda c: hba1c_hedefi(pa, c, a0), pa[2])[i, son]
    return out


def ogren(d):
    """Iki model ayri ogrenilir. Agirlik: sqrt(n) / tipik SS (kol ortalamasinin standart hatasi)."""
    k = d[d.kilo_hedef.notna()]; a = d[d.hba1c_degisim.notna()]
    wk, wa = np.sqrt(k.n) / SS_KILO, np.sqrt(a.n) / SS_A1C
    pk = least_squares(lambda p: (tahmin_et(k, pk=p)["kilo"] - k.kilo_hedef) * wk, K_BAS, bounds=(K_ALT, K_UST)).x
    pa = None
    if len(a) >= len(A_BAS) and a.diyabet.all():
        pa = least_squares(lambda p: (tahmin_et(a, pa=p)["hba1c"] - a.hba1c_degisim) * wa, A_BAS, bounds=(A_ALT, A_UST)).x
    return pk, pa


# ------------------------------------------------------------------ kullanici simulasyonu
def _seyir_toplu(T, hiz):
    """_seyir'in parametre setleri boyunca vektorlenmis hali. T: (set, hafta) hedef, hiz: (set,)."""
    a = 1 - np.exp(-np.asarray(hiz, float)); W = np.zeros(T.shape[0]); yol = np.empty_like(T)
    for w in range(T.shape[1]):
        W = W + a * (T[:, w] - W); yol[:, w] = W
    return yol


def simule_et(pk, pa, dozlar, diyabet, bmi, bas_hba1c=8.2, program="standart"):
    """Tek profil, haftalik seyir. pk/pa tek parametre seti ya da (n, p) bootstrap dizisi olabilir.
    Butun parametre setleri tek seferde hesaplanir (eskiden her set icin ayri dongu vardi)."""
    C = ilac_duzeyi(np.asarray(dozlar, float))[None, :]
    P = np.atleast_2d(pk)
    Em, EC, k, b = (P[:, i, None] for i in (0, 1, 2, 7))
    plasebo, dm = P[:, 3 + PROGRAM[program], None], P[:, 6, None]
    T = plasebo - Em * C / (EC + C) * (1 - dm * diyabet) * np.exp(b * (bmi - 35))
    sonuc = dict(hafta=np.arange(1, len(dozlar) + 1), doz=np.asarray(dozlar), ilac_duzeyi=C[0],
                 kilo=_seyir_toplu(T, P[:, 2]))
    if diyabet and pa is not None:
        A = np.atleast_2d(pa)
        Ea, ECa, pa0, c = (A[:, i, None] for i in (0, 1, 3, 4))
        Ta = pa0 - Ea * C / (ECa + C) * np.maximum(1 + c * (bas_hba1c - 8.2), 0.1)
        sonuc["hba1c"] = _seyir_toplu(Ta, A[:, 2])
    return sonuc


def parametreleri_kaydet(pk, pa, boot_k, boot_a, yol=KOK / "cikti" / "parametreler.npz"):
    np.savez(yol, pk=pk, pa=pa if pa is not None else np.full(len(A_BAS), np.nan), boot_k=boot_k, boot_a=boot_a)


def parametreleri_yukle(yol=KOK / "cikti" / "parametreler.npz"):
    z = np.load(yol)
    return z["pk"], z["pa"], z["boot_k"], z["boot_a"]
