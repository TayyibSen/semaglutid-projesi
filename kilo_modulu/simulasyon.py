"""NHANES profilleri + STEP ozet sonuclari -> yari sentetik hasta verisi.

EGITIM AMACLIDIR. Kilo sonuclari SIMULEDIR; gercek hasta sonucu degildir,
doz onerisi icin kullanilamaz.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

KOK = Path(__file__).parent
HAFTALAR = np.array([4, 8, 12, 16, 20, 28, 36, 44, 52, 60, 68])

# --- Yayindan gelen etkiler -------------------------------------------------
# STEP 1 post hoc: kadin -18.4, erkek -12.9 (tedavide kalanlar; ortalama -16.9).
# Kalibrasyonumuz "in-trial" (-15.6) oldugu icin ayni oranla kucultulur.
CINSIYET_FARKI = (18.4 - 12.9) * 15.6 / 16.9
# STEP 1 post hoc (PMID 36876594): BMI<35 -16.2, BMI>=35 -14.0
BMI_ALTGRUP_FARKI = 16.2 - 14.0
# STEP 4: 20. haftada -10.6, 68. haftada -17.4 -> egrinin hizi
ORAN_20_68 = 10.6 / 17.4

# --- Bizim varsayimlarimiz (yayinda yok) ------------------------------------
OLCUM_GURULTUSU = 1.0        # ziyaretler arasi kilo oynamasi, yuzde puan
# 1) Diyabetlilerde cinsiyet ve BMI etkisi, ortalama etkiyle orantili kucultulur.
# 2) Plaseboda cinsiyet/BMI etkisi yok sayilir.
# 3) Kilo egrisinin sekli tum gruplarda aynidir.
# 4) Kisiden kisiye fark normal dagilir.


def egfr_hesapla(kreatinin, yas, kadin):
    """CKD-EPI 2021 (irksiz) denklemi. kreatinin mg/dL -> mL/dk/1.73 m2"""
    k = np.where(kadin == 1, .7, .9); a = np.where(kadin == 1, -.241, -.302); r = kreatinin / k
    return 142 * np.minimum(r, 1) ** a * np.maximum(r, 1) ** -1.2 * .9938 ** yas * np.where(kadin == 1, 1.012, 1)


def nhanes_oku(klasor=KOK / "veri", tanisiz_cikar=True):
    """Bes dosyayi birlestirir, uygun yetiskinleri secer; her adimda kisi sayisini tutar.
    tanisiz_cikar: 'diyabetim yok' deyip olculen HbA1c'si >=6.5 olanlari cikarir (STEP 1 olcutu)."""
    d = pd.read_sas(klasor / "P_DEMO.xpt", format="xport")
    b = pd.read_sas(klasor / "P_BMX.xpt", format="xport")
    q = pd.read_sas(klasor / "P_DIQ.xpt", format="xport")
    g = pd.read_sas(klasor / "P_GHB.xpt", format="xport")
    bk = pd.read_sas(klasor / "P_BIOPRO.xpt", format="xport")[["SEQN", "LBXSCR", "LBXSGL"]]
    m = d
    for x in (b, q, g, bk):
        m = m.merge(x, on="SEQN", how="left", validate="1:1")
    akis = [("NHANES 2017-Mart 2020, tum katilimcilar", len(m))]
    m = m[m.RIDAGEYR >= 18];                         akis.append(("18 yas ve ustu", len(m)))
    m = m[m[["BMXWT", "BMXHT", "BMXBMI"]].notna().all(axis=1)]
    akis.append(("Kilo, boy ve BMI olculmus", len(m)))
    m = m[m.RIDEXPRG != 1];                          akis.append(("Gebe degil", len(m)))
    m = m[m.DIQ010.isin([1, 2, 3])];                 akis.append(("Diyabet yaniti belli", len(m)))
    # Olasi tip 1: 30 yasindan once tani + insulin kullanimi
    tip1 = (m.DIQ010 == 1) & (m.DID040 < 30) & (m.DIQ050 == 1)
    m = m[~tip1];                                    akis.append(("Olasi tip 1 cikarildi", len(m)))
    diy = (m.DIQ010 == 1)
    # BMI 27-30 diyabetsizlerde ek hastalik sarti var; bu uc dosyada o bilgi yok, alinmadi.
    m = m[(m.BMXBMI >= 30) | (diy & (m.BMXBMI >= 27))]
    akis.append(("STEP BMI olcutu (>=30; diyabetlide >=27)", len(m)))
    if tanisiz_cikar:
        m = m[~((m.DIQ010 != 1) & (m.LBXGH >= 6.5))]
        akis.append(("Tanisi yok ama HbA1c >=6,5 olan cikarildi", len(m)))
    kadin = (m.RIAGENDR == 2).astype(int)
    evet_hayir = lambda s: s.map({1: 1.0, 2: 0.0})          # diger kodlar: bilinmiyor
    out = pd.DataFrame({
        "SEQN": m.SEQN.astype(int), "yas": m.RIDAGEYR.astype(int),
        "kadin": (m.RIAGENDR == 2).astype(int), "boy_cm": m.BMXHT, "kilo_kg": m.BMXWT,
        "bmi": m.BMXBMI, "diyabet": (m.DIQ010 == 1).astype(int), "agirlik": m.WTMECPRP,
        "hba1c": m.LBXGH, "glukoz": m.LBXSGL, "kreatinin": m.LBXSCR,
        "egfr": egfr_hesapla(m.LBXSCR, m.RIDAGEYR, kadin).round(1),
        "anket_hba1c": m.DIQ280.where(m.DIQ280.between(2, 20)),
        "insulin": evet_hayir(m.DIQ050), "retinopati": evet_hayir(m.DIQ080),
    }).reset_index(drop=True)
    return out, pd.DataFrame(akis, columns=["adim", "kisi"])


def step_ozet(klasor=KOK / "veri"):
    return pd.read_csv(klasor / "step_ozet.csv")


def step_agirligi(kisi, hedef):
    """NHANES kisilerini STEP katilimci profiline benzetir (entropi dengeleme)."""
    X = np.column_stack([
        kisi.yas, (kisi.yas - hedef.bas_yas_ort) ** 2, kisi.kadin,
        kisi.bmi, (kisi.bmi - hedef.bas_bmi_ort) ** 2]).astype(float)
    t = np.array([hedef.bas_yas_ort, hedef.bas_yas_ss ** 2, hedef.kadin_oran,
                  hedef.bas_bmi_ort, hedef.bas_bmi_ss ** 2])
    s = X.std(0); Z = (X - t) / s
    def f(l):
        a = Z @ l; k = a.max(); e = np.exp(a - k)
        return k + np.log(e.sum()), Z.T @ e / e.sum()
    r = minimize(f, np.zeros(5), jac=True, method="BFGS")
    w = np.exp(Z @ r.x - (Z @ r.x).max()); w /= w.sum()
    assert np.abs(w @ Z).max() < 1e-3, "STEP profiline dengelenemedi"
    return w


def kalibre_et(kisi, ozet):
    """Her (diyabet, doz) kolu icin: ort = kesisim + b_kadin*kadin + b_bmi*(bmi-37)."""
    kal = ozet[ozet.kullanim == "kalibrasyon"]
    # BMI egimi: STEP 1 profilinde alt grup farkini (2.2 puan) versin
    k0 = kisi[kisi.diyabet == 0]
    s1 = kal[(kal.calisma == "STEP1") & (kal.doz_mg == 2.4)].iloc[0]
    w = step_agirligi(k0, s1); az = (k0.bmi < 35).to_numpy()
    def fark(b):
        y = -CINSIYET_FARKI * k0.kadin.to_numpy() + b * k0.bmi.to_numpy()
        return np.average(y[~az], weights=w[~az]) - np.average(y[az], weights=w[az]) - BMI_ALTGRUP_FARKI
    b_bmi = brentq(fark, -2, 2)
    par = {}
    for _, r in kal.iterrows():
        g = kisi[kisi.diyabet == r.diyabet]
        w = step_agirligi(g, r)
        olcek = 0 if r.doz_mg == 0 else r.ort_degisim_yuzde / s1.ort_degisim_yuzde
        bk, bb = -CINSIYET_FARKI * olcek, b_bmi * olcek
        lin = bk * g.kadin + bb * (g.bmi - 37)
        aciklanan = np.average((lin - np.average(lin, weights=w)) ** 2, weights=w)
        par[(int(r.diyabet), float(r.doz_mg))] = dict(
            kesisim=r.ort_degisim_yuzde - np.average(lin, weights=w), b_kadin=bk, b_bmi=bb,
            ss_kisi=np.sqrt(r.ss_degisim ** 2 - aciklanan - OLCUM_GURULTUSU ** 2))
    return par


TAU = brentq(lambda t: (1 - np.exp(-20 / t)) / (1 - np.exp(-68 / t)) - ORAN_20_68, 3, 200)
def egri(hafta):
    return (1 - np.exp(-np.asarray(hafta, float) / TAU)) / (1 - np.exp(-68 / TAU))


def beklenen(df, par):
    p = pd.DataFrame([par[(int(d), float(z))] for d, z in zip(df.diyabet, df.doz_mg)], index=df.index)
    return p.kesisim + p.b_kadin * df.kadin + p.b_bmi * (df.bmi - 37), p.ss_kisi


def simule_et(df, par, rng):
    """df: diyabet, doz_mg, kadin, bmi. Kisi duzeyi gercek etki + 68. hafta olcumu."""
    df = df.copy()
    mu, ss = beklenen(df, par)
    df["_etki"] = mu + ss * rng.standard_normal(len(df))
    df["degisim_68"] = df._etki + rng.normal(0, OLCUM_GURULTUSU, len(df))
    return df


def ziyaretler(df, rng):
    """Uzun format: her kisi icin 11 ziyaret."""
    u = df.loc[df.index.repeat(len(HAFTALAR))].reset_index(drop=True)
    u["hafta"] = np.tile(HAFTALAR, len(df))
    u["degisim"] = u._etki * egri(u.hafta) + rng.normal(0, OLCUM_GURULTUSU, len(u))
    u.loc[u.hafta == 68, "degisim"] = u.loc[u.hafta == 68, "degisim_68"]
    return u


def kollara_ata(kisi, rng):
    """Klinik calismadaki gibi rastgele atama. Diyabetsizlerde 1,0 mg STEP verisi yok."""
    df = kisi.copy(); df["doz_mg"] = 0.0
    for d, dozlar in ((0, [0, 2.4]), (1, [0, 1.0, 2.4])):
        i = df.index[df.diyabet == d].to_numpy()
        df.loc[i, "doz_mg"] = rng.permutation(np.resize(np.array(dozlar, float), len(i)))
    return df
