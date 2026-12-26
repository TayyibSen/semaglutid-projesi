"""Az temsil edilen gruplar icin SENTETIK profil uretimi (yumusatilmis bootstrap).

Her sentetik kisi bir gercek kisiden (kaynak_SEQN) kucuk oynamalarla turetilir; grubun ortalamasi ve
degiskenler arasi iliskisi korunur. Bu yontem yeni bilgi URETMEZ, yalnizca var olani cogaltir.
"""
import warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
import simulasyon as s

GRUPLAR = {
    "Diyabetli, 30 yas alti":  lambda k: (k.diyabet == 1) & (k.yas < 30),
    "Diyabetli, 30-44 yas":    lambda k: (k.diyabet == 1) & k.yas.between(30, 44),
    "Diyabetli, BMI 45-50":    lambda k: (k.diyabet == 1) & (k.bmi >= 45) & (k.bmi < 50),
    "Diyabetli, BMI 50+":      lambda k: (k.diyabet == 1) & (k.bmi >= 50),
    "eGFR 15 alti":            lambda k: k.egfr < 15,
}
HEDEF, KAT = 200, 5          # grup basina hedef; gercek kisinin en fazla 5 kati uretilir
LOG = ["kilo_kg", "hba1c", "egfr"]; SUT = ["yas", "boy_cm"] + LOG
SINIR = dict(yas=(18, 80), boy_cm=(120, 220), kilo_kg=(30, 300), hba1c=(3.5, 17), egfr=(2, 150))


def uret(k, rng, h=.35, hedef=HEDEF):
    """k icindeki zayif gruplari cogaltir. Kosul disina tasan adaylar atilip yeniden cekilir."""
    parca = []
    for ad, kosul in GRUPLAR.items():
        g = k[kosul(k)].dropna(subset=SUT)
        n = max(min(hedef - len(g), KAT * len(g)), 0)
        if len(g) < 5 or n == 0: continue
        X = g[SUT].copy(); X[LOG] = np.log(X[LOG]); X = X.to_numpy(float); o = X.mean(0)
        L = np.linalg.cholesky(np.cov(X.T) + 1e-9 * np.eye(len(SUT)))
        al = []
        while sum(map(len, al)) < n:
            i = rng.integers(len(g), size=4 * n)
            z = o + (X[i] - o + h * rng.standard_normal((4 * n, len(SUT))) @ L.T) / np.sqrt(1 + h * h)
            y = pd.DataFrame(z, columns=SUT); y[LOG] = np.exp(y[LOG])
            y["yas"] = y.yas.round(); y[["boy_cm", "kilo_kg", "hba1c", "egfr"]] = y[["boy_cm", "kilo_kg", "hba1c", "egfr"]].round(1)
            y["bmi"] = (y.kilo_kg / (y.boy_cm / 100) ** 2).round(1)
            for c in ("kadin", "diyabet", "SEQN"): y[c] = g[c].to_numpy()[i]
            if "doz_mg" in g: y["doz_mg"], y["_kaynak_sonuc"] = g.doz_mg.to_numpy()[i], g.degisim_68.to_numpy()[i]
            tamam = kosul(y) & (y.bmi >= np.where(y.diyabet == 1, 27, 30))
            tamam &= ~((y.diyabet == 0) & (y.hba1c >= 6.5))
            for c, (a, b) in SINIR.items(): tamam &= y[c].between(a, b)
            al.append(y[tamam])
        parca.append(pd.concat(al).head(n).assign(grup=ad))
    if not parca: return pd.DataFrame()
    return pd.concat(parca, ignore_index=True).rename(columns={"SEQN": "kaynak_SEQN"})


def kalite(k, y):
    r = []
    for ad, kosul in GRUPLAR.items():
        g, z = k[kosul(k)].dropna(subset=SUT), y[y.grup == ad]
        d = dict(grup=ad, gercek=int(kosul(k).sum()), sentetik=len(z), kat=round(len(z) / len(g), 1))
        for c in ("yas", "bmi", "hba1c", "egfr"): d[c + "_ort (gercek|sentetik)"] = f"{g[c].mean():.1f} | {z[c].mean():.1f}"
        d["bmi_ss (gercek|sentetik)"] = f"{g.bmi.std():.1f} | {z.bmi.std():.1f}"
        d["birebir_kopya"] = len(z.merge(g, on=SUT)); r.append(d)
    return pd.DataFrame(r)


def deney(kisi, par, tekrar=30):
    """Yalniz egitim verisi cogaltilir; test her zaman gercek NHANES profilleri (sonuclar simule)."""
    from calistir import OZ, etkilesim
    zayif = lambda d: np.any([f(d) for a, f in GRUPLAR.items() if "50+" not in a], axis=0) & (d.bmi < 50).to_numpy()
    r = []
    for t in range(tekrar):
        rng = np.random.default_rng(4000 + t)
        v = s.simule_et(s.kollara_ata(kisi, rng), par, rng)
        tr, te = next(GroupShuffleSplit(1, test_size=.25, random_state=t).split(v, groups=v.SEQN)); a, b = v.iloc[tr], v.iloc[te]
        c = uret(a, rng); c = c[c.bmi < 50]
        A = c.assign(degisim_68=c._kaynak_sonuc)                       # sonuc kaynaktan kopya: yeni bilgi yok
        B = s.simule_et(c, par, rng)                                   # sonuc formulden: dairesel
        z = zayif(b); dogru = s.beklenen(b, par)[0].to_numpy()
        for ad, e in (("Yalniz gercek profiller", a), ("+ sentetik (sonuc kaynaktan)", pd.concat([a, A])), ("+ sentetik (sonuc formulden)", pd.concat([a, B]))):
            for m, p in (("Dogrusal", LinearRegression(fit_intercept=False).fit(etkilesim(e), e.degisim_68).predict(etkilesim(b))),
                         ("Gradient boosting", HistGradientBoostingRegressor(max_depth=3, learning_rate=.05, max_iter=150, min_samples_leaf=40, random_state=t).fit(e[OZ], e.degisim_68).predict(b[OZ]))):
                h = p - dogru
                r.append(dict(egitim=ad, model=m, hata_zayif=np.sqrt((h[z] ** 2).mean()), hata_digerleri=np.sqrt((h[~z] ** 2).mean())))
    d = pd.DataFrame(r); d["tekrar"] = np.repeat(np.arange(tekrar), 6)
    ozet = d.groupby(["model", "egitim"], sort=False)[["hata_zayif", "hata_digerleri"]].mean().round(2).reset_index()
    p = d.pivot(index="tekrar", columns=["model", "egitim"], values="hata_zayif"); f = []
    for m, e in zip(ozet.model, ozet.egitim):
        x = p[(m, e)] - p[(m, "Yalniz gercek profiller")]; f.append(f"{x.mean():+.2f} ± {1.96 * x.std() / np.sqrt(tekrar):.2f}")
    ozet["zayifta_fark (%95 GA)"] = f
    return ozet


def sizinti(kisi, par, tekrar=20):
    """Klasik hata: once cogalt, sonra rastgele bol. Kaynagi testte olan kopya egitime sizar."""
    from sklearn.ensemble import RandomForestRegressor
    from calistir import OZ
    r = []
    for t in range(tekrar):
        rng = np.random.default_rng(5000 + t); v = s.simule_et(s.kollara_ata(kisi, rng), par, rng)
        c = uret(v, rng); c = c[c.bmi < 50].assign(degisim_68=lambda x: x._kaynak_sonuc, SEQN=lambda x: x.kaynak_SEQN)
        w = v[v.SEQN.isin(c.SEQN) & (v.bmi < 50)]; u = pd.concat([w, c], ignore_index=True)
        for ad, bol, g in (("Kaynak kisiye gore ayrim (dogru)", GroupShuffleSplit, u.SEQN), ("Once cogalt, sonra rastgele bol (sizinti)", ShuffleSplit, None)):
            tr, te = next(bol(1, test_size=.25, random_state=t).split(u, groups=g))
            m = RandomForestRegressor(100, min_samples_leaf=2, n_jobs=-1, random_state=t).fit(u.iloc[tr][OZ], u.iloc[tr].degisim_68)
            r.append((ad, r2_score(u.iloc[te].degisim_68, m.predict(u.iloc[te][OZ]))))
    return pd.DataFrame(r, columns=["kurulum", "R2"]).groupby("kurulum", sort=False).R2.agg(["mean", "std"]).round(2).reset_index()


def calistir():
    C = s.KOK / "cikti"; rng = np.random.default_rng(77)
    kisi, _ = s.nhanes_oku(); par = s.kalibre_et(kisi, s.step_ozet())
    y = uret(kisi, rng); q = kalite(kisi, y); q.to_csv(C / "sentetik_kalite.csv", index=False)
    # doz atama + simule sonuc; BMI>=50'de BMI etkisi guvenilir olmadigindan sonuc BOS birakilir
    y = s.simule_et(s.kollara_ata(y, rng), par, rng)
    y["SIMULE_kilo_degisimi_68hf_yuzde"] = y.degisim_68.where(y.bmi < 50).round(2)
    y.insert(0, "sentetik_id", [f"S{i:04d}" for i in range(1, len(y) + 1)])
    y[["sentetik_id", "kaynak_SEQN", "grup", "yas", "kadin", "boy_cm", "kilo_kg", "bmi", "diyabet", "hba1c", "egfr", "doz_mg",
       "SIMULE_kilo_degisimi_68hf_yuzde"]].to_csv(C / "sentetik_kisiler.csv", index=False)
    print("\n7) SENTETIK KISILER:", len(y), "\n", q.T.to_string(header=False))
    d = deney(kisi, par); d.to_csv(C / "sentetik_etki.csv", index=False)
    print("\n Test: gercek profiller; hata = gercek formulden sapma (yuzde puan)\n", d.to_string(index=False))
    z = sizinti(kisi, par); z.to_csv(C / "sentetik_sizinti.csv", index=False); print("\n", z.to_string(index=False))


if __name__ == "__main__": calistir()
