"""Tum adimlari sirayla calistirir: veri -> simulasyon -> dogrulama -> model -> sizinti -> anormal kayit.
Kullanim:  python calistir.py      (sonuclar cikti/ klasorune yazilir)
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
import simulasyon as s

TOHUM = 42
CIKTI = s.KOK / "cikti"; CIKTI.mkdir(exist_ok=True)
OZ = ["yas", "kadin", "boy_cm", "kilo_kg", "bmi", "diyabet", "doz_mg"]
ESIK = [5, 10, 15, 20]
KOL = {(0, 2.4): "Diyabetsiz, 2,4 mg", (0, 0.0): "Diyabetsiz, plasebo", (1, 2.4): "Diyabetli, 2,4 mg",
       (1, 1.0): "Diyabetli, 1,0 mg", (1, 0.0): "Diyabetli, plasebo"}


def dogrula(kisi, ozet, par, rng, n=200_000):
    satir = []
    def ekle(cal, kol, olcu, yayin, sim, tur):
        satir.append(dict(calisma=cal, kol=kol, olcu=olcu, yayin=yayin, simulasyon=round(sim, 1),
                          fark=round(sim - yayin, 1), tur=tur))
    for _, r in ozet.iterrows():
        g = kisi[kisi.diyabet == r.diyabet]
        i = rng.choice(len(g), n, p=s.step_agirligi(g, r))
        v = g.iloc[i].reset_index(drop=True).assign(doz_mg=float(r.doz_mg))
        v = s.simule_et(v, par, rng); y = v.degisim_68
        kol = KOL[(r.diyabet, float(r.doz_mg))]; dis = r.kullanim != "kalibrasyon"
        ekle(r.calisma, kol, "Ortalama degisim (%)", r.ort_degisim_yuzde, y.mean(),
             "dis dogrulama" if dis else "kalibrasyonda kullanildi")
        if not dis:
            ekle(r.calisma, kol, "Standart sapma", r.ss_degisim, y.std(), "kalibrasyonda kullanildi")
        for e in ESIK:
            if pd.notna(r[f"en_az_{e}"]):
                ekle(r.calisma, kol, f">=%{e} kilo veren (%)", r[f"en_az_{e}"], 100 * (y <= -e).mean(),
                     "dis dogrulama" if dis else "ayni calisma, kalibrasyonda kullanilmadi")
        if r.calisma == "STEP1" and r.doz_mg == 2.4:
            k = 15.6 / 16.9      # yayin "tedavide kalanlar" icin; in-trial olcegine cevrildi
            for ad, m, yay in (("Baslangic <90 kg, ort (%)", v.kilo_kg < 90, -18.6),
                               ("Baslangic >=115 kg, ort (%)", v.kilo_kg >= 115, -13.9)):
                ekle(r.calisma, kol, ad, round(yay * k, 1), y[m].mean(), "ayni calisma, kalibrasyonda kullanilmadi")
    return pd.DataFrame(satir)


def etkilesim(X):
    X = X.copy(); kol = X.diyabet.astype(int).astype(str) + "_" + X.doz_mg.astype(str)
    c = {}
    for d, z in KOL:
        m = (kol == f"{d}_{z}").astype(float); c[f"k{d}{z}"] = m
        c[f"f{d}{z}"] = m * X.kadin; c[f"b{d}{z}"] = m * (X.bmi - 37)
    return pd.DataFrame(c)


def model_karsilastir(kisi, par, tekrar=20):
    r = []
    for t in range(tekrar):
        rng = np.random.default_rng(1000 + t)
        v = s.simule_et(s.kollara_ata(kisi, rng), par, rng)
        tr, te = next(GroupShuffleSplit(1, test_size=.25, random_state=t).split(v, groups=v.SEQN))
        a, b = v.iloc[tr], v.iloc[te]; y = b.degisim_68
        kolort = a.groupby(["diyabet", "doz_mg"]).degisim_68.mean()
        lin = LinearRegression(fit_intercept=False).fit(etkilesim(a), a.degisim_68)
        gb = HistGradientBoostingRegressor(max_depth=3, learning_rate=.05, max_iter=150, min_samples_leaf=40,
                                           random_state=t).fit(a[OZ], a.degisim_68)
        tah = {"Yalniz kol ortalamasi": np.array([kolort[k] for k in zip(b.diyabet, b.doz_mg)]),
               "Dogrusal model": lin.predict(etkilesim(b)), "Gradient boosting": gb.predict(b[OZ]),
               "Ust sinir (gercek formul)": s.beklenen(b, par)[0].to_numpy()}
        art = a.assign(e=a.degisim_68 - lin.predict(etkilesim(a))).groupby(["diyabet", "doz_mg"]).e.quantile([.1, .9]).unstack()
        q = art.loc[list(zip(b.diyabet, b.doz_mg))].to_numpy()
        ic = ((y >= tah["Dogrusal model"] + q[:, 0]) & (y <= tah["Dogrusal model"] + q[:, 1])).mean()
        ila = ((b.doz_mg == 2.4) & (b.diyabet == 0)).to_numpy()
        for ad, p in tah.items():
            r.append(dict(model=ad, MAE=mean_absolute_error(y, p), R2=r2_score(y, p),
                          R2_diyabetsiz_24mg=r2_score(y[ila], p[ila]),
                          kapsama_80=ic if ad == "Dogrusal model" else np.nan))
    g = pd.DataFrame(r).groupby("model", sort=False)
    return g.mean().round(3), g.std().round(3)


def sizinti_deneyi(kisi, par, tekrar=5):
    r = []
    rf = lambda t: RandomForestRegressor(150, min_samples_leaf=2, max_features=.6, n_jobs=-1, random_state=t)
    for t in range(tekrar):
        rng = np.random.default_rng(2000 + t)
        v = s.simule_et(s.kollara_ata(kisi, rng), par, rng); u = s.ziyaretler(v, rng)
        for ad, bol in (("Dogru: hastaya gore ayrim", GroupShuffleSplit), ("Sizinti: satira gore ayrim", ShuffleSplit)):
            tr, te = next(bol(1, test_size=.25, random_state=t).split(u, groups=u.SEQN if bol is GroupShuffleSplit else None))
            f = OZ + ["hafta"]; m = rf(t).fit(u.iloc[tr][f], u.iloc[tr].degisim)
            r.append(("Tum ziyaretler", ad, r2_score(u.iloc[te].degisim, m.predict(u.iloc[te][f]))))
        v["son_bmi"] = v.bmi * (1 + v.degisim_68 / 100)
        tr, te = next(GroupShuffleSplit(1, test_size=.25, random_state=t).split(v, groups=v.SEQN))
        for ad, f in (("Dogru: yalniz baslangic bilgisi", OZ), ("Sizinti: 68. hafta BMI'si girdide", OZ + ["son_bmi"])):
            m = rf(t).fit(v.iloc[tr][f], v.iloc[tr].degisim_68)
            r.append(("68. hafta sonucu", ad, r2_score(v.iloc[te].degisim_68, m.predict(v.iloc[te][f]))))
    return pd.DataFrame(r, columns=["hedef", "kurulum", "R2"]).groupby(["hedef", "kurulum"], sort=False).R2.agg(["mean", "std"]).round(3).reset_index()


def anormal_tek(kisi, rng, oran=.05):
    k = kisi[["SEQN", "yas", "kadin", "boy_cm", "kilo_kg", "bmi"]].copy(); k["hata"] = "yok"
    tur = ["lb, kg diye yazilmis", "inc, cm diye yazilmis", "boy ve kilo yer degismis", "kiloda ondalik kaymasi"]
    ix = rng.permutation(len(k))[:int(len(k) * oran)]
    for j, t in enumerate(tur):
        i = k.index[ix[j::4]]; k.loc[i, "hata"] = t
        if j == 0: k.loc[i, "kilo_kg"] *= 2.20462
        if j == 1: k.loc[i, "boy_cm"] /= 2.54
        if j == 2: k.loc[i, ["boy_cm", "kilo_kg"]] = k.loc[i, ["kilo_kg", "boy_cm"]].to_numpy()
        if j == 3: k.loc[i, "kilo_kg"] *= 10
    X = pd.DataFrame(dict(lk=np.log(k.kilo_kg), lb=np.log(k.boy_cm), lbmi=np.log(k.kilo_kg / (k.boy_cm / 100) ** 2),
                          kadin=k.kadin, yas=k.yas))
    tr, te = next(GroupShuffleSplit(1, test_size=.5, random_state=int(rng.integers(1e6))).split(X, groups=k.SEQN))
    iso = IsolationForest(n_estimators=400, contamination=oran, random_state=0).fit(X.iloc[tr])
    kural = ~(k.boy_cm.between(120, 220) & k.kilo_kg.between(30, 300))
    yon = {"Sabit sinir (boy 120-220, kilo 30-300)": kural.to_numpy(),
           "Isolation Forest": iso.predict(X) == -1,
           "Boy-kilo ile kayitli BMI tutarliligi": (np.abs(k.kilo_kg / (k.boy_cm / 100) ** 2 - k.bmi) > .5).to_numpy()}
    T = np.zeros(len(k), bool); T[te] = True; h = (k.hata != "yok").to_numpy(); r = []
    for ad, z in yon.items():
        d = dict(yontem=ad, yakalanan=(z & h & T).sum() / (h & T).sum(), alarm_dogrulugu=(z & h & T).sum() / max((z & T).sum(), 1))
        for t in tur: m = (k.hata == t).to_numpy() & T; d[t] = (z & m).sum() / m.sum()
        uc = T & ~h & (k.bmi >= 55).to_numpy()
        d["gercek_BMI55_ustu_yanlis_alarm_orani"] = (z & uc).sum() / max(uc.sum(), 1); r.append(d)
    return pd.DataFrame(r)


def anormal_deneyi(kisi, tekrar=20):
    t = pd.concat([anormal_tek(kisi, np.random.default_rng(3000 + i)) for i in range(tekrar)])
    return t.groupby("yontem", sort=False).mean().round(3).reset_index()


# ---------------- grafikler ----------------
MAVI, TURUNCU, GRI, MUR, IKI = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#d0d0d0", "axes.labelcolor": IKI,
                     "xtick.color": IKI, "ytick.color": IKI, "text.color": MUR, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ebebeb", "axes.axisbelow": True})

def baslik(fig, ust, alt):
    fig.text(.012, .985, ust, fontsize=14, weight="bold", va="top"); fig.text(.012, .925, alt, fontsize=10, color=IKI, va="top")

def g_dogrulama(d):
    x = d[d.olcu.str.startswith(">=")].copy(); x["e"] = x.olcu.str.extract(r"%(\d+)").astype(int)
    sira = [("STEP1", "Diyabetsiz, 2,4 mg"), ("STEP2", "Diyabetli, 2,4 mg"), ("STEP2", "Diyabetli, 1,0 mg"),
            ("STEP1", "Diyabetsiz, plasebo"), ("STEP2", "Diyabetli, plasebo"), ("STEP8", "Diyabetsiz, 2,4 mg")]
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.6), sharey=True, sharex=True)
    for a, (c, k) in zip(ax.flat, sira):
        g = x[(x.calisma == c) & (x.kol == k)].sort_values("e"); p = np.array([ESIK.index(e) for e in g.e])
        a.vlines(p, g.yayin, g.simulasyon, color="#c8c8c8", lw=2)
        a.plot(p, g.yayin, "o", color=MAVI, ms=9, mec="white", mew=1.5, label="Yayımlanan sonuç")
        a.plot(p, g.simulasyon, "D", color=TURUNCU, ms=7, mec="white", mew=1.2, label="Simülasyon")
        a.set_title(f"{c[:4]} {c[4]}: {k}" + (" (dış doğrulama)" if c == "STEP8" else ""), fontsize=10, loc="left", color=MUR)
        a.set_xticks(range(4), [f"≥%{e}" for e in ESIK]); a.set_ylim(0, 100); a.set_xlim(-.4, 3.4); a.grid(axis="x", visible=False)
    for a in ax[:, 0]: a.set_ylabel("Hastaların %'si")
    fig.supxlabel("68. haftada verilen kilo", fontsize=10, color=IKI)
    baslik(fig, "Simülasyon ilaç gruplarında STEP'e yakın, plaseboda daha zayıf",
           "Bu oranlar kalibrasyonda kullanılmadı. Turuncu noktalar simüle edilmiş veridir.")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.99, .945), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .89)); fig.savefig(CIKTI / "1_dogrulama.png", dpi=160); plt.close(fig)

def g_egri(par):
    w = np.linspace(0, 68, 100); fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    for a, d in zip(ax, (0, 1)):
        for z, c in ((0.0, GRI), (1.0, TURUNCU), (2.4, MAVI)):
            if (d, z) not in par: continue
            mu, ss = s.beklenen(pd.DataFrame(dict(diyabet=[d], doz_mg=[z], kadin=[1], bmi=[35.])), par)
            m = mu[0] * s.egri(w); g = 1.2816 * np.sqrt((ss[0] * s.egri(w)) ** 2 + (s.OLCUM_GURULTUSU * (w > 0)) ** 2)
            if z != 1.0: a.fill_between(w, m - g, m + g, color=c, alpha=.13, lw=0)
            a.plot(w, m, color=c, lw=2)
            a.annotate(f"{'Plasebo' if z == 0 else str(z).replace('.', ',') + ' mg'}  {'−' if m[-1] < 0 else ''}%{abs(m[-1]):.1f}".replace(".", ","),
                       (68, m[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=10)
        a.axhline(0, color="#b5b5b5", lw=1); a.set_xlim(0, 86); a.set_xticks([0, 16, 32, 48, 68]); a.set_xlabel("Hafta")
        a.set_title("Diyabeti yok" if d == 0 else "Tip 2 diyabetli", loc="left", fontsize=11, color=MUR); a.grid(axis="x", visible=False)
    ax[0].set_ylabel("Kilo değişimi (%)")
    baslik(fig, "Aynı doz, diyabeti olmayanda daha çok kilo verdiriyor; kişiden kişiye fark ise çok geniş",
           "Simülasyon: kadın, BMI 35. Çizgi ortalama; bant, 10 kişiden 8'inin beklendiği aralık (1,0 mg bandı çizilmedi).")
    fig.tight_layout(rect=(0, 0, 1, .88)); fig.savefig(CIKTI / "2_kilo_egrisi.png", dpi=160); plt.close(fig)

def g_sizinti(z):
    ad = {"Dogru: hastaya gore ayrim": "Doğru: hastaya göre ayrım", "Sizinti: satira gore ayrim": "Sızıntı: satıra göre ayrım",
          "Dogru: yalniz baslangic bilgisi": "Doğru: yalnız başlangıç bilgisi", "Sizinti: 68. hafta BMI'si girdide": "Sızıntı: 68. hafta BMI'si girdide"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharex=True)
    for a, (h, t) in zip(ax, (("Tum ziyaretler", "Her ziyaretteki kiloyu tahmin"), ("68. hafta sonucu", "68. hafta sonucunu tahmin"))):
        g = z[z.hedef == h].iloc[::-1]
        a.barh([ad[k] for k in g.kurulum], g["mean"], color=[TURUNCU if "Siz" in k else MAVI for k in g.kurulum], height=.5)
        for i, v in enumerate(g["mean"]): a.text(max(v, 0) + .015, i, f"{v:.2f}".replace(".", ","), va="center")
        a.set_title(t, loc="left", fontsize=11, color=MUR); a.set_xlim(0, 1.1); a.set_xlabel("R² (test verisi)"); a.grid(axis="y", visible=False); a.tick_params(axis="y", length=0, labelcolor=MUR)
    baslik(fig, "Veri sızıntısı modeli olduğundan çok daha başarılı gösteriyor", "Random Forest, simüle edilmiş veri, 5 tekrar ortalaması. Değişen tek şey kurulum.")
    fig.tight_layout(rect=(0, 0, 1, .84)); fig.savefig(CIKTI / "3_veri_sizintisi.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    rng = np.random.default_rng(TOHUM)
    kisi, akis = s.nhanes_oku(); ozet = s.step_ozet(); par = s.kalibre_et(kisi, ozet)
    print("\n1) KISI SECIMI\n", akis.to_string(index=False)); akis.to_csv(CIKTI / "kisi_secimi.csv", index=False)
    json.dump({f"{d}|{z}": {k: float(v) for k, v in p.items()} for (d, z), p in par.items()}, open(CIKTI / "parametreler.json", "w"), indent=1)

    v = s.simule_et(s.kollara_ata(kisi, rng), par, rng)
    v.drop(columns=["_etki"]).round({"degisim_68": 2}).rename(columns={"degisim_68": "SIMULE_kilo_degisimi_68hf_yuzde"}).to_csv(CIKTI / "sanal_hastalar.csv", index=False)

    d = dogrula(kisi, ozet, par, rng); d.to_csv(CIKTI / "dogrulama.csv", index=False)
    print("\n2) STEP ILE KARSILASTIRMA\n", d.to_string(index=False))
    m, ss = model_karsilastir(kisi, par); m.to_csv(CIKTI / "model_skorlari.csv")
    print("\n3) MODELLER (20 tekrar ortalamasi)\n", m.to_string(), "\n tekrarlar arasi SS\n", ss.to_string())
    z = sizinti_deneyi(kisi, par); z.to_csv(CIKTI / "sizinti.csv", index=False); print("\n4) VERI SIZINTISI\n", z.to_string(index=False))
    n = anormal_deneyi(kisi); n.to_csv(CIKTI / "anormal_kayit.csv", index=False); print("\n5) ANORMAL KAYIT\n", n.T.to_string(header=False))
    g_dogrulama(d); g_egri(par); g_sizinti(z)
    import kan_analizi, sentetik; kan_analizi.calistir(); sentetik.calistir()
