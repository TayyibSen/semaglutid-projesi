"""Makale modulu: ogren, bir calismayi disarida birakarak dogrula, sizinti ve anomali kontrolu, grafikler.
Kullanim: python calistir.py      (sonuclar cikti/ klasorune)"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import model as M

C = M.KOK / "cikti"; C.mkdir(exist_ok=True)
TOHUM = 7


def wmae(y, t, n):
    return float(np.average(np.abs(y - t), weights=n))


def loto(d):
    """Her calisma tamamen disarida; kalanlardan ogren, onu tahmin et."""
    r = d[["calisma", "kol", "hafta", "n", "kilo_hedef", "hba1c_degisim"]].copy()
    r["kilo_loto"] = np.nan; r["hba1c_loto"] = np.nan
    for c in d.calisma.unique():
        tr, te = d[d.calisma != c], d[d.calisma == c]
        pk, pa = M.ogren(tr); p = M.tahmin_et(te, pk, pa)
        r.loc[te.index, "kilo_loto"] = p["kilo"]
        if pa is not None: r.loc[te.index, "hba1c_loto"] = p["hba1c"]
    return r


def sizinti(d):
    """Tek kolu disarida birak: ayni calismanin DIGER kollari egitimde kalir (sizinti).
    Disarida birakilan kisim bir calisma yerine tek kol oldugundan egitim boyutu neredeyse aynidir."""
    t = np.full(len(d), np.nan)
    for j, i in enumerate(d.index):
        pk, _ = M.ogren(d.drop(index=i)); t[j] = M.tahmin_et(d.loc[[i]], pk)["kilo"][0]
    return t


def yalniz_doz(d):
    """Karsilastirma modeli: ayni doz + diyabet + program grubundaki diger calismalarin ortalamasi (zaman ve ilac duzeyi yok)."""
    t = np.full(len(d), np.nan)
    for i, r in d.iterrows():
        x = d[(d.calisma != r.calisma) & (d.doz_mg == r.doz_mg) & (d.diyabet == r.diyabet)]
        if len(x) == 0: x = d[(d.calisma != r.calisma) & (d.doz_mg == r.doz_mg)]
        if len(x): t[d.index.get_loc(i)] = np.average(x.kilo_hedef, weights=x.n)
    return t


def bootstrap(d, B=300):
    """Calismalar yerine koyarak yeniden orneklenir (kollar degil): calisma duzeyi belirsizlik."""
    rng = np.random.default_rng(TOHUM); cal = d.calisma.unique(); K, A = [], []
    for _ in range(B):
        s = pd.concat([d[d.calisma == c] for c in rng.choice(cal, len(cal))], ignore_index=True)
        pk, pa = M.ogren(s); K.append(pk)
        if pa is not None: A.append(pa)
    return np.array(K), np.array(A)


def anomali(d, r):
    b = []
    for c, g in d.groupby("calisma"):
        ort = np.average(g.bas_kilo, weights=g.n)
        for _, x in g[abs(g.bas_kilo - ort) / ort > .04].iterrows():
            b.append(("Kollar arasi baslangic kilosu farki", f"{c} {x.kol}", f"{x.bas_kilo} kg, calisma ortalamasi {ort:.1f} kg"))
        ilac = g[g.doz_mg > 0].sort_values("doz_mg")
        if ilac.birakma_haftasi.isna().all() and ilac.hafta.nunique() == 1 and (np.diff(ilac.kilo_hedef) > 0.3).any():
            b.append(("Yuksek doz daha az kilo kaybi", c, ", ".join(f"{a}: {v:.1f}%" for a, v in zip(ilac.kol, ilac.kilo_hedef))))
    for e, g in d.groupby("estimand"):
        b.append(("Farkli analiz yontemi (estimand)", e, ", ".join(sorted(g.calisma.unique()))))
    for _, x in d[d.kilo_birimi != "yuzde (makale)"].iterrows():
        pass
    b.append(("kg'dan yuzdeye cevrilen kol", f"{(d.kilo_birimi != 'yuzde (makale)').sum()} kol", "kol ortalama kilosuna bolundu (yaklasik)"))
    b.append(("BMI'si kilodan tahmin edilen kol", ", ".join(sorted(d[d.bas_bmi_kaynak == 'kilodan tahmin'].calisma.unique())), "makalede BMI yok"))
    res = (r.kilo_loto - r.kilo_hedef).abs(); esik = 2.5 * np.median(res)
    for _, x in r[res > esik].iterrows():
        b.append(("Disarida birakilinca kotu tahmin edilen kol", f"{x.calisma} {x.kol}", f"gercek {x.kilo_hedef:.1f}%, tahmin {x.kilo_loto:.1f}%"))
    return pd.DataFrame(b, columns=["kontrol", "nerede", "ayrinti"])


# ------------------------------------------------------------------ grafikler
MAVI, TUR, GRI, YES, MUR, IKI = "#257de0", "#f47230", "#8a8a8a", "#2a9d6f", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#d0d0d0", "axes.labelcolor": IKI,
                     "xtick.color": IKI, "ytick.color": IKI, "text.color": MUR, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#ebebeb", "axes.axisbelow": True})

def baslik(fig, ust, alt):
    fig.text(.012, .985, ust, fontsize=14, weight="bold", va="top"); fig.text(.012, .925, alt, fontsize=10, color=IKI, va="top")


def g_loto(d, r):
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.2))
    for a, (gy, ty, ad, birim) in zip(ax, (("kilo_hedef", "kilo_loto", "Kilo değişimi", "%"), ("hba1c_degisim", "hba1c_loto", "HbA1c değişimi", "puan"))):
        x = r.dropna(subset=[gy, ty]); s = x.calisma.str.startswith("STEP"); f = x.calisma == "FAZ2"
        lo, hi = min(x[gy].min(), x[ty].min()) - .5, max(x[gy].max(), x[ty].max()) + .5
        a.plot([lo, hi], [lo, hi], color="#b5b5b5", lw=1)
        for m, renk, et, sh in ((~s & ~f, MAVI, "SUSTAIN / FORTE (diyabetli)", "o"), (s, TUR, "STEP", "D"), (f, YES, "Faz 2 doz çalışması", "s")):
            a.scatter(x[gy][m], x[ty][m], s=np.clip(x.n[m] / 8, 18, 160), color=renk, ec="white", lw=.8, marker=sh, label=et, alpha=.9)
        a.set_xlabel(f"Makalede yayımlanan ({birim})"); a.set_ylabel(f"Model tahmini, çalışma hiç görülmeden ({birim})")
        a.set_title(ad, loc="left", fontsize=11, color=MUR)
    ax[0].legend(frameon=False, loc="upper left", fontsize=9)
    baslik(fig, "Model, hiç görmediği çalışmaların sonucunu da yakın tahmin ediyor",
           "Her nokta bir çalışma kolu; o çalışma eğitimden tamamen çıkarılarak tahmin edildi. Nokta büyüklüğü kişi sayısı.")
    fig.tight_layout(rect=(0, 0, 1, .88)); fig.savefig(C / "5_disarida_birakma.png", dpi=160); plt.close(fig)


def g_igne(pk, pa, BK, BA):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.9))
    H = 68; dW = M.takvim("wegovy", 2.4, H); dS = M.takvim("wegovy", 2.4, H, birakma=20); w = np.arange(1, H + 1)
    a = ax[0]
    for dz, renk, et in ((M.takvim("ozempic", 1.0, H), MAVI, "Ozempic, 1 mg'a kadar"), (dW, TUR, "Wegovy, 2,4 mg'a kadar"), (dS, GRI, "Wegovy, 20. haftada bırakıldı")):
        a.plot(w, M.ilac_duzeyi(dz), color=renk, lw=2, label=et)
    a.set_title("İlaç düzeyi (doz eşdeğeri, mg)", loc="left", fontsize=11, color=MUR); a.set_xlabel("Hafta"); a.legend(frameon=False, fontsize=8.5, loc="center right")
    a = ax[1]
    for dz, renk, et in ((dW, TUR, "devam"), (dS, GRI, "20. haftada bırakıldı")):
        s = M.simule_et(BK, None, dz, 0, 38.5, program="yasam tarzi")
        a.fill_between(w, *np.percentile(s["kilo"], [10, 90], axis=0), color=renk, alpha=.15, lw=0)
        a.plot(w, M.simule_et(pk, None, dz, 0, 38.5, program="yasam tarzi")["kilo"][0], color=renk, lw=2, label=f"Model: {et}")
    a.plot([20, 68, 68], [-10.6, -17.4, -5.0], "o", color=MUR, ms=7, mec="white", label="STEP 4 yayımlanan")
    a.set_title("Kilo değişimi (%), diyabetsiz, BMI 38,5", loc="left", fontsize=11, color=MUR); a.set_xlabel("Hafta"); a.legend(frameon=False, fontsize=8.5, loc="lower left")
    a = ax[2]
    for hedef, renk in ((0.5, GRI), (1.0, MAVI), (2.0, TUR)):
        dz = M.takvim("ozempic", hedef, 40); s = M.simule_et(BK, BA, dz, 1, 33, 8.2)
        a.fill_between(w[:40], *np.percentile(s["hba1c"], [10, 90], axis=0), color=renk, alpha=.15, lw=0)
        a.plot(w[:40], M.simule_et(pk, pa, dz, 1, 33, 8.2)["hba1c"][0], color=renk, lw=2, label=f"{str(hedef).replace('.', ',')} mg")
    a.set_title("HbA1c değişimi (puan), tip 2 diyabetli", loc="left", fontsize=11, color=MUR); a.set_xlabel("Hafta"); a.legend(frameon=False, fontsize=8.5, loc="upper right")
    a.text(1, -2.03, "HbA1c hızı varsayım (yarılanma ~4 hafta);\nen erken veri 12. haftada.", ha="left", va="bottom", fontsize=8.5, color=IKI)
    baslik(fig, "Dijital iğne: doz takviminden ilaç düzeyine, oradan kilo ve HbA1c'ye",
           "Model makalelerden öğrendi. Bant: çalışmalar yeniden örneklenince grup ortalamasının %80 aralığı (kişiler arası fark değil).")
    fig.tight_layout(rect=(0, 0, 1, .86)); fig.savefig(C / "6_dijital_igne.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    import sys
    d = M.veri_oku(); pk, pa = M.ogren(d)
    if "--yalniz-grafik" in sys.argv:
        _, _, BK, BA = M.parametreleri_yukle(); g_igne(pk, pa, BK, BA); raise SystemExit
    BK, BA = bootstrap(d)
    M.parametreleri_kaydet(pk, pa, BK, BA)
    par = pd.DataFrame({"parametre": M.K_AD + M.A_AD, "deger": np.r_[pk, pa],
                        "alt_10": np.r_[np.percentile(BK, 10, 0), np.percentile(BA, 10, 0)],
                        "ust_90": np.r_[np.percentile(BK, 90, 0), np.percentile(BA, 90, 0)]}).round(3)
    par.to_csv(C / "parametreler.csv", index=False)
    print("1) OGRENILEN PARAMETRELER (calisma bootstrap %80 araligi)\n", par.to_string(index=False))
    p = M.tahmin_et(d, pk, pa); r = loto(d); r["kilo_uyum"] = p["kilo"]; r["kilo_yalniz_doz"] = yalniz_doz(d)
    r.round(2).to_csv(C / "kol_tahminleri.csv", index=False)
    a = r.dropna(subset=["hba1c_degisim"]); r["kilo_tek_kol"] = sizinti(d)
    ozet = pd.DataFrame([
        ("Kilo", "Egitim verisine uyum (sizintili: ayni veri)", wmae(r.kilo_hedef, r.kilo_uyum, r.n)),
        ("Kilo", "Tek kolu disarida birakma (ayni calismanin diger kollari egitimde)", wmae(r.kilo_hedef, r.kilo_tek_kol, r.n)),
        ("Kilo", "Bir calismayi disarida birakma (dogru)", wmae(r.kilo_hedef, r.kilo_loto, r.n)),
        ("Kilo", "Karsilastirma: yalniz doz ortalamasi, disarida birakma", wmae(r.dropna(subset=['kilo_yalniz_doz']).kilo_hedef, r.dropna(subset=['kilo_yalniz_doz']).kilo_yalniz_doz, r.dropna(subset=['kilo_yalniz_doz']).n)),
        ("HbA1c", "Bir calismayi disarida birakma (dogru)", wmae(a.hba1c_degisim, a.hba1c_loto, a.n))],
        columns=["sonuc", "kurulum", "ortalama_mutlak_hata"]).round(2)
    ozet.to_csv(C / "dogrulama.csv", index=False)
    print("\n2) DOGRULAMA (kisi sayisiyla agirlikli ortalama mutlak hata; kilo % puan, HbA1c puan)\n", ozet.to_string(index=False))
    calisma = r.assign(h=(r.kilo_loto - r.kilo_hedef).abs()).groupby("calisma", sort=False).apply(lambda g: np.average(g.h, weights=g.n)).round(2)
    print("\n Calisma bazinda disarida birakma hatasi:\n", calisma.to_string())
    an = anomali(d, r); an.to_csv(C / "anomali.csv", index=False); print("\n3) ANOMALI KONTROLLERI\n", an.to_string(index=False))
    g_loto(d, r); g_igne(pk, pa, BK, BA)
