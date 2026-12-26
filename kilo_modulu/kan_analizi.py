"""Olculmus kan degerleriyle (NHANES) on kontrol ve gercek tutarsiz kayit taramasi.
Buradaki veriler GERCEK olcumdur, simulasyon degildir."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import simulasyon as s
from on_kontrol import degerlendir, ENGEL, HEKIM, BILGI


def on_kontrol_uygula(k):
    """Yalniz veride olan alanlar: yas, tip 2, HbA1c, eGFR, insulin, retinopati. Oyku sorulari yok."""
    say, en = {}, []
    deg = lambda v: None if pd.isna(v) else v
    for r in k.itertuples():
        b = degerlendir(dict(yas=r.yas, tip2=bool(r.diyabet), hba1c=deg(r.hba1c), egfr=deg(r.egfr),
                             insulin_su=None if pd.isna(r.insulin) else bool(r.insulin),
                             retinopati=None if pd.isna(r.retinopati) else bool(r.retinopati)))
        ad = {("HbA1c", HEKIM): "HbA1c >=6,5 ama diyabet tanisi yok", ("eGFR", HEKIM): "eGFR <15",
              ("eGFR", BILGI): "eGFR 15-60 (bilgi notu)", ("Insuli", HEKIM): "Insulin kullaniyor",
              ("Retino", HEKIM): "Retinopati var"}
        for d, m, _ in b:
            for (o, dz), a in ad.items():
                if m.startswith(o) and d == dz: say[a] = say.get(a, 0) + 1
        en.append(HEKIM if any(x[0] == HEKIM for x in b) else "yok")
    say["En az bir 'hekim degerlendirmeli' uyarisi"] = en.count(HEKIM)
    olc = {"HbA1c >=6,5 ama diyabet tanisi yok": ((k.diyabet == 0) & k.hba1c.notna()).sum(),
           "eGFR <15": k.egfr.notna().sum(), "eGFR 15-60 (bilgi notu)": k.egfr.notna().sum(),
           "Insulin kullaniyor": k.insulin.notna().sum(), "Retinopati var": k.retinopati.notna().sum()}
    return pd.DataFrame([dict(uyari=a, kisi=n, bilgisi_olan=int(olc.get(a, len(k))), yuzde=round(100 * n / olc.get(a, len(k)), 1)) for a, n in say.items()])


def tutarsizlar(k):
    k = k.copy()
    k["anket_farki"] = (k.anket_hba1c - k.hba1c).round(1)
    k["anket_tutarsiz"] = k.anket_farki.abs() > 2
    # HbA1c son 2-3 ayin, glukoz o anin degeridir: yalniz uc celiski isaretlenir
    k["lab_tutarsiz"] = ((k.hba1c >= 9) & (k.glukoz < 100)) | ((k.hba1c < 6) & (k.glukoz >= 200))
    return k


def grafik(k, yol):
    M, T, G, I = "#257de0", "#f47230", "#191919", "#666666"
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.4))
    a = ax[0]; x = k[k.anket_farki.notna()]; z = x.anket_tutarsiz
    a.plot([3, 16], [3, 16], color="#b5b5b5", lw=1)
    a.scatter(x.hba1c[~z], x.anket_hba1c[~z], s=20, color=M, alpha=.45, lw=0, label=f"Uyumlu ({(~z).sum()})")
    a.scatter(x.hba1c[z], x.anket_hba1c[z], s=38, color=T, ec="white", lw=.8, marker="D", label=f"2 puandan fazla farklı ({z.sum()})")
    a.set_xlabel("Laboratuvarda ölçülen HbA1c (%)"); a.set_ylabel("Kişinin söylediği HbA1c (%)"); a.set_title("Söylenen ve ölçülen HbA1c", loc="left", fontsize=11, color=G)
    a = ax[1]; x = k[k.hba1c.notna() & k.glukoz.notna()]; z = x.lab_tutarsiz
    a.scatter(x.hba1c[~z], x.glukoz[~z], s=14, color=M, alpha=.3, lw=0, label=f"Uyumlu ({(~z).sum()})")
    a.scatter(x.hba1c[z], x.glukoz[z], s=38, color=T, ec="white", lw=.8, marker="D", label=f"Çelişkili ({z.sum()})")
    a.set_xlabel("Ölçülen HbA1c (%)"); a.set_ylabel("Ölçülen glukoz (mg/dL)"); a.set_title("HbA1c ve glukoz", loc="left", fontsize=11, color=G)
    for a in ax: a.legend(frameon=False, loc="upper left", fontsize=9)
    fig.text(.012, .985, "Gerçek veride birbiriyle çelişen kayıtlar var", fontsize=14, weight="bold", va="top")
    fig.text(.012, .925, "NHANES 2017–Mart 2020, gerçek ölçümler. Çelişki, kaydın hatalı olduğunu kanıtlamaz.", fontsize=10, color=I, va="top")
    fig.tight_layout(rect=(0, 0, 1, .89)); fig.savefig(yol, dpi=160); plt.close(fig)


def calistir():
    C = s.KOK / "cikti"; k, _ = s.nhanes_oku(tanisiz_cikar=False)
    u = on_kontrol_uygula(k); u.to_csv(C / "on_kontrol_nhanes.csv", index=False)
    t = tutarsizlar(k)
    sut = ["SEQN", "yas", "diyabet", "hba1c", "anket_hba1c", "anket_farki", "glukoz", "anket_tutarsiz", "lab_tutarsiz"]
    t.loc[t.anket_tutarsiz | t.lab_tutarsiz, sut].to_csv(C / "tutarsiz_kayitlar.csv", index=False)
    x = t[t.anket_farki.notna()]
    print(f"\n6) KAN DEGERLERI (gercek NHANES olcumu, {len(k)} kisi)\n", u.to_string(index=False))
    print(f" Anket-olcum HbA1c: {len(x)} kisi, korelasyon {x.anket_hba1c.corr(x.hba1c):.2f}, >1 puan {(x.anket_farki.abs()>1).sum()}, >2 puan {x.anket_tutarsiz.sum()}")
    print(f" HbA1c-glukoz celiskisi: {t.lab_tutarsiz.sum()} / {(t.hba1c.notna() & t.glukoz.notna()).sum()}")
    grafik(t, C / "4_gercek_tutarsizlik.png")


if __name__ == "__main__": calistir()
