"""Istah modulunun GPU ve internet GEREKTIRMEYEN kismi: CSV ozellikleri + gercek gorseller.

Kullanim:  python cpu_analiz.py "<FoodPics_extended_2026 klasoru>"
Ciktilar:  istah_modulu/cikti_cpu/
Derin ag oznitelikleri (CLIP, Food-ViT, EfficientNet) icin istah_colab.ipynb kullanilir.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import istah as I

KOK = Path(__file__).parent; C = KOK / "cikti_cpu"; C.mkdir(exist_ok=True)
CSV = "csv_files_food.pics.extended.database/data_food_pics_extended_database__Stand_2026_.csv"
xg = lambda t: xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=.05, random_state=t, n_jobs=2)
rd = lambda t: RidgeCV(alphas=np.logspace(-2, 4, 30))


def pipe(m):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("reg", m)])


def deney(dff, y, kat, g, tohum):
    """Bir bolmede: CV ile secim vs teste bakarak secim; ayrica Palatability sizintisi."""
    from sklearn.model_selection import StratifiedGroupKFold
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=tohum).split(dff, kat, g))
    katlar = list(StratifiedGroupKFold(5, shuffle=True, random_state=tohum + 1).split(tr, kat[tr], g[tr]))
    F, M = dff[I.FIZIKSEL].values, dff[I.MAKRO].values; FM = np.hstack([F, M])
    aday = {"Fiziksel (XGBoost)": (F, xg), "Makro besin (XGBoost)": (M, xg), "Fiziksel+makro (XGBoost)": (FM, xg),
            "Fiziksel+makro (Ridge)": (FM, rd)}
    r = {}
    for ad, (X, f) in aday.items():
        cv = cross_val_score(pipe(f(tohum)), X[tr], y[tr], cv=katlar, scoring="r2").mean()
        te_r2 = r2_score(y[te], pipe(f(tohum)).fit(X[tr], y[tr]).predict(X[te]))
        r[ad] = (cv, te_r2)
    dogru = max(r, key=lambda k: r[k][0]); yanlis = max(r, key=lambda k: r[k][1])
    # Sizinti: ayni katilimcilarin ayni gorsele verdigi baska puan (yeni gorselde bilinmez)
    P = np.hstack([FM, dff[["Palatability_mean"]].values])
    siz = r2_score(y[te], pipe(xg(tohum)).fit(P[tr], y[tr]).predict(P[te]))
    return dict(tohum=tohum, **{f"cv_{k}": v[0] for k, v in r.items()}, **{f"test_{k}": v[1] for k, v in r.items()},
                dogru_secilen=dogru, dogru_test_R2=r[dogru][1], teste_bakarak_secilen=yanlis,
                teste_bakarak_R2=r[yanlis][1], palatability_sizintili_R2=siz)


def calistir(klasor, tekrar=20):
    klasor = Path(klasor)
    df, rapor, kalori = I.veri_oku(klasor / CSV, klasor)
    kalori.to_csv(C / "kalori_anomali.csv", index=False)
    g, kopyali, ciftler = I.yakin_kopya_piksel(df["filepath"])
    rapor["piksel_kopyasi_olan_gorsel"] = kopyali
    rapor["kopya_ciftleri"] = [dict(gorsel=[int(df.Image_No[a]), int(df.Image_No[b])], ad=df.Item_description_english[a],
                                    benzerlik=round(s, 3), puanlar=[round(df.Craving_mean[a], 1), round(df.Craving_mean[b], 1)])
                               for a, b, s in ciftler]
    json.dump(rapor, open(C / "veri_raporu.json", "w"), indent=1, ensure_ascii=False)
    print("1) VERI VE ANOMALI\n", json.dumps(rapor, indent=1, ensure_ascii=False))
    print(f" Asiri uc kalorili gorseller ({len(kalori)}) hata degil: cogu butun pasta, kaz, ekmek gibi buyuk porsiyon.")

    # Gorev 1: yalniz CSV goruntu istatistikleriyle yemek mi esya mi
    y1 = df.is_food.to_numpy(); tr, te = I.bol(y1, g)
    t1, _, _ = I.siniflandirma({"CSV fiziksel (renk, boyut, karmasiklik)": df[I.FIZIKSEL].values}, y1, tr, te, g)
    t1.to_csv(C / "gorev1_siniflandirma.csv", index=False)
    print("\n2) GOREV 1 (yalniz CSV goruntu istatistikleri)\n", t1.round(3).to_string(index=False))

    # Gorev 2: tekrarli deney
    fi = np.where((df.is_food == 1) & df.Craving_mean.notna())[0]; dff = df.iloc[fi].reset_index(drop=True)
    y = dff.Craving_mean.to_numpy(); kat = pd.qcut(y, 5, labels=False); gf = g[fi]
    d = pd.DataFrame([deney(dff, y, kat, gf, 100 + t) for t in range(tekrar)]); d.to_csv(C / "gorev2_tekrarlar.csv", index=False)
    ozet = pd.DataFrame({"model": [k[3:] for k in d if k.startswith("cv_")],
                         "cv_R2": [d[k].mean() for k in d if k.startswith("cv_")],
                         "test_R2": [d["test_" + k[3:]].mean() for k in d if k.startswith("cv_")],
                         "test_R2_ss": [d["test_" + k[3:]].std() for k in d if k.startswith("cv_")]}).round(3)
    ozet.to_csv(C / "gorev2_istek_puani.csv", index=False)
    siz = pd.DataFrame([
        ("Dogru: CV ile sec, testte bir kez olc", d.dogru_test_R2.mean(), d.dogru_test_R2.std()),
        ("Sizinti: teste bakarak sec", d.teste_bakarak_R2.mean(), d.teste_bakarak_R2.std()),
        ("Sizinti: Palatability puani girdide", d.palatability_sizintili_R2.mean(), d.palatability_sizintili_R2.std())],
        columns=["kurulum", "test_R2_ort", "ss"]).round(3)
    siz.to_csv(C / "sizinti.csv", index=False)
    print(f"\n3) GOREV 2: istek puani, {len(y)} yemek gorseli, {tekrar} farkli bolme\n", ozet.to_string(index=False))
    print("\n4) VERI SIZINTISI\n", siz.to_string(index=False))

    tr2, te2 = I.bol(kat, gf)
    onem = I.shap_grafigi(dff[I.FIZIKSEL + I.MAKRO], y, tr2, te2, C / "shap_istek.png")
    onem.round(3).to_csv(C / "shap_onem.csv"); print("\n5) SHAP (ortalama mutlak etki)\n", onem.round(2).head(8).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('Kullanim: python cpu_analiz.py "<FoodPics_extended_2026 klasoru>"')
    calistir(sys.argv[1])
