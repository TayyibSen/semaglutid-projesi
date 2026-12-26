"""Istah modulu: yemek gorsellerinden istek (craving) puani tahmini.

Veri  : food-pics extended (gorseller + insanlarin verdigi puanlar). Ilac kullanan kimse yok.
Gorev : 1) yemek mi esya mi   2) yemek gorselinin ortalama istek puani
Not   : Bu modul KILO TAHMININE BAGLI DEGILDIR. Kisi ile gorsel arasinda ortak anahtar yoktur
        ve STEP'teki kilo kaybi istahin azalmasini zaten icerir (iki kez sayilmaz).

Colab'da istah_colab.ipynb ile calistirilir (GPU onerilir). torch/transformers yalniz
oznitelik cikarirken yuklenir; geri kalan her sey CPU'da calisir.
"""
from datetime import date
from pathlib import Path
import glob, os

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import pearsonr
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

TOHUM = 42
CAT_COL = "category:food=1, nonfood=2"
FIZIKSEL = ["red", "green", "blue", "object size", "intensity", "intensity_norm", "contrast (sd)",
            "complexity", "complexity_norm", "spatial frequencies (medianpow)"]
MAKRO = ["fibre_100g (provided by Medawar et al., 2022)", "protein_100g", "fat_100g", "carbs_100g",
         "kcal_100g", "grams_total", "Kcal_total"]


# ------------------------------------------------------------------ veri + anomali
def veri_oku(csv_yolu, gorsel_klasoru):
    """CSV'yi okur, gorsellerle eslestirir. (df, anomali_raporu, anomali_tablosu) doner."""
    ham = pd.read_csv(csv_yolu, skiprows=1)            # ilk satir kategori aciklamasi
    r = {"ham_satir": len(ham)}
    bos = ham["Image_No"].isna() | ham[CAT_COL].isna()
    r["bos_veya_ozet_satir"] = int(bos.sum())
    df = ham[~bos].copy()
    # Sayisal sutunlarda "data not acquired" gibi metinler var: bos (NaN) yapilir, sayisi raporlanir
    for c in FIZIKSEL + MAKRO + [k for k in df.columns if k.startswith(("Craving_", "Palatability_"))]:
        s = pd.to_numeric(df[c], errors="coerce")
        n = int((s.isna() & df[c].notna()).sum())
        if n: r[f"metin_deger_bosaltildi: {c[:25]}"] = n
        df[c] = s
    df["Image_No"] = df["Image_No"].astype(int)
    df["is_food"] = (df[CAT_COL] == 1.0).astype(int)
    df["filename"] = df["Image_No"].map(lambda x: f"{x:04d}.jpg")
    yollar = glob.glob(os.path.join(gorsel_klasoru, "*.jpg")) + glob.glob(os.path.join(gorsel_klasoru, "*.JPG"))
    harita = {os.path.basename(p).lower(): p for p in yollar}
    df["filepath"] = df["filename"].str.lower().map(harita)
    r["gorseli_bulunamayan"] = int(df["filepath"].isna().sum())
    df = df.dropna(subset=["filepath"]).reset_index(drop=True)
    df["Craving_mean"] = df[["Craving_omnivore_Male", "Craving_omnivore_Female"]].mean(axis=1)
    df["Palatability_mean"] = df[["Palatability_omnivore_Male", "Palatability_omnivore_Female"]].mean(axis=1)
    r["yemek"], r["esya"] = int(df.is_food.sum()), int((df.is_food == 0).sum())

    # Anomali 1: toplam kalori, 100 g kalorisi x gram ile tutarli mi? (kilo modulundeki BMI kontrolunun esi)
    y = df[df.is_food == 1]
    beklenen = y["kcal_100g"] * y["grams_total"] / 100
    fark = (y["Kcal_total"] - beklenen).abs() / beklenen.where(beklenen > 0)
    tutarsiz = fark > 0.05
    # Anomali 2: toplam kaloride asiri uc (3 x IQR). Yalnizca isaretler, silmez.
    q1, q3 = y["Kcal_total"].quantile([.25, .75]); ust = q3 + 3 * (q3 - q1)
    uc = y["Kcal_total"] > ust
    r["kalori_tutarsiz_(>%5)"] = int(tutarsiz.sum())
    r["kalori_asiri_uc"] = int(uc.sum()); r["kalori_uc_esigi"] = round(float(ust), 1)
    tablo = y.loc[tutarsiz | uc, ["Image_No", "Item_description_english", "kcal_100g", "grams_total", "Kcal_total"]].copy()
    tablo["beklenen_Kcal_total"] = beklenen[tutarsiz | uc].round(1)
    s = tutarsiz | uc
    tablo["sorun"] = (tutarsiz[s].map({True: "kalori tutarsiz ", False: ""}) + uc[s].map({True: "asiri uc", False: ""})).str.strip()
    return df, r, tablo


# ------------------------------------------------------------------ gorsel oznitelikleri
def _yukle(ad):
    import torch, timm
    from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    if ad == "CLIP":
        p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(cihaz).eval()
        def f(imgs):
            o = m.get_image_features(**p(images=imgs, return_tensors="pt").to(cihaz))
            o = getattr(o, "pooler_output", o)
            return o / o.norm(dim=-1, keepdim=True)
    elif ad == "Food-ViT":
        p = AutoImageProcessor.from_pretrained("nateraw/food")
        m = AutoModel.from_pretrained("nateraw/food").to(cihaz).eval()
        def f(imgs):
            return m(**p(images=imgs, return_tensors="pt").to(cihaz)).last_hidden_state[:, 0, :]
    elif ad == "EfficientNetB0":
        m = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0).to(cihaz).eval()
        t = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))
        def f(imgs):
            return m(torch.stack([t(i) for i in imgs]).to(cihaz))
    else:
        raise ValueError(ad)
    return f


def oznitelik_cikar(yollar, ad, onbellek=None, batch=32):
    """ad: CLIP | Food-ViT | EfficientNetB0. onbellek verilirse .npz olarak saklar, bir dahakine oradan okur."""
    import torch
    from PIL import Image
    from tqdm.auto import tqdm
    yollar = list(yollar); adlar = np.array([os.path.basename(p).lower() for p in yollar])
    if onbellek and os.path.exists(onbellek):
        z = np.load(onbellek, allow_pickle=False)
        if np.array_equal(z["adlar"], adlar):
            return z["X"]
    f = _yukle(ad); X = []
    with torch.no_grad():
        for i in tqdm(range(0, len(yollar), batch), desc=ad):
            X.append(f([Image.open(p).convert("RGB") for p in yollar[i:i + batch]]).cpu().numpy())
    X = np.vstack(X)
    if onbellek:
        np.savez_compressed(onbellek, X=X, adlar=adlar)
    return X


# ------------------------------------------------------------------ sizintisiz bolme
def yakin_kopya_gruplari(X_clip, esik=0.95):
    """(Yedek; not defteri yakin_kopya_piksel kullanir.) CLIP benzerligi esigi asan gorseller ayni gruba girer; ayni grup hem egitimde hem testte olamaz."""
    X = X_clip / np.linalg.norm(X_clip, axis=1, keepdims=True)
    S = X @ X.T; np.fill_diagonal(S, 0)
    n, grup = connected_components(csr_matrix(S >= esik), directed=False)
    boyut = np.bincount(grup)
    return grup, int((boyut[grup] > 1).sum())          # kopyasi olan gorsel sayisi


def yakin_kopya_piksel(yollar, esik=0.95):
    """Model gerektirmeyen kopya taramasi: 32x32 renkli kucultmelerin korelasyonu.
    food-pics'te arka planlar beyaz oldugu icin dHash gibi kaba yontemler yanlis eslesme verir.
    (grup, kopyasi_olan_sayisi, ciftler) doner."""
    from PIL import Image
    P = np.array([np.asarray(Image.open(p).convert("RGB").resize((32, 32), Image.LANCZOS), dtype=np.float32).ravel()
                  for p in yollar])
    P -= P.mean(1, keepdims=True); P /= np.linalg.norm(P, axis=1, keepdims=True)
    S = P @ P.T; np.fill_diagonal(S, 0)
    n, grup = connected_components(csr_matrix(S >= esik), directed=False)
    i, j = np.where(np.triu(S >= esik, 1))
    return grup, int((np.bincount(grup)[grup] > 1).sum()), [(int(x), int(y), float(S[x, y])) for x, y in zip(i, j)]


def bol(y_katman, gruplar, tohum=TOHUM):
    """%80 egitim / %20 test; katmanli ve gruplu. Test seti en sonda BIR KEZ kullanilir."""
    kf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=tohum)
    return next(kf.split(np.zeros(len(y_katman)), y_katman, gruplar))


def _cv(y_katman, gruplar):
    return list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=TOHUM).split(
        np.zeros(len(y_katman)), y_katman, gruplar))


# ------------------------------------------------------------------ gorev 1
def siniflandirma(oznitelikler, y, tr, te, gruplar):
    """Model, egitim setinde 5 katli CV F1'e gore secilir; test yalniz raporlanir."""
    satir, modeller = [], {}
    katlar = _cv(y[tr], gruplar[tr])
    for ad, X in oznitelikler.items():
        pipe = Pipeline([("scaler", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))])
        cv = cross_val_score(pipe, X[tr], y[tr], cv=katlar, scoring="f1").mean()
        pipe.fit(X[tr], y[tr]); p = pipe.predict(X[te]); pr = pipe.predict_proba(X[te])[:, 1]
        satir.append(dict(model=ad, cv_F1=cv, test_F1=f1_score(y[te], p), test_Acc=accuracy_score(y[te], p),
                          test_AUC=roc_auc_score(y[te], pr), CM=confusion_matrix(y[te], p).ravel().tolist()))
        modeller[ad] = pipe
    t = pd.DataFrame(satir).sort_values("cv_F1", ascending=False).reset_index(drop=True)
    t["secildi"] = t.index == 0
    return t, modeller[t.model[0]], t.model[0]


# ------------------------------------------------------------------ gorev 2
def regresyon_deneyleri(X_fiz, X_makro, X_clip, X_food, X_eff):
    ridge = lambda: RidgeCV(alphas=np.logspace(-1, 4, 30))
    import xgboost as xgb
    x = lambda: xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=TOHUM, n_jobs=2)
    return {
        "CSV fiziksel (XGBoost)": ("CSV fiziksel", X_fiz, x()),
        "CSV makro besin (XGBoost)": ("CSV makro", X_makro, x()),
        "EfficientNetB0 (Ridge)": ("EfficientNetB0", X_eff, ridge()),
        "Food-ViT (Ridge)": ("Food-ViT", X_food, ridge()),
        "CLIP (Ridge)": ("CLIP", X_clip, ridge()),
        "CLIP (SVR)": ("CLIP", X_clip, SVR(C=10.0, epsilon=1.0)),
        "CLIP+Food-ViT (Ridge)": ("CLIP+Food-ViT", np.hstack([X_clip, X_food]), ridge()),
    }


def regresyon(deneyler, y, tr, te, gruplar, y_katman):
    """Dogru: CV R2 ile sec, testte bir kez olc. Yanlis (karsilastirma icin): test R2 ile sec."""
    katlar = _cv(y_katman[tr], gruplar[tr]); satir, modeller = [], {}
    for ad, (oz, X, reg) in deneyler.items():
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("reg", reg)])
        cv = cross_val_score(pipe, X[tr], y[tr], cv=katlar, scoring="r2").mean()
        pipe.fit(X[tr], y[tr]); p = pipe.predict(X[te])
        satir.append(dict(model=ad, oznitelik=oz, cv_R2=cv, test_R2=r2_score(y[te], p), test_Pearson_r=pearsonr(y[te], p)[0],
                          test_MAE=mean_absolute_error(y[te], p), test_RMSE=np.sqrt(mean_squared_error(y[te], p))))
        modeller[ad] = pipe
    t = pd.DataFrame(satir).sort_values("cv_R2", ascending=False).reset_index(drop=True)
    dogru = t.model[0]; yanlis = t.loc[t.test_R2.idxmax(), "model"]
    t["secim"] = ((t.model == dogru).map({True: "dogru secim (CV) ", False: ""})
                  + (t.model == yanlis).map({True: "test'e bakarak secilen", False: ""})).str.strip()
    ozet = dict(dogru_model=dogru, dogru_test_R2=float(t.loc[t.model == dogru, "test_R2"].iloc[0]),
                yanlis_model=yanlis, yanlis_raporlanan_R2=float(t.test_R2.max()))
    return t, modeller, ozet


def shap_grafigi(X_tab, y, tr, te, yol):
    """Medyanlar yalniz egitimden; model yalniz egitimde. Grafik yalniz test gorselleri icin."""
    import matplotlib.pyplot as plt, shap, xgboost as xgb
    med = X_tab.iloc[tr].median()
    a, b = X_tab.iloc[tr].fillna(med), X_tab.iloc[te].fillna(med)
    m = xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=TOHUM).fit(a, y[tr])
    sv = shap.TreeExplainer(m).shap_values(b)
    plt.figure(figsize=(9, 6)); shap.summary_plot(sv, b, show=False)
    plt.title("İstek puanını etkileyen özellikler (SHAP, test görselleri)", fontsize=11, loc="left")
    plt.tight_layout(); plt.savefig(yol, dpi=160); plt.close("all")
    return pd.Series(np.abs(sv).mean(0), index=X_tab.columns).sort_values(ascending=False)


# ------------------------------------------------------------------ ilac senaryosu
# Yayinlarda gorsel istek puani degil, serbest ogunde alinan ENERJI olculmustur:
#   Blundell 2017 (semaglutid 1,0 mg, 12. hafta): gun boyu enerji alimi -%24
#   Friedrichsen 2021 (semaglutid 2,4 mg, 20. hafta): ogle ogunu enerji alimi -%35
# VARSAYIM (bizim): gorsel istek puani, enerji alimi kadar duser. Bu varsayim test edilmemistir.
SENARYOLAR = {"Düşük senaryo (-%24; Blundell 2017)": 0.24, "Yüksek senaryo (-%35; Friedrichsen 2021)": 0.35}
OLCEK_MIN = 0.0      # puan olceginin alt siniri; veri setinin aciklamasindan kontrol edin


def senaryo(puan):
    return {ad: OLCEK_MIN + (puan - OLCEK_MIN) * (1 - o) for ad, o in SENARYOLAR.items()}


# ------------------------------------------------------------------ kaydet / yeni gorsel
def paketle(model, oznitelik, yol, **bilgi):
    import joblib
    joblib.dump(dict(model=model, oznitelik=oznitelik, tarih=str(date.today()), **bilgi), yol)


def tek_gorsel(yol, siniflandirici_paket, regresyon_paket):
    """Yeni bir fotograf: once yemek mi, yemekse istek puani ve senaryolar."""
    import joblib
    s, r = joblib.load(siniflandirici_paket), joblib.load(regresyon_paket)
    def oz(ad):
        if ad.startswith("CSV"):
            raise ValueError("Secilen model CSV ozniteliklerine dayaniyor; yeni fotograf icin kullanilamaz.")
        parcalar = ad.split("+")
        return np.hstack([oznitelik_cikar([yol], p) for p in parcalar])
    yemek_olasiligi = float(s["model"].predict_proba(oz(s["oznitelik"]))[0, 1])
    sonuc = dict(yemek_olasiligi=yemek_olasiligi)
    if yemek_olasiligi >= 0.5:
        p = float(r["model"].predict(oz(r["oznitelik"]))[0])
        sonuc.update(istek_puani=p, **senaryo(p))
    return sonuc
