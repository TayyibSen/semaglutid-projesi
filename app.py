"""Semaglutid projesi: Sıcak hastane mavisi temalı etkileşimli web arayüzü.

Çalıştırma:   python app.py              -> tarayıcıda http://127.0.0.1:7860
EĞİTİM AMAÇLIDIR. Tedavi, doz veya reçete kararı için kullanılamaz; karar hekimindir.
"""
import io
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel
import uvicorn

KOK = Path(__file__).parent
KILO_D, MAKALE_D, ISTAH_D = KOK / "kilo_modulu", KOK / "makale_modulu", KOK / "istah_modulu"
sys.path.insert(0, str(KILO_D))
sys.path.insert(1, str(MAKALE_D))

from on_kontrol import SORULAR, ARALIK, ENGEL, HEKIM, BILGI, sonuc as on_kontrol_sonuc  # noqa: E402
from tahmin import tahmin, UST_BMI  # noqa: E402
import model as M  # noqa: E402
import igne  # noqa: E402

UYARI = "Eğitim amaçlıdır: simülasyon ve grup ortalamasıdır. Doz ya da tedavi kararı için kullanılamaz; karar hekimindir."

EH_SORULAR = [(a, s) for a, s, t in SORULAR if t == "eh" and a != "tip2"]
KAN_SORULAR = [(a, s.replace("KAN: ", "")) for a, s, t in SORULAR if t == "sayi" and a != "yas"]
TR = {
    "mtk": "Kendisinde/ailesinde medüller tiroid kanseri ya da MEN 2",
    "alerji": "Semaglutide ciddi alerji",
    "gebe": "Gebelik / beta-hCG pozitif",
    "gebelik_plani": "2 ay içinde gebelik planı",
    "emzirme": "Emzirme",
    "tip1": "Tip 1 diyabet",
    "pankreatit": "Geçirilmiş pankreatit",
    "gastroparezi": "Ağır mide boşalma sorunu (gastroparezi)",
    "nyha4": "İleri kalp yetmezliği (NYHA IV)",
    "retinopati": "Diyabete bağlı göz hasarı (retinopati)",
    "insulin_su": "İnsülin ya da sülfonilüre kullanımı",
}
KAN_TR = {
    "hba1c": "HbA1c (%)",
    "egfr": "eGFR (mL/dk/1,73 m²)",
    "kalsitonin": "Kalsitonin (ng/L)",
    "lipaz": "Lipaz (U/L)",
    "lipaz_ust": "Lipaz üst sınırı, rapordaki (U/L)",
}

_TR_KELIME = [
    ("GIRILEN BILGILERDE ENGEL BULUNMADI", "GİRİLEN BİLGİLERDE ENGEL BULUNMADI"),
    ("kullanilabilir demek degildir", "kullanılabilir demek değildir"),
    ("KULLANILMAMALI", "KULLANILMAMALI"),
    ("prospektuste", "prospektüste"),
    ("HEKIM DEGERLENDIRMELI", "HEKİM DEĞERLENDİRMELİ"),
    ("KARAR VERILEMEZ", "KARAR VERİLEMEZ"),
    ("Meduller", "Medüller"), ("meduller", "medüller"),
    ("oykusu", "öyküsü"), ("kullanilmamali", "kullanılmamalı"),
    ("yalniz", "yalnız"), ("asarsa", "aşarsa"), ("yas alti", "yaş altı"),
    ("guvenlilik", "güvenlilik"), ("gosterilmemis", "gösterilmemiş"),
    ("once", "önce"), ("birakilmali", "bırakılmalı"), ("Agir", "Ağır"),
    ("onerilmiyor", "önerilmiyor"), ("goz", "göz"), ("Insulin", "İnsülin"),
    ("sulfonilure", "sülfonilüre"), ("dusuk", "düşük"), ("seker", "şeker"),
    ("ilacin", "ilacın"), ("gozden gecirilir", "gözden geçirilir"),
    ("gorulur", "görülür"), ("arastirilmali", "araştırılmalı"),
    ("sinirina gore", "sınırına göre"), ("sinirli", "sınırlı"),
    ("degerlendirilmeli", "değerlendirilmeli"), ("donem", "dönem"),
    ("bobrek", "böbrek"), ("ayari", "ayarı"), ("basina", "başına"),
    ("degil", "değil"), ("sivi kaybi", "sıvı kaybı"),
    ("ust sinirin", "üst sınırın"), ("ust siniri", "üst sınırı"),
    ("kati", "katı"), ("acisindan", "açısından"), ("kurali", "kuralı"),
    ("karin agrisiyla", "karın ağrısıyla"), ("ilac", "ilaç"),
    ("lipazi", "lipazı"), ("yukseltiyor", "yükseltiyor"),
    ("degerlendirilemedi", "değerlendirilemedi"), ("duzeyinde", "düzeyinde"),
    ("tani", "tanı"), ("netlesmeli", "netleşmeli"), ("esigi", "eşiği"),
    ("onayli", "onaylı"), ("kullanimi", "kullanımı"),
    ("yetmezligi", "yetmezliği"), ("yuksek", "yüksek"),
    ("dikkatli kullan", "dikkatli kullan"), ("siniri", "sınırı"),
    ("Tum", "Tüm"), ("Dogru", "Doğru"), ("gore", "göre"),
    ("ayrim", "ayrım"), ("Sizinti", "Sızıntı"), ("sizinti", "sızıntı"),
    ("satira", "satıra"), ("baslangic", "başlangıç"), ("Baslangic", "Başlangıç"),
    ("kisiye", "kişiye"), ("Once cogalt", "Önce çoğalt"),
    ("rastgele bol", "rastgele böl"), ("Egitim", "Eğitim"),
    ("sizintili", "sızıntılı"), ("ayni", "aynı"),
    ("disarida", "dışarıda"), ("Disarida", "Dışarıda"),
    ("birakma", "bırakma"), ("calismanin", "çalışmanın"),
    ("diger", "diğer"), ("egitimde", "eğitimde"),
    ("calismayi", "çalışmayı"), ("Karsilastirma", "Karşılaştırma"),
    ("ortalamasi", "ortalaması"), ("sec", "seç"), ("olc", "ölç"),
    ("puani", "puanı"), ("calisma", "çalışma"), ("degisim", "değişim"),
    ("kullanildi", "kullanıldı"), ("kullanilmadi", "kullanılmadı"),
    ("arasi", "arası"), ("Farkli", "Farklı"), ("yontemi", "yöntemi"),
    ("yuzdeye", "yüzdeye"), ("cevrilen", "çevrilen"),
    ("birakilinca", "bırakılınca"), ("kotu", "kötü"),
    ("gercek", "gerçek"), ("hizli", "hızlı"), ("artis", "artış"),
    ("bolundu", "bölündü"), ("yaklasik", "yaklaşık"),
    ("birakan", "bırakan"), ("ort", "ort."), ("dogru", "doğru"),
    ("kollari", "kolları"), ("farki", "farkı"),
]

UYARI_TR = {
    "2,4 mg uzeri doz makale verisinde yok; tahmin uzatmadir.": "2,4 mg üzeri doz makale verisinde yok; tahmin, verinin dışına uzatmadır.",
    "104 haftadan uzun sure makale verisinde yok.": "104 haftadan uzun süre makale verisinde yok.",
    "Diyabeti olmayanlarda yalniz 2,4 mg calisilmis; dusuk dozlar uzatmadir.": "Diyabeti olmayanlarda yalnız 2,4 mg çalışılmış; düşük dozlar uzatmadır.",
    "Diyabetlilerde 2,4 mg yalniz STEP 2'de calisilmis.": "Diyabetlilerde 2,4 mg yalnız STEP 2'de çalışılmış.",
    "BMI makalelerdeki aralik disinda (kol ortalamalari 29-39).": "BMI makalelerdeki aralığın dışında (kol ortalamaları 29–39).",
    "'Yasam tarzi' plasebo etkisi STEP calismalarindan; programsiz kullanimda daha az olabilir.":
        "Programın plasebo etkisi STEP çalışmalarından; programsız kullanımda daha az olabilir.",
}


def _tr(s: str) -> str:
    for a, b in sorted(_TR_KELIME, key=lambda x: -len(x[0])):
        s = re.sub(rf"(?<![\wçğıöşüÇĞİÖŞÜ]){re.escape(a)}(?![\wçğıöşüÇĞİÖŞÜ])", b, s)
    return s


def _uyari_tr(u: str) -> str:
    return UYARI_TR.get(u, u)


def _tr_hata(h: Exception) -> str:
    m = str(h)
    if "STEP verisi yok" in m:
        return "Bu doz için STEP verisi yok. Diyabetsiz: plasebo ya da 2,4 mg; diyabetli: plasebo, 1,0 ya da 2,4 mg."
    if "altinda" in m:
        return "BMI simülasyondaki aralığın altında (diyabetsizde 30, diyabetlide 27)."
    if "ustunde" in m:
        return f"BMI {UST_BMI} üstünde: BMI etkisi bu uca uzatılınca güvenilir değil."
    return m


def _f(x: float, n: int = 1, isaret: bool = False) -> str:
    t = f"{x:+.{n}f}" if isaret else f"{x:.{n}f}"
    return t.replace(".", ",").replace("-", "−")


def _eh(v: Any) -> Optional[bool]:
    if isinstance(v, bool):
        return v
    if v in (None, "", "Bilinmiyor"):
        return None
    return v == "Evet"


def _bmi(boy: float, kilo: float) -> float:
    return kilo / (boy / 100.0) ** 2


def _gunluk(mesaj: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {mesaj}", flush=True)


# ============================================================== 1. Hasta API
class HastaIstek(BaseModel):
    cinsiyet: str = "Kadın"
    yas: Optional[float] = 46
    boy: float = 165
    kilo: float = 104
    diyabet: Any = "Hayır"
    doz: float = 2.4
    eh: Dict[str, Any] = {}
    kan: Dict[str, Optional[float]] = {}


def hasta_hesapla(req: HastaIstek) -> Dict[str, Any]:
    if not (120 <= req.boy <= 220):
        raise HTTPException(400, "Boy 120–220 cm arasında olmalı.")
    if not (30 <= req.kilo <= 300):
        raise HTTPException(400, "Kilo 30–300 kg arasında olmalı.")

    h: Dict[str, Any] = {"yas": req.yas if req.yas else None, "tip2": _eh(req.diyabet)}
    for a, _ in EH_SORULAR:
        h[a] = _eh(req.eh.get(a, "Bilinmiyor"))
    for a, _ in KAN_SORULAR:
        v = req.kan.get(a)
        if v is not None and v != "":
            v = float(v)
            lo, hi = ARALIK[a]
            if not (lo <= v <= hi):
                raise HTTPException(400, f"{KAN_TR[a]} {lo}–{hi} arasında olmalı.")
            h[a] = v
        else:
            h[a] = None

    karar, bulgular, eksik = on_kontrol_sonuc(h)
    sirali = []
    for duzey in (ENGEL, HEKIM, BILGI):
        for d, mesaj, kaynak in bulgular:
            if d == duzey:
                sirali.append({"duzey": d, "mesaj": _tr(mesaj), "kaynak": _tr(kaynak)})

    eksik_ad = [TR.get(a, "Yaş") for a in eksik]
    engel_var = any(d == ENGEL for d, _, _ in bulgular)
    hekim_var = any(d == HEKIM for d, _, _ in bulgular)
    durum = "engel" if engel_var else ("hekim" if hekim_var else ("eksik" if eksik else "uygun"))

    bmi = _bmi(req.boy, req.kilo)
    kadin = req.cinsiyet == "Kadın"
    sim: Optional[Dict[str, Any]] = None
    sim_hata: Optional[str] = None
    seri: List[Dict[str, float]] = []

    if engel_var:
        sim_hata = "Prospektüste engel olduğu için kilo tahmini gösterilmiyor."
    elif h["tip2"] is None:
        sim_hata = "Kilo tahmini için Tip 2 diyabet sorusunu (Evet / Hayır) seçin."
    else:
        dz = bool(h["tip2"])
        try:
            r68 = tahmin(kadin, bmi, dz, req.doz, 68)
            p68 = tahmin(kadin, bmi, dz, 0.0, 68)
            kg_deg = req.kilo * r68["ortalama"] / 100.0
            sim = {
                "ortalama": round(float(r68["ortalama"]), 2),
                "alt80": round(float(r68["alt80"]), 2),
                "ust80": round(float(r68["ust80"]), 2),
                "p5": round(float(r68["p5"]), 4),
                "p10": round(float(r68["p10"]), 4),
                "kg_degisim": round(float(kg_deg), 2),
                "hedef_kg": round(float(req.kilo + kg_deg), 2),
                "plasebo_ortalama": round(float(p68["ortalama"]), 2),
                "plasebo_kg": round(float(req.kilo * (1.0 + p68["ortalama"] / 100.0)), 2),
            }
            for w in range(1, 69):
                ri = tahmin(kadin, bmi, dz, req.doz, w)
                rp = tahmin(kadin, bmi, dz, 0.0, w)
                seri.append({
                    "hafta": w,
                    "ilac": round(float(ri["ortalama"]), 2),
                    "alt80": round(float(ri["alt80"]), 2),
                    "ust80": round(float(ri["ust80"]), 2),
                    "plasebo": round(float(rp["ortalama"]), 2),
                    "kg": round(float(req.kilo * (1.0 + ri["ortalama"] / 100.0)), 2),
                    "plasebo_kg": round(float(req.kilo * (1.0 + rp["ortalama"] / 100.0)), 2),
                })
        except ValueError as err:
            sim_hata = _tr_hata(err)

    return {
        "bmi": round(bmi, 1),
        "karar": _tr(karar),
        "durum": durum,
        "bulgular": sirali,
        "eksik": eksik_ad,
        "sim": sim,
        "sim_hata": sim_hata,
        "seri": seri,
        "uyari": UYARI,
    }


# ============================================================== 2. Dijital İğne API
TAKVIM_SECENEK = {v[0]: k for k, v in igne.TAKVIMLER.items()}
KENDI = "Kendi takvimim"


class IgneIstek(BaseModel):
    diyabet: bool = False
    boy: float = 170
    kilo: float = 110
    hba1c: float = 8.2
    program: bool = True
    takvim: str = "4"  # "1".."4" or "kendi"
    hafta: int = 68
    kendi: str = "0.25 0.25 0.25 0.25 0.5"
    atlanan: str = ""
    birakma: Optional[int] = None


def _parse_atlanan(metin: str, hafta: int) -> List[int]:
    if not metin or not metin.strip():
        return []
    try:
        w = [int(float(x)) for x in metin.replace(";", ",").split(",") if x.strip()]
    except ValueError as exc:
        raise HTTPException(400, "Atlanan haftaları virgülle yazın (örnek: 10, 11).") from exc
    return [x for x in w if 1 <= x <= hafta]


def _build_dozlar(takvim: str, hafta: int, kendi: str) -> np.ndarray:
    if takvim == "kendi":
        try:
            x = [float(v.replace(",", ".")) for v in kendi.replace(";", " ").replace(",", " ").split() if v.strip()]
        except ValueError as exc:
            raise HTTPException(400, "Kendi takviminizde dozları boşlukla ayırın (örnek: 0.25 0.25 0.5 1).") from exc
        if not x or min(x) < 0:
            raise HTTPException(400, "Kendi takviminiz için en az bir geçerli doz yazın.")
        return np.array((x + [x[-1]] * hafta)[:hafta], dtype=float)
    if takvim not in igne.TAKVIMLER:
        raise HTTPException(400, "Geçersiz doz takvimi seçimi.")
    _, ad, hedef = igne.TAKVIMLER[takvim]
    return M.takvim(ad, hedef, hafta)


def igne_hesapla(req: IgneIstek) -> Dict[str, Any]:
    if not (MAKALE_D / "cikti" / "parametreler.npz").exists():
        raise HTTPException(500, "Makale modeli henüz öğrenilmemiş.")
    if not (120 <= req.boy <= 220):
        raise HTTPException(400, "Boy 120–220 cm arasında olmalı.")
    if not (30 <= req.kilo <= 300):
        raise HTTPException(400, "Kilo 30–300 kg arasında olmalı.")
    hafta = int(max(4, min(104, req.hafta)))
    bmi = _bmi(req.boy, req.kilo)
    a1c = float(req.hba1c) if req.diyabet else 8.2
    if req.diyabet and not (5 <= a1c <= 14):
        raise HTTPException(400, "Başlangıç HbA1c %5–14 arasında olmalı.")

    prg = "yasam tarzi" if req.program else "standart"
    tam = _build_dozlar(req.takvim, hafta, req.kendi)
    dozlar = tam.copy()
    for w in _parse_atlanan(req.atlanan, hafta):
        dozlar[w - 1] = 0.0
    if req.birakma is not None and req.birakma > 0:
        if not (1 <= req.birakma <= hafta):
            raise HTTPException(400, f"Bırakma haftası 1–{hafta} arasında olmalı.")
        dozlar[int(req.birakma) - 1:] = 0.0

    s = igne.hesapla(dozlar, req.diyabet, bmi, req.kilo, a1c, prg)
    kesinti = not np.array_equal(dozlar, tam)
    t = igne.hesapla(tam, req.diyabet, bmi, req.kilo, a1c, prg) if kesinti else None

    seri = []
    for i in range(len(s["hafta"])):
        row = {
            "hafta": int(s["hafta"][i]),
            "doz": round(float(s["doz"][i]), 2),
            "ilac_duzeyi": round(float(s["ilac_duzeyi"][i]), 2),
            "kilo": round(float(s["kilo"][i]), 2),
            "kilo_alt": round(float(s["kilo_alt"][i]), 2),
            "kilo_ust": round(float(s["kilo_ust"][i]), 2),
            "kg": round(float(s["kg"][i]), 1),
        }
        if req.diyabet:
            row["hba1c"] = round(float(s["hba1c"][i]), 2)
        if t is not None:
            row["tam_ilac"] = round(float(t["ilac_duzeyi"][i]), 2)
            row["tam_kilo"] = round(float(t["kilo"][i]), 2)
            row["tam_kg"] = round(float(t["kg"][i]), 1)
            if req.diyabet:
                row["tam_hba1c"] = round(float(t["hba1c"][i]), 2)
        seri.append(row)

    sec = sorted(set(list(range(3, hafta, 4)) + [hafta - 1]))
    tablo = [seri[i] for i in sec]
    son = seri[-1]
    uyari_list = [_uyari_tr(u) for u in igne.uyarilar(dozlar, req.diyabet, bmi, prg)]

    ozet = {
        "hafta": hafta,
        "bmi": round(bmi, 1),
        "son_kilo_pct": son["kilo"],
        "son_kg": son["kg"],
        "kg_fark": round(son["kg"] - req.kilo, 1),
        "son_hba1c": son.get("hba1c"),
        "son_ilac": son["ilac_duzeyi"],
        "kesinti": kesinti,
        "kesintisiz_kilo_pct": son.get("tam_kilo") if kesinti else None,
        "kesinti_fark_puan": round(son["kilo"] - son["tam_kilo"], 1) if kesinti else None,
        "uyarilar": uyari_list,
    }
    return {"ozet": ozet, "seri": seri, "tablo": tablo, "uyari": UYARI}


# ============================================================== 3. Foto ile İstek
MODEL_KLASORU = ISTAH_D / "modeller"
BMI_GRUP = [(18.5, 18), (25, 25), (30, 30), (999, 80)]
YAS_GRUP = [(18, 10), (40, 40), (999, 80)]
SENARYO = [
    ("Düşük senaryo (−%24; Blundell 2017, 1 mg)", 0.24),
    ("Yüksek senaryo (−%35; Friedrichsen 2021, 2,4 mg)", 0.35),
]
# Blundell 2017 (1,0 mg -> -%24) ve Friedrichsen 2021 (2,4 mg -> -%35) çıpalarından geçen analitik Emax eğrisi
EC50_ISTAH = (2.4 * (0.35 / 0.24) - 2.4) / (2.4 - 0.35 / 0.24)   # ≈ 1.1681 mg
E_MAX_ISTAH = 0.24 * (EC50_ISTAH + 1.0)                           # ≈ 0.5204 (%52.04)
_ONBELLEK: Dict[str, Any] = {}


def _model_yukle():
    import joblib
    yollar = {
        k: MODEL_KLASORU / f
        for k, f in (
            ("g1", "gorev1_yemek_siniflandirici.joblib"),
            ("g2", "gorev2_istek.joblib"),
            ("g3", "gorev3_profil_istek.joblib"),
        )
    }
    return {k: joblib.load(p) for k, p in yollar.items() if p.exists()}


def _oznitelik(img: Image.Image, ad: str) -> np.ndarray:
    import torch
    if ad in _ONBELLEK:
        islem, m = _ONBELLEK[ad]
    else:
        if ad == "CLIP":
            from transformers import CLIPProcessor, CLIPModel
            islem = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
        elif ad == "FoodViT":
            from transformers import AutoImageProcessor, AutoModel
            islem = AutoImageProcessor.from_pretrained("nateraw/food")
            m = AutoModel.from_pretrained("nateraw/food").eval()
        elif ad == "EffNet":
            import timm
            m = timm.create_model("efficientnet_b0", pretrained=True, num_classes=0).eval()
            islem = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))
        else:
            raise ValueError(f"'{ad}' öznitelikleri yeni fotoğraftan çıkarılamaz.")
        _ONBELLEK[ad] = (islem, m)

    img = img.convert("RGB")
    with torch.no_grad():
        if ad == "CLIP":
            o = m.get_image_features(**islem(images=[img], return_tensors="pt"))
            o = getattr(o, "pooler_output", o)
            return (o / o.norm(dim=-1, keepdim=True)).numpy()
        if ad == "FoodViT":
            return m(**islem(images=[img], return_tensors="pt")).last_hidden_state[:, 0].numpy()
        return m(islem(img)[None]).numpy()


def _profil(cinsiyet: str, diyet: str, yas: float, bmi: float):
    yb = next(b for s, b in YAS_GRUP if yas <= s)
    bb = next(b for s, b in BMI_GRUP if bmi < s)
    return (
        np.array(
            [[cinsiyet == "Kadın", diyet == "Vejetaryen", {10: 0, 40: 0.5, 80: 1}[yb], {18: 0, 25: 1 / 3, 30: 2 / 3, 80: 1}[bb]]],
            np.float32,
        ),
        bb,
    )


def _paket_tahmin(p: Dict[str, Any], Xi: np.ndarray, Xd: np.ndarray) -> float:
    if p["tur"] == "pca_xgb":
        return float(np.clip(p["xgb"].predict(np.hstack([p["pca"].transform(Xi), Xd])), 0, 100)[0])
    X = [Xi] + ([Xd] if p["profil"] else [])
    if p["etkilesim"]:
        X += [Xi * Xd[:, [0]], Xi * Xd[:, [1]], Xi * Xd[:, [3]]]
    return float(np.clip(p["boru"].predict(np.hstack(X)), 0, 100)[0])


def foto_hesapla(img: Image.Image, cinsiyet: str, diyet: str, yas: float, boy: float, kilo: float) -> Dict[str, Any]:
    paket = _model_yukle()
    if "g1" not in paket or "g2" not in paket:
        return {"hata": f"Model dosyaları `{MODEL_KLASORU.relative_to(KOK)}/` klasöründe bulunamadı."}
    try:
        import torch, transformers  # noqa: F401
    except ImportError:
        return {"hata": "torch ve transformers kurulu değil."}

    g1, g2 = paket["g1"], paket["g2"]
    olas = float(g1["model"].predict_proba(_oznitelik(img, g1["oznitelik"]))[0, 1])
    if olas < 0.5:
        return {
            "yemek_mi": False,
            "yemek_olasiligi": round(olas * 100, 1),
            "mesaj": "Model bu fotoğrafı yemek olarak görmediği için istek puanı hesaplanmadı.",
        }

    ad2 = g2["model_adi"].split(" (")[0]
    X2 = np.hstack([_oznitelik(img, p) for p in ad2.split("+")])
    genel = float(np.clip(g2["model"].predict(X2)[0], 0, 100))

    sonuc: Dict[str, Any] = {
        "yemek_mi": True,
        "yemek_olasiligi": round(olas * 100, 1),
        "genel_puan": round(genel, 1),
        "model_adi": g2["model_adi"],
    }

    if "g3" in paket and boy and kilo:
        bmi = _bmi(boy, kilo)
        Xd, bb = _profil(cinsiyet, diyet, yas, bmi)
        clip = _oznitelik(img, "CLIP")
        p = _paket_tahmin(paket["g3"], clip, Xd)
        ad_bmi = {18: "zayıf", 25: "normal", 30: "fazla kilolu", 80: "obez"}[bb]
        normal = _paket_tahmin(paket["g3"], clip, _profil(cinsiyet, diyet, yas, 22)[0])
        sonuc.update({
            "bmi": round(bmi, 1),
            "bmi_grubu": ad_bmi,
            "profil_puan": round(p, 1),
            "normal_puan": round(normal, 1),
            "normal_fark": round(p - normal, 1),
            "senaryolar": [
                {"ad": k, "oran": int(o * 100), "puan": round(p * (1.0 - o), 1)}
                for k, o in SENARYO
            ],
        })
    return sonuc


# ============================================================== 4. Sonuçlar
GRAFIKLER = [
    ("1_dogrulama", KILO_D / "cikti" / "1_dogrulama.png", "Kilo modülü: STEP doğrulaması", "Simülasyonun yayımlanan STEP klinik çalışmalarıyla karşılaştırması."),
    ("2_kilo_egrisi", KILO_D / "cikti" / "2_kilo_egrisi.png", "Kilo modülü: 68 haftalık kilo eğrisi", "İlaç ve plasebo kollarında haftalara göre ortalama kilo değişimi."),
    ("3_veri_sizintisi", KILO_D / "cikti" / "3_veri_sizintisi.png", "Kilo modülü: Veri sızıntısı etkisi", "Kişiye göre bölme ile hatalı satıra göre bölmenin karşılaştırması."),
    ("4_gercek_tutarsizlik", KILO_D / "cikti" / "4_gercek_tutarsizlik.png", "Kilo modülü: Gerçek veride tutarsızlık", "NHANES verisindeki anket ve ölçüm tutarsızlıkları."),
    ("5_disarida_birakma", MAKALE_D / "cikti" / "5_disarida_birakma.png", "Makale modeli: Çalışmayı dışarıda bırakma", "Modelin hiç görmediği klinik çalışmadaki tahmin hatası."),
    ("6_dijital_igne", MAKALE_D / "cikti" / "6_dijital_igne.png", "Dijital iğne: İlaç düzeyi ve etki", "Doz takvimi, atlanan haftalar ve bırakma senaryoları."),
    ("shap_istek", ISTAH_D / "cikti_cpu" / "shap_istek.png", "Foto modülü: SHAP özellik önemi", "Yemek görsellerinde istek puanını en çok etkileyen CSV özellikleri."),
]
GRAFIK_MAP = {gid: p for gid, p, _, _ in GRAFIKLER}


def _df_to_records(df: pd.DataFrame) -> Dict[str, Any]:
    cols = list(df.columns)
    rows = []
    for _, r in df.iterrows():
        satir = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                satir.append("" if np.isnan(v) else f"{float(v):.10g}".replace(".", ",").replace("-", "−"))
            else:
                satir.append("" if pd.isna(v) else str(v))
        rows.append(satir)
    return {"kolonlar": cols, "satirlar": rows}


def _csv_oku(yol: Path, **ad) -> pd.DataFrame:
    if not yol.exists():
        return pd.DataFrame({"Durum": [f"{yol.name} yok"]})
    d = pd.read_csv(yol).rename(columns=ad)
    for c in d.columns:
        if pd.api.types.is_string_dtype(d[c]) or d[c].dtype == object:
            d[c] = d[c].astype(str).map(_tr)
    return d


def basari_tablosu() -> pd.DataFrame:
    sat = []
    k = KILO_D / "cikti" / "dogrulama.csv"
    if k.exists():
        d = pd.read_csv(k)
        st8 = d[(d.calisma == "STEP8") & (d.olcu.str.startswith("Ortalama")) & ~d.kol.str.contains("plasebo")]
        ilac = d[(d.tur != "kalibrasyonda kullanildi") & ~d.kol.str.contains("plasebo")]
        if len(st8):
            r = st8.iloc[0]
            sat.append((
                "Kilo modülü",
                "Yayımlanan STEP sonuçlarıyla fark",
                f"STEP 8: simülasyon {_f(r.simulasyon)} / yayımlanan {_f(r.yayin)}",
                f"İlaç kollarında ortalama {_f(ilac.fark.abs().mean())} puan fark",
            ))
    k = KILO_D / "cikti" / "model_skorlari.csv"
    if k.exists():
        d = pd.read_csv(k).set_index("model")
        r, tavan = d.loc["Dogrusal model"], d.loc["Ust sinir (gercek formul)"]
        sat.append((
            "Kilo tahmini",
            "R² · ortalama mutlak hata · %80 aralığın tutması",
            f"{_f(r.R2, 2)} · {_f(r.MAE)} · %{_f(100 * r.kapsama_80)}",
            f"Ulaşılabilir en yüksek R²: {_f(tavan.R2, 3)} (kişisel sonuçlar simülasyon)",
        ))
    k = MAKALE_D / "cikti" / "dogrulama.csv"
    if k.exists():
        d = pd.read_csv(k)
        h = lambda a: d.loc[d.kurulum.str.contains(a, regex=False), "ortalama_mutlak_hata"]
        kilo = d[(d.sonuc == "Kilo") & d.kurulum.str.contains("(dogru)", regex=False)]
        a1c = d[d.sonuc == "HbA1c"]
        sat.append((
            "Dijital iğne",
            "Çalışmayı dışarıda bırakınca ortalama mutlak hata",
            f"Kilo {_f(kilo.ortalama_mutlak_hata.iloc[0], 2)} · HbA1c {_f(a1c.ortalama_mutlak_hata.iloc[0], 2)}",
            f"Yalnız doza bakan model: {_f(h('yalniz doz').iloc[0], 2)}",
        ))
    k = KILO_D / "cikti" / "anormal_kayit.csv"
    if k.exists():
        d = pd.read_csv(k).set_index("yontem")
        r = d.loc["Isolation Forest"]
        sabit = d[d.index.str.startswith("Sabit")].iloc[0]
        sat.append((
            "Anomali tespiti",
            "Eklenen hataları yakalama · alarm doğruluğu",
            f"Isolation Forest %{_f(100 * r.yakalanan)} · %{_f(100 * r.alarm_dogrulugu, 0)}",
            f"Sabit sınırlar %{_f(100 * sabit.yakalanan)}; gerçek BMI 55 üstünde yanlış alarm %{_f(100 * r.gercek_BMI55_ustu_yanlis_alarm_orani)}",
        ))
    k1, k2 = ISTAH_D / "cikti_cpu" / "gorev1_siniflandirma.csv", ISTAH_D / "cikti_cpu" / "gorev2_istek_puani.csv"
    if k1.exists() and k2.exists():
        g1 = pd.read_csv(k1).iloc[0]
        g2 = pd.read_csv(k2).sort_values("cv_R2", ascending=False).iloc[0]
        sat.append(("Foto modülü (CSV)", "Yemek mi eşya mı: F1 · doğruluk · AUC", f"{_f(g1.test_F1, 2)} · {_f(g1.test_Acc, 2)} · {_f(g1.test_AUC, 2)}", "Model çapraz doğrulamayla seçildi"))
        sat.append(("Foto modülü (CSV)", "İstek puanı: R²", f"{_f(g2.test_R2, 2)} ({g2.model})", "Model çapraz doğrulamayla seçildi"))
    sat.append((
        "Foto modülü (CLIP)",
        "F1 · genel istek R² · profil istek R²",
        "0,99 · 0,51 · 0,32 (CV ağırlıklı)",
        "5 katlı kopya-gruplu çapraz doğrulamayla seçildi (yerel modeller aktif)",
    ))
    return pd.DataFrame(sat, columns=["Modül", "Ne ölçüldü", "Sonuç", "Karşılaştırma / Not"])


def sizinti_tablosu() -> pd.DataFrame:
    sat = []
    k = KILO_D / "cikti" / "sizinti.csv"
    if k.exists():
        for _, r in pd.read_csv(k).iterrows():
            sat.append(("Kilo modülü", _tr(f"{r['hedef']}: {r['kurulum']}"), f"R² {_f(r['mean'], 2)}"))
    k = KILO_D / "cikti" / "sentetik_sizinti.csv"
    if k.exists():
        for _, r in pd.read_csv(k).iterrows():
            sat.append(("Sentetik veri", _tr(r["kurulum"]), f"R² {_f(r['mean'], 2)}"))
    k = MAKALE_D / "cikti" / "dogrulama.csv"
    if k.exists():
        for _, r in pd.read_csv(k).iterrows():
            sat.append(("Makale modeli", _tr(f"{r['sonuc']}: {r['kurulum']}"), f"ort. mutlak hata {_f(r['ortalama_mutlak_hata'], 2)}"))
    k = ISTAH_D / "cikti_cpu" / "sizinti.csv"
    if k.exists():
        for _, r in pd.read_csv(k).iterrows():
            sat.append(("Foto modülü", _tr(r["kurulum"]), f"R² {_f(r['test_R2_ort'], 2)}"))
    return pd.DataFrame(sat, columns=["Modül", "Kurulum", "Skor"])


# ============================================================== FastAPI App
fastapi_app = FastAPI(title="Semaglutid Projesi")
LAST_PING = time.time()
fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@fastapi_app.get("/", response_class=HTMLResponse)
def ana_sayfa():
    global LAST_PING
    LAST_PING = time.time()
    html_yolu = KOK / "arayuz.html"
    return HTMLResponse(html_yolu.read_text(encoding="utf-8"))


@fastapi_app.post("/api/ping")
def api_ping():
    global LAST_PING
    LAST_PING = time.time()
    return JSONResponse({"ok": True})


@fastapi_app.post("/api/hasta")
def api_hasta(req: HastaIstek):
    return JSONResponse(hasta_hesapla(req))


@fastapi_app.post("/api/igne")
def api_igne(req: IgneIstek):
    return JSONResponse(igne_hesapla(req))


@fastapi_app.post("/api/foto")
def api_foto(
    file: UploadFile = File(...),
    cinsiyet: str = Form("Kadın"),
    diyet: str = Form("Omnivor"),
    yas: float = Form(35),
    boy: float = Form(170),
    kilo: float = Form(100),
):
    raw = file.file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(400, "Geçerli bir resim dosyası yükleyin (JPG, PNG, WEBP).") from exc
    try:
        return JSONResponse(foto_hesapla(img, cinsiyet, diyet, yas, boy, kilo))
    except Exception as exc:
        _gunluk(f"Foto puanlama hatası: {type(exc).__name__}: {exc}")
        return JSONResponse({"hata": f"Fotoğraf işlenirken hata oluştu: {exc}"}, status_code=500)


class FotoIstahEgriIstek(BaseModel):
    baz_puan: float
    boy: float = 170.0
    kilo: float = 100.0
    diyabet: bool = False
    program: bool = True
    takvim: str = "4"  # "1".."4"
    hafta: int = 68
    atlanan: str = ""
    birakma: Optional[int] = None


def _emax_baskilama(ilac_duzeyi: np.ndarray) -> np.ndarray:
    c = np.maximum(np.asarray(ilac_duzeyi, dtype=float), 0.0)
    return (E_MAX_ISTAH * c) / (EC50_ISTAH + c)


def _gecikmeli_baskilama(hedef: np.ndarray, yario: float = 1.0) -> np.ndarray:
    if yario <= 0.01:
        return hedef.copy()
    k = 1.0 - np.exp(-np.log(2.0) / yario)
    out = np.zeros_like(hedef, dtype=float)
    cur = 0.0
    for i, h in enumerate(hedef):
        cur = cur + k * (h - cur)
        out[i] = cur
    return out


def foto_istah_egri_hesapla(req: FotoIstahEgriIstek) -> Dict[str, Any]:
    if not (MAKALE_D / "cikti" / "parametreler.npz").exists():
        raise HTTPException(500, "Makale modeli bulunamadı.")
    hafta = int(max(4, min(104, req.hafta)))
    bmi = _bmi(req.boy, req.kilo)
    prg = "yasam tarzi" if req.program else "standart"
    baz = float(np.clip(req.baz_puan, 0.0, 100.0))

    def _tek_takvim(tkv_kod: str, kesintili: bool = False):
        tam = _build_dozlar(tkv_kod, hafta, "")
        dozlar = tam.copy()
        if kesintili:
            for w in _parse_atlanan(req.atlanan, hafta):
                dozlar[w - 1] = 0.0
            if req.birakma is not None and 1 <= req.birakma <= hafta:
                dozlar[int(req.birakma) - 1:] = 0.0
        s = igne.hesapla(dozlar, req.diyabet, bmi, req.kilo, 8.2, prg)
        bask = _gecikmeli_baskilama(_emax_baskilama(s["ilac_duzeyi"]), yario=1.0)
        puan = np.clip(baz * (1.0 - bask), 0.0, 100.0)
        seri = [{
            "hafta": 0,
            "doz": 0.0,
            "ilac_duzeyi": 0.0,
            "baskilama_pct": 0.0,
            "istah_puani": round(baz, 1),
            "kg": round(req.kilo, 1),
        }]
        for i in range(len(s["hafta"])):
            seri.append({
                "hafta": int(s["hafta"][i]),
                "doz": round(float(s["doz"][i]), 2),
                "ilac_duzeyi": round(float(s["ilac_duzeyi"][i]), 2),
                "baskilama_pct": round(float(bask[i] * 100.0), 1),
                "istah_puani": round(float(puan[i]), 1),
                "kg": round(float(s["kg"][i]), 1),
            })
        return seri, not np.array_equal(dozlar, tam)

    sec_seri, kesinti = _tek_takvim(req.takvim, kesintili=True)
    # 4 standart doz takviminin tamamını tek grafikte karşılaştırmak için hesapla
    karsilastirma = []
    ad_kisa = {
        "4": "Wegovy 2,4 mg",
        "3": "Ozempic 2 mg",
        "2": "Ozempic 1 mg",
        "1": "Ozempic 0,5 mg",
    }
    for kod in ("4", "3", "2", "1"):
        seri_k, _ = _tek_takvim(kod, kesintili=False)
        karsilastirma.append({
            "kod": kod,
            "ad": ad_kisa[kod],
            "son_puan": seri_k[-1]["istah_puani"],
            "son_baskilama_pct": seri_k[-1]["baskilama_pct"],
            "puanlar": [x["istah_puani"] for x in seri_k],
        })

    # Haftalık tablo: 0, 4, 8, ... ve son hafta
    sec_indeks = sorted(set([0] + list(range(4, hafta + 1, 4)) + [hafta]))
    tablo = [sec_seri[i] for i in sec_indeks]
    en_dusuk = min(sec_seri, key=lambda x: x["istah_puani"])
    tam_sec = next(k for k in karsilastirma if k["kod"] == req.takvim)

    return {
        "baz_puan": round(baz, 1),
        "secilen_kod": req.takvim,
        "secilen_ad": ad_kisa.get(req.takvim, "Seçilen Takvim"),
        "hafta": hafta,
        "kesinti": kesinti,
        "emax": {"e_max_pct": round(E_MAX_ISTAH * 100.0, 1), "ec50_mg": round(EC50_ISTAH, 2)},
        "ozet": {
            "son_puan": sec_seri[-1]["istah_puani"],
            "son_baskilama_pct": sec_seri[-1]["baskilama_pct"],
            "en_dusuk_puan": en_dusuk["istah_puani"],
            "en_dusuk_hafta": en_dusuk["hafta"],
            "son_kg": sec_seri[-1]["kg"],
            "kesintisiz_son_puan": tam_sec["son_puan"],
        },
        "seri": sec_seri,
        "karsilastirma": karsilastirma,
        "tablo": tablo,
    }


@fastapi_app.post("/api/foto-istah-egri")
def api_foto_istah_egri(req: FotoIstahEgriIstek):
    return JSONResponse(foto_istah_egri_hesapla(req))


@fastapi_app.get("/api/sonuclar")
def api_sonuclar():
    dogr = _csv_oku(
        KILO_D / "cikti" / "dogrulama.csv",
        calisma="Çalışma", kol="Kol", olcu="Ölçü", yayin="Yayımlanan",
        simulasyon="Simülasyon", fark="Fark", tur="Not",
    )
    anom = _csv_oku(
        MAKALE_D / "cikti" / "anomali.csv",
        kontrol="Kontrol", nerede="Nerede", ayrinti="Ayrıntı",
    )
    grafikler = [
        {"id": gid, "baslik": baslik, "aciklama": aciklama, "url": f"/grafik/{gid}"}
        for gid, p, baslik, aciklama in GRAFIKLER
        if p.exists()
    ]
    return JSONResponse({
        "basari": _df_to_records(basari_tablosu()),
        "sizinti": _df_to_records(sizinti_tablosu()),
        "dogrulama": _df_to_records(dogr),
        "anomali": _df_to_records(anom),
        "grafikler": grafikler,
        "foto_model_hazir": (MODEL_KLASORU / "gorev1_yemek_siniflandirici.joblib").exists(),
    })


@fastapi_app.get("/grafik/{gid}")
def api_grafik(gid: str):
    p = GRAFIK_MAP.get(gid)
    if not p or not p.exists():
        raise HTTPException(404, "Grafik bulunamadı.")
    return FileResponse(str(p), media_type="image/png")


if __name__ == "__main__":
    _gunluk(f"Semaglutid Projesi başlatılıyor -> http://127.0.0.1:7860 (Python {sys.version.split()[0]})")
    if "--paylas" in sys.argv:
        _gunluk("Not: Yerel sunucu 0.0.0.0:7860 üzerinde açılıyor.")
        uvicorn.run(fastapi_app, host="0.0.0.0", port=7860, log_level="warning")
    else:
        uvicorn.run(fastapi_app, host="127.0.0.1", port=7860, log_level="warning")
