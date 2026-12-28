"""Proje veri setini üretir: Hızlı teslimat, 3 depo, 6 hafta.

Veri SENTETİKTİR. Gerçek bir şirkete ait değildir.

Çalıştırma (repo kök klasöründen):
    python src/veri_uret.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
(KOK / "data").mkdir(exist_ok=True)
rng = np.random.default_rng(7)

GUNLER = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
# Depo profilleri: (taban süre dk, günlük oynaklık, sipariş/gün)
DEPO = {
    "Kadıköy":  (19.0, 2.5, 9),   # hızlı ve istikrarlı
    "Beşiktaş": (16.0, 9.0, 9),   # çoğu zaman en hızlı ama çok oynak
    "Ataşehir": (21.5, 3.0, 8),   # biraz yavaş ama istikrarlı
}
tarihler = pd.date_range("2026-10-05", periods=42, freq="D")  # 5 Ekim 2026 Pazartesi

satirlar = []
sid = 100000
for t in tarihler:
    hava = rng.choice(["Güneşli", "Bulutlu", "Yağmurlu"], p=[0.5, 0.3, 0.2])
    for depo, (taban, oynak, adet) in DEPO.items():
        for _ in range(adet + int(rng.integers(-2, 3))):
            sid += 1
            saat = int(rng.choice(range(10, 23)))
            mesafe = round(float(rng.uniform(0.5, 4.0)), 1)
            sure = taban + 2.0 * mesafe + rng.normal(0, oynak)
            if hava == "Yağmurlu":
                sure += 4
            if saat in (18, 19, 20):  # akşam yoğunluğu
                sure += 3
            satirlar.append({"siparis_id": sid, "tarih": t.date().isoformat(),
                             "gun": GUNLER[t.dayofweek], "saat": saat, "depo": depo,
                             "hava": hava, "mesafe_km": mesafe,
                             "sure_dk": round(max(sure, 6.0), 1)})

df = pd.DataFrame(satirlar)

# Gerçek uç olay: 22 Ekim Perşembe, Kadıköy'de sahil yolunda kaza, yol saatlerce kapalı
m = (df["tarih"] == "2026-10-22") & (df["depo"] == "Kadıköy")
df.loc[m, "sure_dk"] = (df.loc[m, "sure_dk"] + rng.uniform(100, 140, m.sum())).round(1)

# Kirli kayıtlar (sistem hataları)
idx = rng.choice(df.index, 10, replace=False)
df.loc[idx[:4], "sure_dk"] = 0.0        # kurye "teslim et" tuşuna erken basmış
df.loc[idx[4:7], "sure_dk"] = 999.0     # sistem varsayılanı
df.loc[idx[7:], "sure_dk"] = np.nan     # kayıt düşmemiş
df = pd.concat([df, df.sample(5, random_state=3)], ignore_index=True)  # tekrar eden satırlar
df = df.sample(frac=1, random_state=11).reset_index(drop=True)
df.to_csv(KOK / "data" / "teslimatlar.csv", index=False)
print("teslimatlar.csv:", df.shape)
