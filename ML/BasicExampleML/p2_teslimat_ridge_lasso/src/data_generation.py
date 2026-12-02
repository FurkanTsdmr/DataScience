"""Sentetik kurye teslimat suresi veri seti. Gercek sirket verisi DEGILDIR."""
import numpy as np, pandas as pd
from pathlib import Path

rng = np.random.default_rng(7)
N = 3000
dates = pd.to_datetime("2026-01-01") + pd.to_timedelta(rng.integers(0, 181, N), unit="D")
hour = rng.integers(8, 21, N)
is_weekend = dates.dayofweek >= 5
region_type = rng.choice(["Şehir İçi", "Banliyö", "Kırsal"], N, p=[.60, .28, .12])
base = {"Şehir İçi": 4.0, "Banliyö": 9.0, "Kırsal": 18.0}
distance_km = np.round(np.array([rng.gamma(2.0, base[r] / 2) for r in region_type]) + 0.5, 1)
package_weight_kg = np.round(rng.gamma(2.0, 3.0, N) + 0.2, 1)
package_volume_dm3 = np.round(package_weight_kg * 6 + rng.normal(0, 4, N), 1).clip(1)   # agirlikla yuksek korelasyon
vehicle_type = np.where(package_weight_kg > 18, "Kamyonet", np.where(package_weight_kg > 8, "Van", "Motosiklet"))
rush = ((hour >= 8) & (hour <= 10)) | ((hour >= 17) & (hour <= 19))
traffic_index = np.clip(np.round(3.5 + 2.5 * rush - 1.2 * is_weekend + rng.normal(0, 1.4, N)), 1, 10).astype(int)
weather = rng.choice(["Güneşli", "Yağmurlu", "Karlı"], N, p=[.70, .24, .06])
courier_experience_months = rng.integers(1, 72, N)
stops_on_route = rng.integers(1, 9, N)
# gurultu sutunlari (hedefle GERCEK iliskisi yok)
courier_shoe_size = rng.integers(37, 47, N)
package_color_code = rng.integers(1, 7, N)
customer_id_last_digit = rng.integers(0, 10, N)

minutes = (10 + 2.4 * distance_km + 0.45 * package_weight_kg + 0.03 * package_volume_dm3 + 3.0 * traffic_index
           + 2.5 * stops_on_route - 0.06 * courier_experience_months + 6 * (weather == "Yağmurlu") + 14 * (weather == "Karlı")
           + 8 * (region_type == "Kırsal") + 3 * (vehicle_type == "Kamyonet") + rng.normal(0, 6, N)).clip(8)
minutes = np.round(minutes, 1)
complaints = rng.poisson(np.clip(minutes - 45, 0, None) / 25)      # teslimattan SONRA olusur -> sizinti tuzagi

df = pd.DataFrame({"delivery_id": np.arange(500001, 500001 + N), "order_date": dates.strftime("%Y-%m-%d"),
    "order_hour": hour, "region_type": region_type, "distance_km": distance_km, "package_weight_kg": package_weight_kg,
    "package_volume_dm3": package_volume_dm3, "vehicle_type": vehicle_type, "traffic_index": traffic_index,
    "weather": weather, "courier_experience_months": courier_experience_months, "stops_on_route": stops_on_route,
    "courier_shoe_size": courier_shoe_size, "package_color_code": package_color_code,
    "customer_id_last_digit": customer_id_last_digit, "post_delivery_complaints": complaints, "delivery_minutes": minutes})

# ---- Bilerek eklenen veri kalitesi sorunlari ----
df.loc[rng.choice(N, 120, replace=False), "courier_experience_months"] = np.nan   # ~%4 eksik
w = rng.choice(N, 140, replace=False)
df.loc[w[:70], "weather"] = df.loc[w[:70], "weather"].str.upper().str.replace("İ", "I").str.replace("Ü", "U")  # tutarsiz yazim
df.loc[w[70:], "weather"] = df.loc[w[70:], "weather"].str.lower().apply(lambda s: s + " ")                      # kucuk harf+bosluk
df.loc[rng.choice(N, 4, replace=False), "distance_km"] = -1.0                        # sensor hatasi
df.loc[rng.choice(N, 5, replace=False), "delivery_minutes"] = [480, 520, 610, 395, 700]  # arac arizasi/kayit hatasi
df = pd.concat([df, df.sample(10, random_state=3)], ignore_index=True)               # 10 tekrar eden kayit

out = Path(__file__).resolve().parents[1] / "data" / "raw" / "dataset.csv"
df.to_csv(out, index=False, encoding="utf-8"); print("Kaydedildi:", out, df.shape)
