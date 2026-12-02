"""Sentetik hastane randevu veri seti (No-Show). Gercek hasta verisi DEGILDIR."""
import numpy as np, pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
N = 2500
sigmoid = lambda z: 1 / (1 + np.exp(-z))

department = rng.choice(["Dahiliye","Kardiyoloji","Ortopedi","Göz","Dermatoloji","Çocuk Sağlığı"], N,
                        p=[.25,.15,.17,.14,.14,.15])
age = np.clip(rng.normal(41, 17, N), 18, 92).round().astype(int)
kid = department == "Çocuk Sağlığı"
age[kid] = rng.integers(1, 15, kid.sum())
gender = rng.choice(["Kadın","Erkek"], N, p=[.54,.46])
distance_km = np.round(rng.gamma(2.2, 4.0, N) + 0.5, 1)
lead_time_days = np.clip(rng.gamma(2.0, 6.0, N), 0, 60).round().astype(int)
previous_appointments = rng.poisson(4, N)
previous_no_shows = rng.binomial(previous_appointments, 0.15)
appointment_hour = rng.integers(8, 17, N)
weekday = rng.choice(["Pazartesi","Salı","Çarşamba","Perşembe","Cuma"], N)
has_sms_reminder = rng.choice([0, 1], N, p=[.35, .65])
insurance_type = rng.choice(["SGK","Özel Sigorta","Sigortasız"], N, p=[.72, .18, .10])
chronic_disease = (rng.random(N) < np.clip((age - 30) / 120, .02, .5)).astype(int)

z = (0.045*lead_time_days + 0.05*distance_km + 0.45*previous_no_shows - 0.9*has_sms_reminder
     + 0.35*(appointment_hour >= 15) + 0.30*(weekday == "Pazartesi") + 0.40*(insurance_type == "Sigortasız")
     - 0.50*chronic_disease + 0.30*((age >= 18) & (age < 30)) + rng.normal(0, 0.6, N))
lo, hi = -10.0, 10.0                      # ortalama no-show orani ~%20 olacak kesisimi ikili aramayla bul
for _ in range(60):
    mid = (lo + hi) / 2
    if sigmoid(z + mid).mean() > 0.20: hi = mid
    else: lo = mid
no_show = (rng.random(N) < sigmoid(z + mid)).astype(int)

df = pd.DataFrame({
    "appointment_id": np.arange(100001, 100001 + N), "patient_age": age, "gender": gender,
    "department": department, "distance_km": distance_km, "lead_time_days": lead_time_days,
    "previous_appointments": previous_appointments, "previous_no_shows": previous_no_shows,
    "appointment_hour": appointment_hour, "weekday": weekday, "has_sms_reminder": has_sms_reminder,
    "insurance_type": insurance_type, "chronic_disease": chronic_disease, "no_show": no_show})

# ---- Bilerek eklenen veri kalitesi sorunlari ----
df.loc[rng.choice(N, 75, replace=False), "distance_km"] = np.nan                 # ~%3 eksik mesafe
idx = rng.choice(N, 150, replace=False)
df.loc[idx[:60], "insurance_type"] = "sgk"                                        # buyuk/kucuk harf
df.loc[idx[60:100], "insurance_type"] = "SGK "                                    # fazladan bosluk
df.loc[idx[100:], "insurance_type"] = "SIGORTASIZ"
df.loc[rng.choice(N, 3, replace=False), "patient_age"] = [150, 212, 999]          # imkansiz yas
df = pd.concat([df, df.sample(12, random_state=1)], ignore_index=True)            # 12 tekrar eden kayit

out = Path(__file__).resolve().parents[1] / "data" / "raw" / "dataset.csv"
df.to_csv(out, index=False, encoding="utf-8")
print("Kaydedildi:", out, df.shape)
