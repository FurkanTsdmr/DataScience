import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
df_raw = pd.read_csv(ROOT / "data/raw/dataset.csv")

# ---------- Temizlik + ozellik muhendisligi (kopya uzerinde) ----------
df = df_raw.drop_duplicates().copy()
fold = str.maketrans("ŞşÜüİıĞğÇçÖö", "SsUuIiGgCcOo")
df["weather"] = df["weather"].str.strip().str.translate(fold).str.lower().map({"gunesli": "Güneşli", "yagmurlu": "Yağmurlu", "karli": "Karlı"})
df.loc[df["distance_km"] < 0, "distance_km"] = np.nan             # sensor hatasi -> eksik
df = df[df["delivery_minutes"] <= 240].copy()                     # 240 dk ustu: arac arizasi/kayit hatasi (is karari)
df["order_date"] = pd.to_datetime(df["order_date"])
df["is_weekend"] = (df["order_date"].dt.dayofweek >= 5).astype(int)
df.to_csv(ROOT / "data/processed/clean.csv", index=False)

# post_delivery_complaints: teslimattan SONRA olusur -> hedef sizintisi, kullanilmaz
X = df.drop(columns=["delivery_id", "order_date", "post_delivery_complaints", "delivery_minutes"]); y = df["delivery_minutes"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num = ["order_hour", "distance_km", "package_weight_kg", "package_volume_dm3", "traffic_index", "courier_experience_months",
       "stops_on_route", "courier_shoe_size", "package_color_code", "customer_id_last_digit", "is_weekend"]
cat = ["region_type", "vehicle_type", "weather"]
pre = lambda: ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
                                 ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(drop="first", handle_unknown="ignore"))]), cat)])
cv = KFold(5, shuffle=True, random_state=42)
models = {"Dummy (ortalama)": DummyRegressor(), "Linear Regression": LinearRegression(),
          "RidgeCV": RidgeCV(alphas=np.logspace(-3, 3, 50)), "LassoCV": LassoCV(cv=cv, random_state=42, max_iter=20000),
          "ElasticNetCV": ElasticNetCV(l1_ratio=[.2, .5, .8, .95], cv=cv, random_state=42, max_iter=20000)}

def scores(m, Xa, ya):
    p = m.predict(Xa); return mean_absolute_error(ya, p), np.sqrt(mean_squared_error(ya, p)), r2_score(ya, p)

if __name__ == "__main__":
    print("Egitim/Test:", X_train.shape, X_test.shape, "| agirlik-hacim korelasyonu:", round(df.package_weight_kg.corr(df.package_volume_dm3), 3))
    fitted = {}
    for n, m in models.items():
        fitted[n] = Pipeline([("p", pre()), ("m", m)]).fit(X_train, y_train)
        mae, rmse, r2 = scores(fitted[n], X_test, y_test); print(f"{n:20s} MAE={mae:.2f} RMSE={rmse:.2f} R2={r2:.3f}")
    print("Ridge alpha:", round(fitted["RidgeCV"]["m"].alpha_, 3), "| Lasso alpha:", round(fitted["LassoCV"]["m"].alpha_, 4),
          "| ElasticNet alpha/l1:", round(fitted["ElasticNetCV"]["m"].alpha_, 4), fitted["ElasticNetCV"]["m"].l1_ratio_)
    names = fitted["Linear Regression"]["p"].get_feature_names_out()
    coefs = pd.DataFrame({n: fitted[n]["m"].coef_ for n in ["Linear Regression", "RidgeCV", "LassoCV", "ElasticNetCV"]}, index=names).round(2)
    print(coefs.to_string())
    print("Lasso'nun sifirladigi:", list(coefs.index[coefs["LassoCV"] == 0]))
    # Kucuk veri deneyi: coklu dogrusal baglanti + az veri -> LR dalgalanir
    rs = []
    for seed in range(30):
        idx = np.random.default_rng(seed).choice(len(X_train), 60, replace=False)
        r = []
        for m in [LinearRegression(), RidgeCV(alphas=np.logspace(-2, 3, 30))]:
            r.append(scores(Pipeline([("p", pre()), ("m", m)]).fit(X_train.iloc[idx], y_train.iloc[idx]), X_test, y_test)[1])
        rs.append(r)
    print("60 satirla 30 tekrar ort. test RMSE -> LR: %.2f | Ridge: %.2f" % tuple(np.mean(rs, axis=0)))
    new = pd.DataFrame([{"order_hour": 18, "region_type": "Banliyö", "distance_km": 12.5, "package_weight_kg": 9.0, "package_volume_dm3": 55.0,
                         "vehicle_type": "Van", "traffic_index": 8, "weather": "Yağmurlu", "courier_experience_months": 10, "stops_on_route": 6,
                         "courier_shoe_size": 42, "package_color_code": 3, "customer_id_last_digit": 7, "is_weekend": 0}])
    for n in ["LassoCV", "RidgeCV"]: print(n, "yeni teslimat tahmini (dk):", round(float(fitted[n].predict(new)[0]), 1))
    joblib.dump(fitted["LassoCV"], ROOT / "models/lasso_delivery.joblib")
