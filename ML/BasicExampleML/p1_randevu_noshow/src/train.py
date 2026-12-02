import numpy as np, pandas as pd, joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, precision_recall_curve)

ROOT = Path(__file__).resolve().parents[1]
df_raw = pd.read_csv(ROOT / "data/raw/dataset.csv")          # ham veri asla degistirilmez

# ---------- 1) Temizlik (kopya uzerinde) ----------
df = df_raw.drop_duplicates().copy()
df["insurance_type"] = (df["insurance_type"].str.strip().str.lower()
                        .map({"sgk": "SGK", "özel sigorta": "Özel Sigorta", "sigortasız": "Sigortasız", "sigortasiz": "Sigortasız"}))
df.loc[df["patient_age"] > 110, "patient_age"] = np.nan      # imkansiz yas -> eksik kabul et (pipeline doldurur)
df.to_csv(ROOT / "data/processed/clean.csv", index=False)

X = df.drop(columns=["appointment_id", "no_show"]); y = df["no_show"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

num = ["patient_age", "distance_km", "lead_time_days", "previous_appointments", "previous_no_shows", "appointment_hour"]
cat = ["gender", "department", "weekday", "insurance_type"]
binary = ["has_sms_reminder", "chronic_disease"]

def make_pre(scale=True):
    steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([("num", Pipeline(steps), num),
                              ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                                ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
                              ("bin", "passthrough", binary)])

def report(name, model, thr=0.5):
    p = model.predict_proba(X_test)[:, 1]; pred = (p >= thr).astype(int)
    print(f"{name:34s} acc={accuracy_score(y_test,pred):.3f} prec={precision_score(y_test,pred,zero_division=0):.3f} "
          f"rec={recall_score(y_test,pred):.3f} f1={f1_score(y_test,pred):.3f} roc={roc_auc_score(y_test,p):.3f} pr={average_precision_score(y_test,p):.3f}")
    return pred

if __name__ == "__main__":
    print("Egitim:", X_train.shape, "Test:", X_test.shape, "| no_show orani egitim/test:", round(y_train.mean(),3), round(y_test.mean(),3))
    dummy = DummyClassifier(strategy="prior").fit(X_train, y_train); report("Dummy (hep cogunluk)", Pipeline([("p", make_pre()), ("m", dummy)]).fit(X_train, y_train))
    knn_ns = Pipeline([("p", make_pre(False)), ("m", KNeighborsClassifier(5))]).fit(X_train, y_train); report("KNN k=5 OLCEKLEMESIZ", knn_ns)
    knn5 = Pipeline([("p", make_pre(True)), ("m", KNeighborsClassifier(5))]).fit(X_train, y_train); report("KNN k=5 olcekli", knn5)

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    gs = GridSearchCV(Pipeline([("p", make_pre()), ("m", KNeighborsClassifier())]),
                      {"m__n_neighbors": list(range(3, 82, 2)), "m__weights": ["uniform", "distance"]},
                      scoring="average_precision", cv=cv, n_jobs=-1).fit(X_train, y_train)
    print("En iyi parametreler:", gs.best_params_, "| CV PR-AUC:", round(gs.best_score_, 3))
    res = pd.DataFrame(gs.cv_results_)[["param_m__n_neighbors", "param_m__weights", "mean_test_score"]]
    print(res.sort_values("mean_test_score", ascending=False).head(5).to_string(index=False))
    best = gs.best_estimator_
    report("KNN tuned (esik 0.50)", best)

    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    pr, rc, th = precision_recall_curve(y_train, oof); f1s = 2*pr*rc/(pr+rc+1e-9); thr = th[np.argmax(f1s[:-1])]
    print("Egitim CV ile secilen esik:", round(float(thr), 3))
    pred = report("KNN tuned (secilen esik)", best, thr)
    print("Confusion matrix [[TN FP],[FN TP]]:\n", confusion_matrix(y_test, pred))
    lr = Pipeline([("p", make_pre()), ("m", LogisticRegression(max_iter=1000))]).fit(X_train, y_train); report("Lojistik Regresyon (kiyas)", lr)

    new = pd.DataFrame([{"patient_age": 27, "gender": "Erkek", "department": "Ortopedi", "distance_km": 22.0, "lead_time_days": 35,
                         "previous_appointments": 5, "previous_no_shows": 2, "appointment_hour": 16, "weekday": "Pazartesi",
                         "has_sms_reminder": 0, "insurance_type": "Sigortasız", "chronic_disease": 0}])
    print("Yeni hasta no-show olasiligi:", round(float(best.predict_proba(new)[0, 1]), 3), "| esikle tahmin:", int(best.predict_proba(new)[0,1] >= thr))
    joblib.dump({"model": best, "threshold": float(thr)}, ROOT / "models/knn_noshow.joblib")
