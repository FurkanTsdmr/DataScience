import warnings; warnings.filterwarnings("ignore")
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from train import *
from sklearn.linear_model import Ridge, Lasso, lasso_path
sns.set_theme(style="whitegrid"); F="figures/"
def save(n): plt.tight_layout(); plt.savefig(F+n, dpi=110); plt.close()
pd.set_option("display.width", 200)
print("ham:", df_raw.shape, "| temiz:", df.shape, "| ham dolu courier_exp:", df_raw.courier_experience_months.notna().sum())
print("neg mesafe satir:", (df_raw.distance_km<0).sum(), "| hedef>240:", (df_raw.delivery_minutes>240).sum(), df_raw.delivery_minutes[df_raw.delivery_minutes>240].tolist())
print("temiz hedef: ort %.1f medyan %.1f std %.1f min %.1f max %.1f" % (df.delivery_minutes.mean(), df.delivery_minutes.median(), df.delivery_minutes.std(), df.delivery_minutes.min(), df.delivery_minutes.max()))
# 1 hedef: ham ve temiz
fig, ax = plt.subplots(1,2, figsize=(11,3.6))
sns.boxplot(x=df_raw["delivery_minutes"], ax=ax[0]); ax[0].set_title("Ham: teslimat süresi (dk)")
sns.histplot(df["delivery_minutes"], bins=40, ax=ax[1]); ax[1].set_title("Temiz: teslimat süresi (dk)"); save("01_hedef.png")
print("en uzun 8 ham:", df_raw.delivery_minutes.sort_values(ascending=False).head(8).tolist())
# 2 iliskiler
fig, ax = plt.subplots(2,3, figsize=(15,8)); ax=ax.ravel()
sns.scatterplot(data=df, x="distance_km", y="delivery_minutes", s=8, alpha=.4, ax=ax[0]); ax[0].set_title("Mesafe - süre")
sns.boxplot(data=df, x="weather", y="delivery_minutes", order=["Güneşli","Yağmurlu","Karlı"], ax=ax[1]); ax[1].set_title("Hava - süre")
sns.boxplot(data=df, x="region_type", y="delivery_minutes", order=["Şehir İçi","Banliyö","Kırsal"], ax=ax[2]); ax[2].set_title("Bölge - süre")
df.groupby("traffic_index")["delivery_minutes"].mean().plot(marker="o", ax=ax[3]); ax[3].set_title("Trafik endeksi - ortalama süre")
df.groupby("stops_on_route")["delivery_minutes"].mean().plot(marker="o", ax=ax[4]); ax[4].set_title("Durak sayısı - ortalama süre")
sns.scatterplot(data=df, x="courier_shoe_size", y="delivery_minutes", s=8, alpha=.4, ax=ax[5]); ax[5].set_title("Ayakkabı no - süre (gürültü mü?)"); save("02_iliskiler.png")
print(df.groupby("weather")["delivery_minutes"].agg(["mean","count"]).round(1).to_string())
print(df.groupby("region_type")["delivery_minutes"].agg(["mean","count"]).round(1).to_string())
print(df.groupby("vehicle_type")["delivery_minutes"].agg(["mean","count"]).round(1).to_string())
print("trafik ort:", df.groupby("traffic_index")["delivery_minutes"].mean().round(1).to_dict())
print("durak ort:", df.groupby("stops_on_route")["delivery_minutes"].mean().round(1).to_dict())
print("hafta sonu ort:", df.groupby("is_weekend")["delivery_minutes"].mean().round(1).to_dict())
# 3 korelasyon
nc = ["order_hour","distance_km","package_weight_kg","package_volume_dm3","traffic_index","courier_experience_months","stops_on_route","courier_shoe_size","package_color_code","customer_id_last_digit","post_delivery_complaints","delivery_minutes"]
cm = df[nc].corr().round(2); print("korelasyon hedef:\n", cm["delivery_minutes"].sort_values().to_string()); print("agirlik-hacim:", cm.loc["package_weight_kg","package_volume_dm3"])
plt.figure(figsize=(9,7)); sns.heatmap(cm, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size":7}); plt.title("Korelasyon matrisi"); save("03_korelasyon.png")
plt.figure(figsize=(5.5,4)); sns.scatterplot(data=df, x="package_weight_kg", y="package_volume_dm3", s=8, alpha=.4); plt.title("Ağırlık - hacim (r=0.99)"); save("04_agirlik_hacim.png")
# 4 olcek
print("std:", X_train[["distance_km","package_weight_kg","package_volume_dm3","traffic_index","courier_experience_months"]].std().round(2).to_dict())
# 5 yontem karsilastirma: katsayi grafigi
fitted = {}
for n in ["Linear Regression","RidgeCV","LassoCV"]:
    fitted[n] = Pipeline([("p", pre()), ("m", models[n])]).fit(X_train, y_train)
names = list(fitted["Linear Regression"]["p"].get_feature_names_out()); short=[x.split("__")[1] for x in names]
C = pd.DataFrame({n: fitted[n]["m"].coef_ for n in fitted}, index=short)
C.plot(kind="barh", figsize=(9,8)); plt.title("Katsayılar (ölçekli özellikler)"); plt.xlabel("Katsayı (dakika / 1 std)"); save("05_katsayilar.png")
# 6 lasso yolu
Zt = fitted["Linear Regression"]["p"].transform(X_train); alphas, coefs, _ = lasso_path(Zt, y_train, alphas=np.logspace(-2, 1.5, 60))
plt.figure(figsize=(9,5.5))
for i,nm in enumerate(short): plt.plot(alphas, coefs[i], label=nm, lw=2.2 if nm in ["courier_shoe_size","package_color_code","customer_id_last_digit","distance_km"] else 1)
plt.xscale("log"); plt.xlabel("alpha (fren sertliği, log)"); plt.ylabel("Katsayı"); plt.title("Lasso yolu: alpha arttıkça katsayılar sıfıra iner"); plt.legend(fontsize=6, ncol=2); save("06_lasso_yolu.png")
for nm in ["courier_shoe_size","package_color_code","customer_id_last_digit","is_weekend","order_hour","package_volume_dm3","courier_experience_months","package_weight_kg","distance_km"]:
    i=short.index(nm); nz=alphas[np.abs(coefs[i])>1e-9]; print(f"{nm}: sifira dustugu en kucuk alpha ~ {nz.max():.3f}" if len(nz) else f"{nm}: hep 0")
# 7 alpha -> hata (Ridge)
rows=[]
for a in [0.01,1,10,100,1000,10000]:
    m=Pipeline([("p",pre()),("m",Ridge(alpha=a))]).fit(X_train,y_train); rows.append((a,)+tuple(round(x,2) for x in (scores(m,X_train,y_train)[1],scores(m,X_test,y_test)[1])))
print("alpha, egitim RMSE, test RMSE:", rows)
# 8 tahmin vs gercek
p = fitted["LassoCV"].predict(X_test); res = y_test - p
fig,ax=plt.subplots(1,2,figsize=(11,4)); ax[0].scatter(y_test,p,s=6,alpha=.4); lim=[y_test.min(),y_test.max()]; ax[0].plot(lim,lim,"r--"); ax[0].set_xlabel("Gerçek (dk)"); ax[0].set_ylabel("Tahmin (dk)"); ax[0].set_title("Gerçek - tahmin")
sns.histplot(res,bins=40,ax=ax[1]); ax[1].set_title("Hata (gerçek - tahmin) dağılımı"); save("07_tahmin_hata.png")
print("hata ort %.2f std %.2f min %.1f max %.1f | |hata|<=5 dk: %.3f | <=10 dk: %.3f" % (res.mean(), res.std(), res.min(), res.max(), (res.abs()<=5).mean(), (res.abs()<=10).mean()))
# 9 deneyler: uc deger, sizinti, kucuk veri katsayi kararliligi
d0 = df_raw.drop_duplicates().copy(); d0["weather"]=d0["weather"].str.strip().str.translate(fold).str.lower().map({"gunesli":"Güneşli","yagmurlu":"Yağmurlu","karli":"Karlı"}); d0.loc[d0.distance_km<0,"distance_km"]=np.nan
d0["is_weekend"]=(pd.to_datetime(d0.order_date).dt.dayofweek>=5).astype(int); big=d0[d0.delivery_minutes>240]
Xo=pd.concat([X_train,big[X.columns]]); yo=pd.concat([y_train,big.delivery_minutes])
mo=Pipeline([("p",pre()),("m",LinearRegression())]).fit(Xo,yo); print("uc degerli egitim -> test RMSE %.2f R2 %.3f MAE %.2f" % (scores(mo,X_test,y_test)[1], scores(mo,X_test,y_test)[2], scores(mo,X_test,y_test)[0]))
Xl=df.drop(columns=["delivery_id","order_date","delivery_minutes"]); Xl_tr,Xl_te,yl_tr,yl_te=train_test_split(Xl,df.delivery_minutes,test_size=.2,random_state=42)
pl=lambda: ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("sc",StandardScaler())]),num+["post_delivery_complaints"]),("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(drop="first",handle_unknown="ignore"))]),cat)])
ml=Pipeline([("p",pl()),("m",LinearRegression())]).fit(Xl_tr,yl_tr); print("sizinti dahil -> test RMSE %.2f R2 %.3f MAE %.2f" % (scores(ml,Xl_te,yl_te)[1],scores(ml,Xl_te,yl_te)[2],scores(ml,Xl_te,yl_te)[0]))
wi=short.index("package_weight_kg"); vi=short.index("package_volume_dm3"); out={"LR":[],"Ridge":[],"Lasso":[]}
for seed in range(100):
    idx=np.random.default_rng(seed).choice(len(X_train),150,replace=False); Xs=X_train.iloc[idx]; ys=y_train.iloc[idx]
    for n,m in [("LR",LinearRegression()),("Ridge",Ridge(alpha=fitted["RidgeCV"]["m"].alpha_*5)),("Lasso",Lasso(alpha=fitted["LassoCV"]["m"].alpha_*3))]:
        pp=Pipeline([("p",pre()),("m",m)]).fit(Xs,ys); out[n].append((pp["m"].coef_[wi],pp["m"].coef_[vi]))
for n,v in out.items():
    v=np.array(v); print(n, "agirlik coef ort %.2f std %.2f | hacim coef ort %.2f std %.2f | toplam(agirlik+hacim) std %.2f" % (v[:,0].mean(),v[:,0].std(),v[:,1].mean(),v[:,1].std(),(v[:,0]+v[:,1]).std()))
