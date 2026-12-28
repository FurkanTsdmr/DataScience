"""Projenin 3 bölüm notebook'unu oluşturur. Sonra:
    cd notebooks && jupyter nbconvert --to notebook --execute --inplace *.ipynb
"""
from pathlib import Path
import nbformat as nbf

NB = Path(__file__).resolve().parents[1] / "notebooks"
NB.mkdir(exist_ok=True)


def defter(hucreler, ad):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for tur, k in hucreler:
        nb.cells.append(nbf.v4.new_markdown_cell(k) if tur == "md" else nbf.v4.new_code_cell(k))
    nbf.write(nb, NB / ad)


GIRIS = "import numpy as np\nimport pandas as pd\nimport matplotlib.pyplot as plt\n\nprint('pandas', pd.__version__, '| numpy', np.__version__)"

# ------------------------------------------------------------------ BÖLÜM 1
b1 = [
("md", "# Proje · Müşteriye Kaç Dakika Söyleyelim?\n## Bölüm 1 · Veriyi tanı, kirli kayıtları bul, geç kalma olasılığı\n\nBir hızlı teslimat şirketi uygulamada **\"30 dakikada kapında\"** yazıyor. Operasyon müdürü Elif Hanım soruyor: Bu söz tutuluyor mu? Hangi depo sözü tutuyor, hangisi tutmuyor?\n\nKullanılan dersler: **#1** (istatistik, olasılık, tablo = matris).\n\n> Veri sentetiktir. Gerçek bir şirkete ait değildir."),
("code", GIRIS),
("md", "### 1. İlk bakış"),
("code", "df = pd.read_csv('../data/teslimatlar.csv')\nprint('Boyut (satır, sütun):', df.shape)\ndf.head()"),
("code", "df.info()"),
("code", "df['sure_dk'].describe().round(2)"),
("md", "**Kırmızı bayraklar:** En kısa teslimat **0 dakika**, en uzunu **999 dakika**. İkisi de fiziksel olarak mümkün değil. Ayrıca `sure_dk` sütununda 3 boş hücre var."),
("md", "### 2. Tekrar eden satırlar"),
("code", "print('Birebir tekrar eden satır:', df.duplicated().sum())\nprint('Tekrar eden sipariş numarası:', df['siparis_id'].duplicated().sum())\ndf = df.drop_duplicates().reset_index(drop=True)\nprint('Kalan satır:', len(df))"),
("md", "### 3. Hatalı kayıtlar\nİş kuralı: Bir teslimat 0 dakikadan uzun ve 300 dakikadan (5 saat) kısa olmalıdır. Bunun dışındakiler sistem hatasıdır."),
("code", "print('Süresi boş     :', df['sure_dk'].isna().sum())\nprint('Süresi 0       :', (df['sure_dk'] == 0).sum())\nprint('Süresi 300+    :', (df['sure_dk'] >= 300).sum())\n\ngecerli = df['sure_dk'].notna() & (df['sure_dk'] > 0) & (df['sure_dk'] < 300)\ntemiz = df[gecerli].reset_index(drop=True)\nprint('Temiz satır    :', len(temiz))"),
("code", "temiz['sure_dk'].describe().round(2)"),
("md", "Temiz veride en uzun teslimat **hâlâ 164 dakika.** Bu bir hata mı, gerçek bir olay mı? Bunu Bölüm 2'de araştıracağız. Şimdilik veride kalıyor."),
("md", "### 4. Olasılık: Söz ne sıklıkla tutulmuyor?"),
("code", "gec = temiz['sure_dk'] > 30\nprint(f\"Tüm siparişlerde 30 dakikayı aşma oranı: {gec.mean():.1%}\")"),
("code", "temiz.groupby('depo')['sure_dk'].apply(lambda s: (s > 30).mean()).sort_values().map('{:.1%}'.format)"),
("code", "temiz.groupby('hava')['sure_dk'].apply(lambda s: (s > 30).mean()).sort_values().map('{:.1%}'.format)"),
("md", "### 5. Temiz veriyi kaydet"),
("code", "temiz.to_csv('../data/teslimatlar_temiz.csv', index=False)\nprint('Kaydedildi:', temiz.shape)"),
("md", "## Bölüm 1 özeti\n- 1.088 satırdan 5 tekrar ve 10 hatalı kayıt çıktı, **1.073 teslimat** kaldı.\n- Her 100 siparişten yaklaşık 19'u 30 dakikayı aşıyor.\n- Depolar arasında büyük fark var: Ataşehir'de söz her 4 siparişten birinde tutulmuyor.\n\n**Bölüm 2'nin sorusu:** Hangi depo gerçekten en hızlı? Ve o 164 dakikalık teslimatlar ne?"),
]

# ------------------------------------------------------------------ BÖLÜM 2
b2 = [
("md", "# Bölüm 2 · Hangi depo en hızlı?\nKullanılan dersler: **#2** (ortalama, medyan, mod, uç değer).\n\n> Veri sentetiktir."),
("code", GIRIS),
("code", "df = pd.read_csv('../data/teslimatlar_temiz.csv')\nprint(df.shape)"),
("md", "### 1. Ortalamaya göre"),
("code", "df.groupby('depo')['sure_dk'].mean().sort_values().round(2)"),
("md", "Ortalamaya göre **en yavaş depo Kadıköy.** Bir de medyana bakalım."),
("code", "ozet = df.groupby('depo')['sure_dk'].agg(ortalama='mean', medyan='median').round(2)\nozet['fark'] = (ozet['ortalama'] - ozet['medyan']).round(2)\nozet.sort_values('medyan')"),
("md", "Medyana göre en yavaş depo **Ataşehir.** Kadıköy'de ortalama ile medyan arasında neredeyse 3 dakika fark var. Bu bir uç değer alarmı."),
("md", "### 2. Uç değerleri bul"),
("code", "df.nlargest(10, 'sure_dk')[['tarih', 'gun', 'saat', 'depo', 'hava', 'sure_dk']]"),
("code", "kaza = (df['tarih'] == '2026-10-22') & (df['depo'] == 'Kadıköy')\nprint('22 Ekim Kadıköy sipariş sayısı:', kaza.sum())\nprint('O günün medyan süresi:', df.loc[kaza, 'sure_dk'].median())"),
("md", "22 Ekim Perşembe günü Kadıköy'de sahil yolunda kaza olmuş ve yol saatlerce kapalı kalmış. Bu **gerçek bir olay**, sistem hatası değil. Silmiyoruz, ama \"sıradan bir gün\" sorusu için ayrı tutuyoruz."),
("code", "normal = df[~kaza]\nkarsilastirma = pd.DataFrame({\n    'ortalama (tümü)': df.groupby('depo')['sure_dk'].mean(),\n    'ortalama (kaza hariç)': normal.groupby('depo')['sure_dk'].mean(),\n    'medyan (tümü)': df.groupby('depo')['sure_dk'].median(),\n    'medyan (kaza hariç)': normal.groupby('depo')['sure_dk'].median(),\n}).round(2)\nkarsilastirma"),
("code", "fig, ax = plt.subplots(figsize=(8, 4))\nfor depo in ['Beşiktaş', 'Kadıköy', 'Ataşehir']:\n    ax.hist(df.loc[df['depo'] == depo, 'sure_dk'], bins=60, range=(0, 170), alpha=0.6, label=depo)\nax.axvline(30, color='black', linestyle='--', label='30 dk sözü')\nax.set_xlabel('Teslimat süresi (dk)')\nax.set_ylabel('Sipariş sayısı')\nax.set_title('Kadıköy\\'ün sağ ucundaki küçük tepe: kaza günü')\nax.legend()\nplt.show()"),
("md", "### 3. Mod: Geç kalan siparişler ne zaman oluyor?"),
("code", "gec = df[df['sure_dk'] > 30]\nprint('Geç kalan sipariş:', len(gec))\nprint('En sık saat (mod):', gec['saat'].mode()[0])\nprint('Ortalama saat    :', round(gec['saat'].mean(), 1))\ngec['saat'].value_counts().head(5)"),
("code", "gec['hava'].value_counts()"),
("md", "## Bölüm 2 özeti\n- Ortalama Kadıköy'ü en yavaş gösterdi, çünkü tek bir kaza günü 9 siparişi 130–164 dakikaya çıkarmıştı.\n- Medyana ve kaza hariç verilere göre sıralama: **Beşiktaş (21,3) < Kadıköy (24,9) < Ataşehir (27,3).**\n- Geç kalan siparişlerin en sık saati **19:00**; ilk üç saat 18, 19 ve 20 (akşam yoğunluğu).\n\n**Bölüm 3'ün sorusu:** Beşiktaş en hızlı depo. Ama Bölüm 1'de Beşiktaş'ın Kadıköy'den daha sık geç kaldığını görmüştük (%18,1'e karşı %12,5). En hızlı depo neden daha sık geç kalıyor?"),
]

# ------------------------------------------------------------------ BÖLÜM 3
b3 = [
("md", "# Bölüm 3 · Hangi depoya güvenilir? Müşteriye kaç dakika söyleyelim?\nKullanılan dersler: **#3** (varyans, standart sapma, ddof) ve **#1** (hata eğrisi).\n\n> Veri sentetiktir."),
("code", GIRIS),
("code", "df = pd.read_csv('../data/teslimatlar_temiz.csv')\nkaza = (df['tarih'] == '2026-10-22') & (df['depo'] == 'Kadıköy')\nnormal = df[~kaza]\nprint('Tüm veri:', len(df), '| Kaza hariç:', len(normal))"),
("md", "### 1. Yayılım"),
("code", "yayilim = pd.DataFrame({\n    'medyan': normal.groupby('depo')['sure_dk'].median(),\n    'std (kaza hariç)': normal.groupby('depo')['sure_dk'].std(),\n    'std (tümü)': df.groupby('depo')['sure_dk'].std(),\n    '30 dk aşma': normal.groupby('depo')['sure_dk'].apply(lambda s: (s > 30).mean()),\n}).round(3).sort_values('medyan')\nyayilim"),
("md", "Beşiktaş'ın medyanı en düşük ama standart sapması diğerlerinin iki katından fazla. **Hızlı ama öngörülemez.** Kadıköy'ün standart sapması kaza günüyle 18,5, kaza olmadan 3,9."),
("code", "fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)\nfor ax, depo in zip(axes, ['Beşiktaş', 'Kadıköy', 'Ataşehir']):\n    s = normal.loc[normal['depo'] == depo, 'sure_dk']\n    ax.hist(s, bins=25, range=(0, 55))\n    ax.axvline(30, color='black', linestyle='--')\n    ax.set_title(f\"{depo}\\nmedyan {s.median():.1f} · std {s.std():.1f}\")\n    ax.set_xlabel('dk')\naxes[0].set_ylabel('Sipariş sayısı')\nplt.tight_layout()\nplt.show()"),
("md", "### 2. Hatırlatma: numpy ile pandas"),
("code", "b = normal.loc[normal['depo'] == 'Beşiktaş', 'sure_dk']\nprint('pandas std (n-1):', round(b.std(), 4))\nprint('numpy std  (n)  :', round(np.std(b), 4))\nprint('Sipariş sayısı  :', len(b))"),
("md", "353 siparişte fark üçüncü basamakta. `n` büyüdükçe `n` ile `n-1` arasındaki fark küçülür."),
("md", "### 3. Tek bir sayı söyleseydik? (Ders 1'in hata eğrisi)"),
("code", "tahmin = np.arange(10, 40.001, 0.01)\nkare = [((b - t) ** 2).sum() for t in tahmin]\nmutlak = [(b - t).abs().sum() for t in tahmin]\nprint(f\"Kare hatayı en küçük yapan  : {tahmin[np.argmin(kare)]:.2f}  | ortalama: {b.mean():.2f}\")\nprint(f\"Mutlak hatayı en küçük yapan: {tahmin[np.argmin(mutlak)]:.2f}  | medyan  : {b.median():.2f}\")\nprint(f\"Medyanı söyleseydik geç kalma oranı: {(b > b.median()).mean():.1%}\")"),
("md", "Ortalama ya da medyan, müşteriye söylenecek en iyi **tahmindir** ama iyi bir **söz** değildir: siparişlerin yaklaşık yarısı o süreyi aşar. Söz verirken yayılımı da hesaba katmamız gerekir."),
("md", "### 4. Söz kuralı: ortalama + k × standart sapma"),
("code", "satirlar = []\nfor depo, g in normal.groupby('depo'):\n    s = g['sure_dk']\n    for k in [0, 1, 2]:\n        soz = s.mean() + k * s.std()\n        satirlar.append({'depo': depo, 'k': k, 'söz (dk)': round(soz, 1),\n                         'zamanında oranı': round((s <= soz).mean(), 3)})\nsoz_tablosu = pd.DataFrame(satirlar).pivot(index='depo', columns='k')\nsoz_tablosu"),
("md", "### 5. Karar: herkese 30 dakika mı, depoya özel söz mü?"),
("code", "print(f\"Kaza hariç tüm siparişlerde 30 dk sözüyle zamanında: {(normal['sure_dk'] <= 30).mean():.1%}\")\n\nsonuc = []\nfor depo, g in normal.groupby('depo'):\n    s = g['sure_dk']\n    soz = int(np.ceil((s.mean() + 2 * s.std()) / 5) * 5)  # ortalama + 2 std, bir üst 5'liğe yuvarla\n    sonuc.append({'depo': depo,\n                  '30 dk sözüyle zamanında': round((s <= 30).mean(), 3),\n                  'önerilen söz (dk)': soz,\n                  'önerilen sözle zamanında': round((s <= soz).mean(), 3)})\npd.DataFrame(sonuc).set_index('depo')"),
("md", "Önerilen söz, her deponun **ortalama + 2 std** değerinin bir üst 5'liğe yuvarlanmasıdır (müşteriye \"32,8 dakika\" denmez). Kaza günü gibi olağanüstü günler bu kurala dahil değildir; o günler için uygulamada canlı gecikme bildirimi gerekir.\n\n## Proje sonucu (Elif Hanım'a not)\n1. \"30 dakikada kapında\" sözü sıradan günlerde siparişlerin %82,0'ında tutuluyor. Ataşehir'de her 4 siparişten biri gecikiyor (%26,4).\n2. En hızlı depo Beşiktaş (medyan 21,3 dk) ama en öngörülemez olan da o (std 9,0 dk). Hız ile güvenilirlik farklı şeylerdir.\n3. Depoya özel söz (Kadıköy 35, Ataşehir 40, Beşiktaş 40 dk) her depoda zamanında teslimatı en az %96,9'a çıkarır (Kadıköy %99,7, Ataşehir %99,4, Beşiktaş %96,9). Bedeli: müşteriye daha uzun bir süre söylemek.\n4. Gecikmeler en çok 18:00–20:00 arasında ve yağmurlu günlerde (yağmurda her 100 siparişten 43'ü geç). Ek kurye planlamasında öncelik buraya verilmeli.\n5. Veri sentetiktir. Gerçek bir şirkette bu karar, sözü uzatmanın sipariş sayısına etkisi de ölçülerek verilmelidir."),
]

defter(b1, "bolum1_veriyi_tani.ipynb")
defter(b2, "bolum2_en_hizli_depo.ipynb")
defter(b3, "bolum3_guvenilirlik_ve_soz.ipynb")
print("3 notebook yazıldı.")
