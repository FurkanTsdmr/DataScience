# Kurye Teslimat Süresi Tahmini (Ridge / Lasso / ElasticNet)
Sıfırdan Makine Öğrenmesi serisi, Ders 9. **Veri seti sentetiktir.**
- `data/raw/dataset.csv`: ham veri (3.010 satır, 17 sütun; gürültü, sızıntı ve çoklu bağlantı sütunları bilerek eklendi)
- `src/data_generation.py` · `src/train.py` · `DERS_ANLATIMI.md`
Çalıştırma: `pip install -r requirements.txt && python src/data_generation.py && python src/train.py`
Önemli bulgu: dört doğrusal modelin test skoru neredeyse aynı (R² ≈ 0.916); regülarizasyonun kazancı burada yorumlanabilirlikte.
