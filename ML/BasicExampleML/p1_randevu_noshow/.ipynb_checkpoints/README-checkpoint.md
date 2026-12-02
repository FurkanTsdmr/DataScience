# Hastane Randevu No-Show Tahmini (KNN)
Sıfırdan Makine Öğrenmesi serisi, Ders 8. **Veri seti sentetiktir**; gerçek hasta verisi değildir.
- `data/raw/dataset.csv`: ham veri (2.512 satır, 14 sütun; bilerek eksik/tekrar/tutarsız kayıt içerir)
- `src/data_generation.py`: veriyi üretir · `src/train.py`: temizlik, Pipeline, KNN, eşik seçimi, kıyas
- `DERS_ANLATIMI.md`: video metni, veri sözlüğü, mülakat soruları, alıştırmalar
Çalıştırma: `pip install -r requirements.txt && python src/data_generation.py && python src/train.py`
Önemli bulgu: 0.50 eşiğinde KNN hiç "gelmeyecek" demedi; eşik 0.13'e çekilince recall 0.83, precision 0.24. Lojistik Regresyon bu veride KNN'den iyi çıktı.
