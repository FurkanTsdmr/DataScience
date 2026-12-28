# Müşteriye Kaç Dakika Söyleyelim? · Hızlı Teslimat Projesi

**Kod Mimarı · Sıfırdan Data Science** serisinin ilk üç dersini (matematik ve istatistiğe giriş; ortalama, medyan, mod; varyans ve standart sapma) tek bir iş probleminde birleştiren 3 bölümlük proje.

> Veri seti **sentetiktir**. `src/veri_uret.py` ile sabit seed (7) kullanılarak üretilmiştir, gerçek bir şirkete ait değildir.

## İş problemi
Uygulamada "30 dakikada kapında" yazıyor. Söz tutuluyor mu, hangi depo en hızlı, müşteriye kaç dakika söylenmeli?

## Bulgular
| | Beşiktaş | Kadıköy | Ataşehir |
|---|---|---|---|
| Medyan süre (dk) | 21,3 | 24,9 | 27,3 |
| Standart sapma, olağan günler (dk) | 9,0 | 3,9 | 4,3 |
| 30 dk'yı aşma oranı, tüm veri | %18,1 | %12,5 | %26,4 |
| Önerilen söz (ortalama + 2 std, üst 5'liğe yuvarlanmış) | 40 dk | 35 dk | 40 dk |
| Önerilen sözle zamanında | %96,9 | %99,7 | %99,4 |

- Ortalamaya göre en yavaş depo Kadıköy, medyana göre Ataşehir. Fark, 22 Ekim'deki kaza gününden (9 sipariş, 130–164 dk) geliyor.
- En hızlı depo (Beşiktaş) en öngörülemez olanı. Hız ile güvenilirlik aynı şey değil.

## Bölümler
| Bölüm | Notebook | Dersler |
|---|---|---|
| 1 · Veriyi tanı, kirli kayıtlar, geç kalma olasılığı | `notebooks/bolum1_veriyi_tani.ipynb` | #1 |
| 2 · Hangi depo en hızlı? | `notebooks/bolum2_en_hizli_depo.ipynb` | #2 |
| 3 · Güvenilirlik ve söz kararı | `notebooks/bolum3_guvenilirlik_ve_soz.ipynb` | #3, #1 |

Öğrenci görevleri (çözümsüz): `PROJE_GOREVLERI.md`

## Anlatım (çekim senaryoları)
Her bölümün satır satır anlatımı, `[EKRAN]` ve `[VURGU]` işaretli çekim metni `anlatim/` klasöründe:
- `anlatim/00_PROJE_OZETI.md`
- `anlatim/BOLUM1_ANLATIM.md`
- `anlatim/BOLUM2_ANLATIM.md`
- `anlatim/BOLUM3_ANLATIM.md`
- `anlatim/YAYIN_PAKETI.md` (başlık, açıklama, etiket, kapak)

## Çalıştırma
```bash
pip install -r requirements.txt
python src/veri_uret.py        # isteğe bağlı, veri data/ içinde hazır
cd notebooks
jupyter nbconvert --to notebook --execute --inplace bolum1_veriyi_tani.ipynb bolum2_en_hizli_depo.ipynb bolum3_guvenilirlik_ve_soz.ipynb
```
Bölüm 2 ve 3, Bölüm 1'in ürettiği `data/teslimatlar_temiz.csv` dosyasını kullanır.

Test edilen sürümler: Python 3.13, pandas 3.0.5, numpy 2.5.3, matplotlib 3.11.2.

## Veri sözlüğü (`data/teslimatlar.csv`)
| Sütun | Açıklama |
|---|---|
| siparis_id | Sipariş numarası |
| tarih, gun | Sipariş tarihi ve günü (5 Ekim – 15 Kasım 2026) |
| saat | Siparişin verildiği saat (10–22) |
| depo | Kadıköy, Beşiktaş, Ataşehir |
| hava | Güneşli, Bulutlu, Yağmurlu |
| mesafe_km | Depodan teslimat adresine mesafe |
| sure_dk | Teslimat süresi (dakika). Bilerek bırakılmış hatalar içerir: 0, 999 ve boş değerler |

---
YouTube: Kod Mimarı · Medium: [@furkantsdmr97](https://medium.com/@furkantsdmr97) · Kaggle: [furkantasdemirr](https://www.kaggle.com/furkantasdemirr)
