# Proje Görevleri · Müşteriye Kaç Dakika Söyleyelim?

**Sıfırdan Data Science · Ders 1–3 bitirme projesi** · Kod Mimarı

Bir hızlı teslimat şirketi uygulamasında "30 dakikada kapında" yazıyor. Operasyon müdürü Elif Hanım senden üç soruya cevap istiyor:

1. Bu söz ne sıklıkla tutuluyor?
2. Hangi depo gerçekten en hızlı?
3. Müşteriye her depo için kaç dakika söylemeliyiz?

Veri: `data/teslimatlar.csv` (1.088 satır, 3 depo, 6 hafta). **Veri sentetiktir.**

> Çözümler `notebooks/` klasöründe. Önce kendin dene, takıldığında bak.

## Bölüm 1 · Veriyi tanı (Ders 1)
- [ ] Veriyi oku. Kaç satır ve sütun var? Her sütun ne anlatıyor?
- [ ] `describe()` ile `sure_dk` sütununa bak. Mümkün olmayan değerleri bul.
- [ ] Tekrar eden satırları say ve sil.
- [ ] Bir iş kuralı koy (teslimat süresi hangi aralıkta olmalı?) ve hatalı kayıtları ayıkla. Kuralını bir cümleyle gerekçelendir.
- [ ] Tüm siparişlerde 30 dakikayı aşma olasılığını hesapla.
- [ ] Aynı olasılığı depoya ve havaya göre hesapla.
- [ ] Temiz veriyi `data/teslimatlar_temiz.csv` olarak kaydet.

## Bölüm 2 · En hızlı depo (Ders 2)
- [ ] Depoları ortalama süreye göre sırala.
- [ ] Aynı sıralamayı medyanla yap. Sıralama değişti mi?
- [ ] Ortalama ile medyan arasındaki farkı her depo için hesapla. Hangi depoda alarm var?
- [ ] En uzun 10 teslimatı listele. Bunlar hata mı, gerçek bir olay mı? Silmeli misin?
- [ ] Geç kalan siparişlerde en sık görülen saati (mod) ve hava durumunu bul.

## Bölüm 3 · Güvenilirlik ve söz (Ders 3)
- [ ] Her deponun standart sapmasını hesapla (olağanüstü gün dahil ve hariç).
- [ ] En hızlı depo neden daha sık geç kalıyor? Standart sapmayla açıkla.
- [ ] Beşiktaş için kare hatayı ve mutlak hatayı en küçük yapan tahmini bul. Hangi iki ölçüye denk geliyor?
- [ ] Medyanı söz olarak verseydin siparişlerin yüzde kaçı geç kalırdı?
- [ ] `ortalama + k × std` kuralını k = 0, 1, 2 için dene. Zamanında teslim oranlarını tabloya dök.
- [ ] Her depo için bir söz öner ve Elif Hanım'a 5 maddelik bir not yaz.

## Dedektif soruları
1. Sözü 30'dan 40 dakikaya çıkarmanın şirkete bir bedeli var mı? Veride göremediğimiz ne olabilir?
2. Beşiktaş'ta 6,0 dakikalık çok sayıda teslimat var. Bu gerçekçi mi? Veri nasıl üretilmiş olabilir?
