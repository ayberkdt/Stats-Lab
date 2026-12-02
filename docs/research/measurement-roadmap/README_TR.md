# Stats-Lab: ölçüm teorisi ve deneysel bilim geliştirme paketi (sürüm 3)

Bu paket bir kod ajanına verilecek uygulama şartnamesidir. Ana talimat dosyası `00_START_HERE.md`'dir; 01–22 numaralı dosyalar birbirini tamamlar. Talimatlar İngilizce yazıldı, çünkü repo belgeleri ve kod sözleşmeleri de İngilizce.

Hedef zincir şu: deney sorusu, ölçülecek fiziksel nicelik, deney planı, cihaz ve kalibrasyon, ham veri, sinyal analizi, belirsizlik, ters problem, bağımsız doğrulama, uygunluk kararı ve sıradaki deney. Bu zincirin her halkası mevcut Stats-Lab matematik altyapısına bağlanıyor.

## Üçüncü sürümde ne değişti

Plan artık düzyazı değil, denetlenebilir bir şartname. Ayrıntılı liste `CHANGES_v3.md`'de.

<!-- BEGIN GENERATED -->
Güncel durum (otomatik üretilir):

- kaynak sayısı: 195;
- Crossref ile eşleşen DOI kaydı: 159 / 159;
- ilgili bölümleri okunan kaynak sayısı: 15;
- oracle fixture sayısı: 128;
- yayımlanmış sonucu bağımsız kodla yeniden üreten fixture sayısı: 65;
- yeniden üretilemeyen basılı değer not edilen fixture sayısı: 29.

Yayımlanmış sonuçları yeniden üretilen örnekler (fixture kimliklerinden üretilir):

- GUM-5:2026 Örnek 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 (kısmen), 12, 13, 14, 15, 16;
- JCGM 100 Ek H.1, H.2, H.3, H.4, H.5, H.6;
- NIST TN 1900 Örnek E1, E2, E3, E4, E7, E8, E9, E10, E11, E12, E13, E14, E15, E16, E17, E18, E19, E20, E21, E22, E23, E24, E25, E26, E27, E28, E30, E31, E33 (yalnızca denetlendi; basılı tahminler üretilemedi).

Yeniden üretilemeyen basılı değerler (kısa açıklamalar İngilizce, hesap fixture notunda):

- FX-03-TN1900-E3: the statement that conventional propagation also gives u = 1.11 mPa s (first order gives 1.03).
- FX-03-GUM5-EX7: the 49 % contribution of Table 7.4 (48.3 % unrounded) and the GUF2 last digit.
- FX-03-GUM5-EX14: clause 14.3.4 assigns the two largest linearization differences to the wrong sides.
- FX-03-GUM5-EX15: the Monte Carlo and GUF rows use different inputs (t scale s against s/sqrt(6)).
- FX-03-GUM-H2: u(X) = 0.295 in Table H.3 (approach 1 gives 0.2956; Table H.4 is reproduced exactly).
- FX-03-GUM5-EX4: y(H2O) 0.379 (computed 0.3887), u(CO2) 5 (computed 3.96) and three output correlations; no matrix inside the rounding box of the printed correlations is singular.
- FX-03-GUM5-EX5: equation (5.11) prints the coefficient 18 where (5.7) gives 10, so the idealized bound sqrt(3) of 5.4.14 should be sqrt(5/3).
- FX-05-GUM5-EX11: the information criteria of Table 11.1 are about half of what the formulas of 11.3.9 give; the Monte Carlo estimate 65.4 of 11.5.5 is repeated as 65.0 in 11.6.1.
- FX-03-GUM-H4: the approach-1 relative uncertainty 1.93e-2 (computed 1.94e-2).
- FX-02-GUM-H6: the text labels the variance (x z')^2/24 = 0.0122 with the value 0.11 of its square root.
- FX-06-TN1900-E21: the text names HUST-07 for the correlation 0.234; the data and the reproduction use HUST-09.
- FX-13-TN1900-E19: the Wald interval quoted as an odds reduction of 26 % to 163 % (the Wald interval on the log odds ratio gives 3 % to 77 %).
- FX-05-TN1900-E27: the 95 % bootstrap interval 360-460 m/s (exact percentile interval 326-484 m/s); the 95 % Fieller and profile-likelihood sets for v50 are unbounded.
- FX-06-TN1900-E12: the weighted-average u printed as 0.011 in the text (0.0073; Exhibit 19 gives 0.007), nu* 51.76 (computed 51.98), and the bootstrap u 0.01283 (0.0113 from the described construction).
- FX-06-TN1900-E10: the interval 32.3-34.9 ng/g printed with the DerSimonian-Laird u = 0.75 is the REML interval (u = 0.65); DerSimonian-Laird gives 32.1-35.1.
- FX-03-TN1900-E4: the printed airspeed 40.64 m/s follows from sqrt(Delta R T / p); the stated equation with the factor 2 gives 57.48 m/s.
- FX-03-TN1900-E26: the angle standard deviations are printed in degrees but are the values in radians.
- FX-03-TN1900-E8-E9: E9 states the triangular volume SD as 0.7 mL; the result reproduces only with 0.07 mL.
- FX-06-TN1900-E30: the Monte Carlo step labels tau-hat = 0.019 as tau-hat^2; the printed interval reproduces with tau-hat^2 = 0.00036.
- FX-13-TN1900-E33: the atomic weights 1.0079837 and 1.0079813 (computed 1.0079843 and 1.0079791); the procedure swaps the 1H and 2H fraction labels.
- FX-06-TN1900-E28: the standard deviations of dimensionless relative errors are given in eV.
- FX-03-JCGM102-RX: NOTE 2 of 9.4.2.3 calls the correlation matrix of line 1 of Table 11 not positive definite; as printed it is positive definite (line 2 and the three-decimal value 0.993 are not).
- FX-05-TN1900-E18: the calibration-only u(c) = 0.12 umol/mol is inconsistent with the final 0.20 (computed 0.058).
- FX-05-GUM5-EX9: the printed WLS interval uses nu = 14 while formula (9.9) gives 13.3.
- FX-05-GUM5-EX1: the final pH 7.0109, u = 0.0041 under the stated independence (0.0032), the swapped inputs of 1.10.2.2 and the resolution unit.
- FX-05-GUM5-EX13: JCGM 102 9.5.2.6 prints the sensitivity R0 theta^2 as 4.01 ohm C^2 instead of 4.01e4.
- FX-06-NIST-NESTED: the level-1 standard deviations (0.974 times the RMS values the data file gives).
- FX-06-GUM5-EX12: likelihood (12.5) is the marginal law, not the joint likelihood of the fitted model; the posterior mode.
- FX-06-GUM-H5: F = 2.25 computed from rounded standard deviations (2.262 unrounded).
<!-- END GENERATED -->

- **Kaynakça.** Kaynakların tamamı `data/references.json`'da tek tek kayıtlı. DOI'si olan kayıtlar Crossref kaydıyla başlık, yıl, cilt ve ilk sayfa düzeyinde karşılaştırılıyor; yanıtlar kanıt olarak önbellekte duruyor. DOI'siz standartlar ve kitaplar için katalog kanıtı ayrı bir dosyada. Hangi kaynağın hangi bölümünün gerçekten okunduğu `data/source_reads.json`'da yazılı. 195 kaydın her birinin künyesi bir kanıta bağlı: 159'u Crossref kaydıyla, 21'i katalog arama özetiyle, 8'i okunan katalog sayfasıyla, 6'sı Open Library kaydıyla, 1'i depodaki dosyayla. İçerik düzeyinde 15 kaynak kısmen okundu, 115 kaynağın atıf cümleleri özetiyle karşılaştırıldı, 65 kaynak yalnızca künye kanıtına dayanıyor (Tablo 19.1). Katalog kontrolü dört standartta baskı ya da durum değişikliği gösterdi. ISO 11843-6'nın 2025 baskısı öncekilerin yerini aldı (R35), ISO 13528:2022'ye 2026'da bir ek (Amd 1) yayımlandı (R37), ISO 11929-1'in 2019 baskısının yerini 2025'teki üçüncü baskı aldı (R69 güncellendi). ISO 5725-2:2019 ise ISO kataloğunda geri çekilmiş görünüyor; bir satıcı kaydı yerine geçen baskı vermiyor, eski önbellek sayfalarında ISO/DIS 5725-2 taslağı görülüyor (R14).
- **Oracle fixture'ları.** Kabul testlerinin ihtiyaç duyduğu bütün sayılar fixture'lardan geliyor. Her fixture'ın bağımsız bir kontrolü var: kapalı form ile simülasyon, iki farklı cebirsel yol ya da yayımlanmış değerin yeniden hesaplanması. Yayımlanmış değerleri yeniden üreten fixture'ların kaynakları şunlar:
  - JCGM 100 (Ek H'nin altı örneği, 7.2.6 yuvarlama), JCGM 101 (7.9 uyarlamalı Monte Carlo, 9.2 toplamsal model, 9.3 kütle kalibrasyonu, 9.4 karşılaştırma kaybı, 9.5 mastar bloğu), JCGM 102 (9.2 toplamsal model, 9.3 kutupsal dönüşüm, 9.4 direnç ve reaktans, 9.5 direnç termometresi), JCGM 106 örnekleri ve 2026 tadili;
  - GUM-5:2026 örnekleri (tam liste yukarıdaki otomatik blokta);
  - NIST TN 1900 örnekleri (tam liste otomatik blokta); NIST SP 1065 frekans kararlılığı test setleri;
  - NIST StRD Norris, Pontius ve Longley;
  - NIST el kitabı: direnç gauge çalışması, girdap akımı 2³ deneyi, örneklem büyüklüğü örnekleri;
  - Cantrell Tablo 2.
- **Yeniden üretilemeyen basılı değerler.** Açıkça kaydedildi ve oracle olarak kullanılmıyor. Liste yukarıdaki otomatik blokta; her fixture'da `source_discrepancy` alanı olarak duruyor.
- **Tutarlılık kapısı.** `tools/check_roadmap.py` on üç kuralla (E1–E13) denetler; başlıcaları şu durumlarda hata verir:
  - atıf yapılan bir kaynak yoksa ya da kaynakçadaki bir kayıt hiç kullanılmamışsa;
  - bir dosyanın sonundaki kaynak satırı, metinde atıf yapılan bir kaynağı içermiyorsa;
  - bu özetteki kaynak kanıtı sayıları Tablo 19.1'le ya da özet karşılaştırma sayıları `data/abstract_checks.json`'la uyuşmuyorsa;
  - sözlükteki bir VIM satırının UME 2008 terimi ya da sayfası eksikse, ya da Tablo 22.2 farklı bir terimi atlıyorsa;
  - bir fixture kimliği bulunamıyorsa;
  - fixture'ın yanında yazılan bir sayı fixture değerleriyle eşleşmiyorsa;
  - bir fixture bağımsız kontrolünü geçemiyorsa ya da bir DOI kaydı Crossref'le uyuşmuyorsa;
  - üretilen blokların işaretleri eksikse, dosya kodlaması bozuksa ya da yasaklı ifade varsa.
- **Bağımsız inceleme.** Matematik yedi tur bağımsız incelemeden geçti; 12, 10, 11, 9, 8, 8 ve 9 bulgu çıktı. Ayrıca bütün paket iki kez tutarlılık denetiminden geçti (30 ve 10 bulgu); son eklenen TN 1900 Örnek E18 ile JCGM 101/102 çapraz kontrolleri ayrı ayrı incelendi (5'er bulgu). Sonraki bir metin incelemesi 12, üçüncü tutarlılık denetimi 5 bulgu verdi. Üç ek fixture turu rastgele seçilen 30 fixture'ı yalnızca girdilerinden yeniden hesapladı: 29'u tuttu, 12 ifade ya da tanım düzeltmesi çıktı. Otuzuncusunda (FX-08-GROUP-SEQ) Pocock ve O'Brien-Fleming sabitleri, çok değişkenli normal dağılımın varsayılan toleransı yüzünden beşinci ondalıkta sapıyordu; artık özyinelemeli integralle hesaplanıyor (2.41318 ve 2.04007). Her biri hesapla doğrulandıktan sonra uygulandı. Bulguların bir kısmı, paketin kaynaklardaki hatalar hakkında yaptığı kendi iddialarını düzeltti. Özeti Crossref'te (39), OpenAlex'te (83) ya da Semantic Scholar'da (2) bulunan 124 DOI'li kaynak için atıf yapan her cümle özetle karşılaştırıldı (`data/abstract_checks.json`): 105'i destekleniyor, 17'si özetten karara bağlanamıyor, 2'si (R61, R78) makalesine uymuyordu ve yeniden yazıldı; şu an özetiyle çelişen atıf yok. R62'nin güvencesi düzeltildi: 1 − α güven düzeyiyle, aralıkların en az %100P'si gerçek değeri kapsar. R61'le kurulan yanlış karşıtlık kaldırıldı. R139 artık iç içe Monte Carlo için gösterilmiyor. Ayrıca 20 atıf özetin söylediğiyle sınırlandı. Özeti bulunamayan ve okunmamış 33 DOI'li kaynak yalnızca başlık düzeyinde denetlendi; hepsi kendi konusu için gösteriliyor, TN 1297 atfı (R169) yeniden yazıldı. Sözlüğün Türkçe VIM sütunu, her maddeyi İngilizce terimiyle bulan bir betikle UME 2008 baskısıyla (R182) karşılaştırıldı: 65 satırın hepsi eşleşti, 26 çalışma terimi UME terimiyle değiştirildi.
- **Terim sözlüğü.** `22_GLOSSARY_EN_TR.md`, VIM ve JCGM 106 terimlerini madde numaralarıyla ve Türkçe karşılıklarıyla veriyor. İngilizce terimler kaynak metinle tek tek karşılaştırıldı. VIM satırlarının Türkçe terimleri, TÜBİTAK UME'nin JCGM izniyle yayımladığı üç dilli 2008 baskısından (R182) alındı. UME adresi 2 Aralık 2026'da HTTP 404 verdiği için dosya Internet Archive'ın 15 Ağustos 2022 kopyasından okundu; 2024 kopyası dosyanın yalnızca ilk 1 MiB'ını içeriyor. 65 VIM satırının 26'sında önceki çalışma çevirisi UME teriminden farklıydı; bu satırlar Tablo 22.2'de UME'nin kabul ettiği diğer terimlerle birlikte listeleniyor. JCGM 106'nın 10 terimi hâlâ çalışma çevirisi.

## Ajana önerilen başlangıç mesajı

> Read every Markdown file in this archive. Follow `00_START_HERE.md` as the master execution contract. First run the roadmap gate from the archive directory (`python -I tools/verify_refs.py . --offline`, `python -I tools/compute_fixtures.py .`, `python -I tools/check_roadmap.py .`) and keep its output. Audit the current Stats-Lab checkout against the reference commit and existing code, preserve existing API behavior, and implement the roadmap in dependency order. Every acceptance test takes its numbers from a fixture in `20_ORACLE_FIXTURES.md`, named by its fixture ID. Work autonomously in small test-backed commits, maintain the evidence ledger, and never claim verification without executable evidence. Begin with Slice 0, then complete P0 and P1; treat P2 as research and keep deferred work explicit. Run the final release gates and report actual results and limitations.

## Önemli notlar

- Dosyalar kod değildir. Önerilen API adları kesinleşmiş arayüzler değildir; ajan önce mevcut kodu kontrol etmeli.
- Ücretli standartların tam metinleri pakette yok.
- JCGM belgeleri BIPM'den ücretsiz okunabiliyor, ancak telif JCGM'ye ait. Pakete metin kopyalanmadı; yalnızca sayısal sonuçlar ve madde numaraları kaydedildi.
- NIST veri dosyaları SHA-256 özetleriyle pakete eklendi. Repoya kopyalamadan önce yeniden dağıtım koşulları teyit edilmeli.
- Standartlardan yararlanmak akreditasyon ya da uygunluk belgesi anlamına gelmez. Sentetik örnekler fiziksel deney sonucu olarak sunulmaz.

## Paketi yeniden üretmek

```bash
python -I tools/verify_refs.py .            # kaynak künyeleri (önbellekle; ağ gerekmez: --offline)
python -I tools/compute_fixtures.py .       # bütün fixture'lar ve bağımsız kontrolleri (yaklaşık 4 dakika; tekrar çalıştırınca fixtures.json bayt bayt aynı çıkar)
python tools/build_docs.py .                # 19-22 tabloları, CHANGES_v3 ve bu dosyanın özetleri (datawiz gerekir)
python -I tools/check_roadmap.py .          # tutarlılık kapısı
```
