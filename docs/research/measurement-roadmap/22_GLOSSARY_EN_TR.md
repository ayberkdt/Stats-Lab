# 22 — Glossary: VIM and JCGM 106 terms with Turkish equivalents

## Purpose

The repository uses the VIM (R01) and JCGM 106 (R07) vocabulary. Each row gives the entry number, the English term as printed in the source, a Turkish term for readers of `README_TR.md`, and the work packages where the term matters.

**Verification status.**

- The entry numbers and English terms were read from the free BIPM PDFs of JCGM 200:2012 and JCGM 106:2012 (see `data/source_reads.json`).
- The Turkish terms of the VIM rows are the preferred terms of the trilingual Turkish/English/French edition of JCGM 200:2008 that TÜBİTAK UME published with the JCGM's permission (R182). Its UME address returned HTTP 404 on 2026-12-02, so the file was read from the Internet Archive capture of 2022-08-15; the provenance and the file digest are in `data/references.json` and `data/catalogue_verification.json`. The edition states that its only official version is the JCGM original.
- The English terms printed in the UME edition equal the 2012 terms in all 65 VIM rows, so the entry numbers align; the 2012 corrections of R01 do not change these terms. Each entry was located by a script that requires the English term on the line after the entry heading.
- In 26 of the 65 VIM rows the earlier working translation differed from the UME term; Table 22.2 lists them. Turkish texts use both forms: for 2.3 the UME entry gives "ölçülen", while its NOT 1 and later TÜBİTAK UME documents (seen as search snippets on 2026-12-02) use "ölçülen büyüklük".
- The ten JCGM 106 rows remain working translations; they have not been compared with a Turkish edition of JCGM 106. Neither column has been compared with TS EN ISO/IEC Guide 99.
- Repository code, docstrings and documentation use the English terms only.

Three entries bear directly on 02 C:

- VIM 1.26 defines ordinal quantities;
- VIM 1.30 defines nominal properties;
- the first note to VIM 2.1 states that measurement does not apply to nominal properties.

Agreement statistics for nominal ratings (06 F) therefore describe an examination of a property, not a measurement in the VIM sense. The library must name them accordingly.

<!-- BEGIN GENERATED -->
**Table 22.1. 75 terms: 65 from the VIM and 10 from JCGM 106, in source order.** English terms were checked against the source text. The Turkish term of each VIM row is the preferred term of the UME 2008 edition (R182); "UME page" is its PDF page. The JCGM 106 rows are working translations.

| Entry | English term (as printed) | Turkish term | UME page | Where used |
|:---|:---|:---|---:|:---|
| VIM 1.1 | quantity | büyüklük | 28 | 02 |
| VIM 1.2 | kind of quantity | büyüklük türü | 30 | 02 |
| VIM 1.9 | measurement unit | ölçüm birimi | 36 | 02 |
| VIM 1.19 | quantity value | büyüklük değeri | 48 | 02 |
| VIM 1.21 | quantity calculus | büyüklük hesabı | 50 | 02 |
| VIM 1.26 | ordinal quantity | sıralı büyüklük | 54 | 02 C |
| VIM 1.28 | ordinal quantity-value scale | sıralı büyüklük değer ölçeği | 54 | 02 C |
| VIM 1.30 | nominal property | nominal özellik | 56 | 02 C, 06 F |
| VIM 2.1 | measurement | ölçüm | 56 | 02 |
| VIM 2.3 | measurand | ölçülen | 58 | 02 |
| VIM 2.9 | measurement result | ölçüm sonucu | 62 | 02, 13 |
| VIM 2.10 | measured quantity value | ölçülen büyüklük değeri | 62 | 02 |
| VIM 2.11 | true quantity value | gerçek büyüklük değeri | 64 | 02 |
| VIM 2.13 | measurement accuracy | ölçüm doğruluğu | 66 | 00 |
| VIM 2.14 | measurement trueness | ölçüm gerçekliği | 66 | 06 |
| VIM 2.15 | measurement precision | ölçüm kesinliği | 68 | 06 |
| VIM 2.16 | measurement error | ölçüm hatası | 68 | 02 |
| VIM 2.17 | systematic measurement error | sistematik ölçüm hatası | 68 | 02, 05 |
| VIM 2.18 | measurement bias | ölçüm sapması | 70 | 06 C |
| VIM 2.19 | random measurement error | rastgele ölçüm hatası | 70 | 02 |
| VIM 2.20 | repeatability condition of measurement | ölçümün tekrarlanabilirliği koşulu | 70 | 06 A |
| VIM 2.21 | measurement repeatability | ölçüm tekrarlanabilirliği | 72 | 06 |
| VIM 2.22 | intermediate precision condition of measurement | ölçümün ara kesinliği koşulu | 72 | 06 A |
| VIM 2.24 | reproducibility condition of measurement | ölçümün tekrar gerçekleştirilebilirliği koşulu | 72 | 06 A |
| VIM 2.25 | measurement reproducibility | ölçümün tekrar gerçekleştirilebilirliği | 74 | 06 |
| VIM 2.26 | measurement uncertainty | ölçüm belirsizliği | 74 | 03 |
| VIM 2.27 | definitional uncertainty | tanımsal belirsizlik | 74 | 02 D |
| VIM 2.28 | Type A evaluation of measurement uncertainty | A tipi ölçüm belirsizliği hesabı | 76 | 03 D |
| VIM 2.29 | Type B evaluation of measurement uncertainty | B tipi ölçüm belirsizliği hesabı | 76 | 03 D |
| VIM 2.30 | standard measurement uncertainty | standart ölçüm belirsizliği | 76 | 03 |
| VIM 2.31 | combined standard measurement uncertainty | bileşik standart ölçüm belirsizliği | 76 | 03 |
| VIM 2.33 | uncertainty budget | belirsizlik bütçesi | 78 | 03 A |
| VIM 2.34 | target measurement uncertainty | hedef ölçüm belirsizliği | 78 | 08 B2 |
| VIM 2.35 | expanded measurement uncertainty | genişletilmiş ölçüm belirsizliği | 78 | 03 D |
| VIM 2.36 | coverage interval | kapsam aralığı | 78 | 03 C |
| VIM 2.37 | coverage probability | kapsam olasılığı | 80 | 03 C |
| VIM 2.38 | coverage factor | kapsam faktörü | 80 | 03 D |
| VIM 2.39 | calibration | kalibrasyon | 80 | 05 |
| VIM 2.40 | calibration hierarchy | kalibrasyon hiyerarşisi | 82 | 15 |
| VIM 2.41 | metrological traceability | metrolojik izlenebilirlik | 82 | 15 |
| VIM 2.42 | metrological traceability chain | metrolojik izlenebilirlik zinciri | 84 | 15 A |
| VIM 2.44 | verification | doğrulama | 86 | 13 C |
| VIM 2.45 | validation | geçerli kılma | 86 | 13 C |
| VIM 2.47 | metrological compatibility of measurement results | ölçüm sonuçlarının metrolojik uyumluluğu | 88 | 06 E |
| VIM 2.48 | measurement model | ölçüm modeli | 88 | 04 |
| VIM 2.49 | measurement function | model fonksiyon | 90 | 03 |
| VIM 2.52 | influence quantity | etki büyüklüğü | 90 | 02 A |
| VIM 2.53 | correction | düzeltme | 92 | 02 B |
| VIM 3.1 | measuring instrument | ölçüm cihazı | 92 | 04 |
| VIM 4.1 | indication | gösterge değeri | 98 | 04 |
| VIM 4.2 | blank indication | boş gösterge değeri | 98 | 05 E |
| VIM 4.12 | sensitivity of a measuring system | ölçüm sisteminin duyarlılığı | 104 | 04 |
| VIM 4.14 | resolution | çözünürlük | 108 | 04 |
| VIM 4.16 | discrimination threshold | ayrımsama eşiği | 108 | 04 |
| VIM 4.17 | dead band | ölü bölge | 108 | 04 |
| VIM 4.18 | detection limit | algılama sınırı | 108 | 05 E |
| VIM 4.19 | stability of a measuring instrument | ölçüm cihazının kararlılığı | 110 | 10 E |
| VIM 4.20 | instrumental bias | cihazın sapması | 110 | 04 |
| VIM 4.21 | instrumental drift | cihazın kayması | 110 | 04, 15 C |
| VIM 4.23 | step response time | basamak tepki süresi | 110 | 10 B |
| VIM 4.24 | instrumental measurement uncertainty | cihazın ölçüm belirsizliği | 112 | 04 |
| VIM 4.26 | maximum permissible measurement error | kabul edilebilir maksimum ölçüm hatası | 112 | 14 |
| VIM 5.1 | measurement standard | ölçüm standardı | 116 | 15 |
| VIM 5.13 | reference material | referans malzeme | 124 | 06 E |
| VIM 5.18 | reference quantity value | referans büyüklük değeri | 130 | 05 |
| JCGM 106 3.3.1 | conformity assessment | uygunluk değerlendirmesi | — | 14 |
| JCGM 106 3.3.5 | tolerance interval | tolerans aralığı | — | 14 A |
| JCGM 106 3.3.7 | conformance probability | uygunluk olasılığı | — | 14 A |
| JCGM 106 3.3.8 | acceptance limit | kabul sınırı | — | 14 A |
| JCGM 106 3.3.11 | guard band | koruma bandı | — | 14 A3 |
| JCGM 106 3.3.12 | decision rule | karar kuralı | — | 14 A |
| JCGM 106 3.3.13 | specific consumer's risk | belirli tüketici riski | — | 14 A1 |
| JCGM 106 3.3.15 | global consumer's risk | küresel tüketici riski | — | 14 A2 |
| JCGM 106 3.3.16 | global producer's risk | küresel üretici riski | — | 14 A2 |
| JCGM 106 3.3.17 | measurement capability index | ölçüm yeterlilik indeksi | — | 14 |

**Table 22.2. In 26 of 65 VIM rows the earlier working translation differs from the UME term.** Rows in source order; the comment names the UME admitted terms where they explain the difference.

| Entry | UME 2008 term | Earlier working term | Comment |
|:---|:---|:---|:---|
| VIM 1.9 | ölçüm birimi | ölçü birimi | UME admitted terms: ölçümün birimi, birim |
| VIM 1.21 | büyüklük hesabı | büyüklükler hesabı | — |
| VIM 1.28 | sıralı büyüklük değer ölçeği | sıralı büyüklük-değer ölçeği | UME writes no hyphen; admitted term: sıralı değer ölçeği |
| VIM 1.30 | nominal özellik | nominal (adsal) özellik | the earlier term added a gloss |
| VIM 2.3 | ölçülen | ölçülen büyüklük | NOT 1 of the same UME entry and later TÜBİTAK UME documents use "ölçülen büyüklük" |
| VIM 2.10 | ölçülen büyüklük değeri | ölçülmüş büyüklük değeri | — |
| VIM 2.18 | ölçüm sapması | ölçüm sapması (yanlılık) | the earlier term added a gloss; UME admitted term: sapma |
| VIM 2.20 | ölçümün tekrarlanabilirliği koşulu | tekrarlanabilirlik koşulu | the earlier term is the UME admitted term |
| VIM 2.22 | ölçümün ara kesinliği koşulu | ara kesinlik koşulu | the earlier term is the UME admitted term |
| VIM 2.24 | ölçümün tekrar gerçekleştirilebilirliği koşulu | tekrar üretilebilirlik koşulu | UME admitted term: tekrar gerçekleştirilebilirlik şartı |
| VIM 2.25 | ölçümün tekrar gerçekleştirilebilirliği | ölçüm tekrar üretilebilirliği | UME admitted term: tekrar gerçekleştirilebilirlik |
| VIM 2.28 | A tipi ölçüm belirsizliği hesabı | A tipi belirsizlik değerlendirmesi | UME admitted term: A tipi belirsizlik hesabı |
| VIM 2.29 | B tipi ölçüm belirsizliği hesabı | B tipi belirsizlik değerlendirmesi | UME admitted term: B tipi belirsizlik hesabı |
| VIM 2.31 | bileşik standart ölçüm belirsizliği | birleşik standart ölçüm belirsizliği | UME admitted term: bileşik standart belirsizlik |
| VIM 2.45 | geçerli kılma | geçerli kılma (validasyon) | the earlier term added a gloss |
| VIM 2.49 | model fonksiyon | ölçüm fonksiyonu | — |
| VIM 2.52 | etki büyüklüğü | etkileyen büyüklük | — |
| VIM 4.2 | boş gösterge değeri | tanık (boş) gösterge değeri | UME admitted term: zemin (arkaplan) değeri |
| VIM 4.16 | ayrımsama eşiği | ayırt etme eşiği | — |
| VIM 4.17 | ölü bölge | ölü bant | — |
| VIM 4.18 | algılama sınırı | tespit sınırı | UME admitted term: gözlenebilme sınırı |
| VIM 4.20 | cihazın sapması | cihaz sapması | possessive form in UME |
| VIM 4.21 | cihazın kayması | cihaz kayması | possessive form in UME |
| VIM 4.24 | cihazın ölçüm belirsizliği | cihaz ölçüm belirsizliği | possessive form in UME |
| VIM 4.26 | kabul edilebilir maksimum ölçüm hatası | izin verilen en büyük ölçüm hatası | UME admitted terms: kabul edilebilir maksimum hata, hata sınırı |
| VIM 5.1 | ölçüm standardı | ölçüm standardı (etalon) | UME lists etalon as an admitted term |
<!-- END GENERATED -->
