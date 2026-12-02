# 21 — Traceability matrix: work packages, sources, fixtures, benchmarks

This matrix is generated from the Markdown files and `data/fixtures.json` by `tools/build_docs.py`. It answers three questions for each work package:

- Which sources does it lean on?
- Which oracle fixtures pin its numbers?
- Which external benchmark rows of 17 cover it?

A work package that cites no source, or a fixture with no test in the repository, is an open item for the progress ledger.

<!-- BEGIN GENERATED -->
**Table 21.1. 17 of 18 work packages cite sources; 01 cites none (it is the architecture audit).** Counts are recomputed from the Markdown text by `tools/build_docs.py`; fixture IDs drop the `FX-` prefix.

| WP | Topic | Sources cited | Source IDs | Fixtures | Benchmarks |
|:---|:---|---:|:---|:---|:---|
| 01 | Architecture | 0 | none | none | none |
| 02 | Measurands, units, scale types | 15 | R01, R02, R03, R06, R08, R09b, R38a, R38b, R39a, R39b, R156, R157, R158, R159, R160 | 02-GUM-H6, 02-ORDINAL-FLIP, 02-SHARED-REF, 02-TN1900-E1, 02-UNIT-COV | none |
| 03 | GUM and uncertainty | 19 | R03, R04, R05, R06, R08, R09, R09b, R96, R97, R160, R161, R162, R163, R164, R165, R166, R167, R168, R169 | 03-GUM-H1, 03-GUM-H2, 03-GUM-H4, 03-GUM-ROUNDING, 03-GUM5-EX14, 03-GUM5-EX15, 03-GUM5-EX16, 03-GUM5-EX2, 03-GUM5-EX3, 03-GUM5-EX4, 03-GUM5-EX5, 03-GUM5-EX6, 03-GUM5-EX7, 03-GUM5-EX8, 03-IMPLICIT, 03-JCGM101-GAUGE, 03-JCGM101-MASS, 03-JCGM101-TOL, 03-JCGM102-ADDITIVE, 03-JCGM102-POLAR, 03-JCGM102-RX, 03-JOINT, 03-KRAGTEN, 03-ROUND, 03-SQUARE, 03-TN1900-E11, 03-TN1900-E13, 03-TN1900-E15, 03-TN1900-E2, 03-TN1900-E26, 03-TN1900-E3, 03-TN1900-E4, 03-TN1900-E8-E9, 03-TYPEA-T, 03-TYPEB, 03-WS | M01 |
| 04 | Instruments | 5 | R01, R08, R17, R18, R125 | 04-ADC, 04-QUANT-AVERAGING | none |
| 05 | Calibration and detection | 33 | R01, R03, R09b, R11, R12, R13, R22, R23, R27b, R35, R36, R53, R54, R55, R56, R57, R58, R59, R61, R62, R63, R64, R65, R66, R67, R68, R69, R70, R75, R136, R160, R171, R175 | 05-DEMING, 05-FIELLER, 05-GUM-H3, 05-GUM5-EX1, 05-GUM5-EX11, 05-GUM5-EX13, 05-GUM5-EX9, 05-INVERSE, 05-LOD-NORMAL, 05-LOD-POISSON, 05-STRD-NORRIS, 05-STRD-PONTIUS, 05-TN1900-E16, 05-TN1900-E17, 05-TN1900-E18, 05-TN1900-E25, 05-TN1900-E27, 05-TN1900-E7, 05-YORK-PEARSON | none |
| 06 | MSA, agreement, PT, reliability | 54 | R03, R09b, R11, R14, R14b, R27c, R37, R40, R41, R42a, R42b, R43, R44a, R44b, R45, R46, R47, R48, R49, R50, R51, R71, R72, R73, R74, R76, R77, R78, R79, R80, R81, R82, R83, R84, R85, R86, R87, R88, R89, R90, R91, R92, R93, R94, R95, R96, R98, R99, R152, R153, R160, R172, R173, R181 | 06-CCC-BIAS, 06-FLEISS, 06-GRR-BALANCED, 06-GTHEORY, 06-GUM-H5, 06-GUM5-EX12, 06-ICC-SF1979, 06-KAPPA, 06-KRIPPENDORFF, 06-NIST-NESTED, 06-PT-CONSENSUS, 06-TN1900-E10, 06-TN1900-E12, 06-TN1900-E21, 06-TN1900-E23, 06-TN1900-E24, 06-TN1900-E28, 06-TN1900-E30, 06-TN1900-E31 | none |
| 07 | Classical DOE | 17 | R15, R24a, R24b, R25, R52, R99, R100, R101, R102, R103, R104, R105, R106, R107, R108, R174, R175 | 07-CCD-BBD, 07-DSD-6, 07-FRAC-2-4-1, 07-LENTH, 07-NIST-EDDY, 07-PB12 | none |
| 08 | Power and stopping | 13 | R15, R24a, R26, R27a, R28, R94, R109, R110, R111, R112, R113, R114, R115 | 08-ANOVA-POWER, 08-DESIGN-EFFECT, 08-GROUP-SEQ, 08-NIST-SAMPLESIZE, 08-SHARED-FLOOR, 08-TOST-POWER | none |
| 09 | Data and provenance | 12 | R19, R20, R29, R70, R149, R150, R151, R152, R153, R154, R155, R160 | 09-CLOCK-ALIGN, 09-INTERP-COV, 09-PAIRWISE-NONPSD, 09-TN1900-E22 | none |
| 10 | Dynamic metrology | 19 | R17, R18, R32, R116, R117, R118, R119, R120, R121, R122, R123, R124, R125, R126, R127, R128, R160, R176, R180 | 10-ALLAN-WHITE, 10-DFT, 10-PSD-WHITE, 10-SP1065-SUITES, 10-TN1900-E20, 10-ZOH-FIRST-ORDER | none |
| 11 | Fusion and identifiability | 8 | R129, R130, R131, R132, R133, R134, R135, R170 | 11-COV-INTERSECTION, 11-KF-STEADY, 11-OFFSET-CONFOUNDING | none |
| 12 | Optimal design | 14 | R16, R30a, R30b, R31, R136, R137, R138, R139, R140, R141, R142, R175, R178, R179 | 12-COPT-CALIBRATION, 12-DOPT-QUADRATIC, 12-EIG-SCALAR, 12-EIG-SHARED-OFFSET, 12-FISHER-HETERO | none |
| 13 | Interpretation and validation | 13 | R10, R15, R22, R27a, R34, R34b, R58, R59, R60, R76, R99, R131, R160 | 13-ATTENUATION, 13-NOT-EQUIVALENT, 13-SIMULTANEOUS-BAND, 13-STRD-LONGLEY, 13-TN1900-E19, 13-TN1900-E33 | none |
| 14 | Conformity and VOI | 11 | R07, R09b, R10, R21, R143, R144, R145, R146, R147, R177, R178 | 14-CAL-VS-REPEATS, 14-EVPI-EVSI, 14-GLOBAL-RISK, 14-GUM5-EX10, 14-JCGM106, 14-SPECIFIC-RISK | none |
| 15 | Traceability | 5 | R01, R14c, R20, R21b, R148 | 15-DRIFT-OOT, 15-SHARED-STANDARD | none |
| 16 | Workflow and labs | 4 | R19, R117, R155, R160 | 16-LAB-BASELINES, 16-LAB25-BASELINES, 16-TN1900-E14 | none |
| 17 | Release gate | 20 | R03, R04, R05, R06, R07, R09b, R11, R15, R17, R19, R20, R22, R32, R33, R35, R45, R56, R72, R124, R160 | none | M01, M02, M03, M04, M05, M06, M07, M08, M09, M10, M11, M12, M13, M14, M15, M16, M17, M18, M19, M20, M21, M22, M23 |
| 18 | Research | 15 | R26, R30a, R30b, R31, R38a, R131, R132, R133, R139, R140, R155, R156, R157, R158, R178 | none | none |
<!-- END GENERATED -->

## Reading the matrix

- A source ID listed here was cited in the work package text; see 19 for its verification level.
- A fixture listed here is defined in 20 and `data/fixtures.json`. The repository test that uses it must carry the fixture ID in its name.
- Work package 17 lists the benchmark rows it defines. Other work packages list the rows they mention.
