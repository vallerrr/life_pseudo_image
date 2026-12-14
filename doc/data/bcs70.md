# Source: BCS70 (1970 British Cohort Study)

*Last updated: 2026-11-14 (rev. 1).*

**Sensitivity:** `blind`, set by the project owner on 2026-11-14 (D49). The studies come
under the UK Data Service End User Licence, which limits access to registered,
authorised users. A remote model is not one of them. **The exact clause is not quoted yet:**
copy it here from the licence the owner accepted when registering. Until then the tier rests
on the owner's instruction, not on the text. No BCS70 row is read into an assistant's
context. Code is written against the codebooks below and run by the owner, and results come
back as aggregate reports (D22).

**What may be read:** the PDFs under `mrdoc/pdf/`, the `read<SN>.htm` and
`<SN>_file_information.rtf` files, and the UKDA data dictionaries (`mrdoc/ukda_data_dictionaries.zip`).
These dictionaries hold variable names, labels, value codes and each file's case count. They
hold no rows. **Never read:** any `.dta` under `stata/`, or anything under `data/analysis/bcs70/`.
Both are on the deny list in `.claude/settings.json`.

**Status in this project:** dictionary, fixture and analysis 05 written and tested on the
fixture (D50), and run on the real files by the owner since 2026-11 (D50–D59 reports in the ledger). The dictionary is
[`shared_bcs70_variables.py`](../../src/utils/shared_bcs70_variables.py) and the tasks are
[`shared_bcs70_tasks.py`](../../src/utils/shared_bcs70_tasks.py). The fixture is
[`tests/fixtures/bcs70_fixture.py`](../../tests/fixtures/bcs70_fixture.py), and the entry point is
[`05_bcs70_cnn.py`](../../src/data_analysis/05_bcs70_cnn.py). The owner runs `make bcs70-schema`,
then `bcs70-counts`, then `bcs70-run`, and sends each report.

---

## Provenance

- **What it is.** The 1970 British Cohort Study follows about 17,000 people born in Great
  Britain in one week of April 1970. Sweeps were at birth and at ages 5, 10, 16, 26, 30, 34,
  38, 42, 46 and 51. It is run by the UCL Centre for Longitudinal Studies (CLS) and
  distributed by the UK Data Service (UKDS), with one study number (SN) per sweep or dataset.
- **Where it came from.** Downloaded from UKDS by the project owner, in Stata format.
  **The acquisition date is not recorded.** Record it, with the edition, for every
  future download.
- **Where it lives.** `data/bcs70/UKDA-<SN>-stata/`, registered as `P.BCS70_DIR`. The folder is
  gitignored (`/data/bcs70/`). Immutable: never edited in place.
- **Identifier.** `BCSID` (case varies by file: `bcsid` at age 10). It is the same across sweeps
  after the CLS realignment of identifiers (`realignment_of_bcs70_identifiers_documentation.pdf`
  in each study).

## On disk (2026-11-14)

Edition = the DOI suffix in each study's `mrdoc/UKDA/UKDA_Study_<SN>_Information.htm`.
Cases and variables come from the UKDA data dictionaries.

| SN | sweep (age, year) | ed. | main file(s) | cases | vars |
|---|---|---|---|---|---|
| 2699 | 5, 1975 | 4 | `f699a/b/c`, `bcs70_1975_developmental_history`, `bcs2derived` | 13,133 | 131 + 391 + 121 + 196 + 13 |
| 3723 | 10, 1980 | 8 | `sn3723` (stata13_se), `bcs3derived`, `bcs70_1980_audiometry` | 14,868 | 2,961 + 17 + 8 |
| 4715 | 21 sample, 1992 | 2 | `bcs21yearsample` | 1,647 | 1,440 |
| 3833 | 26, 1996 | 3 | `bcs96x`, `bcs5derived` | 9,002 | 639 + 6 |
| 5558 | 29/30, 1999–2000 | — | `bcs2000` (stata13_se), `bcs6derived` | 11,260 | 4,019 + 10 |
| 5585 | 34, 2004–05 | 4 | `bcs_2004_followup`, `bcs7derived`, basic skills, parent and child files | 9,663 | 2,638 + 14 + … |
| 6557 | 38, 2008–09 | 4 | `bcs_2008_followup`, `bcs8derived` | 8,873 | 2,984 + 19 |
| 7473 | 42, 2012 | 3 | `bcs70_2012_flatfile`, `_derived`, `_unfolding` + spell files | 9,840 | 1,530 + 58 + 1,601 |
| 8611 | 46 accelerometry, 2016–18 | — | `bcs_age46_activpal_avg`, `_days` | 5,568 | 20, 28 |
| 6941 | partnership histories, 16–51 (1986–2024) | 5 | `…_partnership_histories_long`, `…_partner_histories_long` | 34,009 / 25,545 spells | 82, 84 |
| 2666 | birth, 1970 (+ 22-month subsample) | 2 | `bcs7072a`, `bcs1derived`; `bcs7072b` (subsample) | 17,194; 2,457 | 412 + 10; 160 |
| 8288 | age 16 reading and matrices tests, 1986 (a supplement, **not the age-16 sweep**) | 1 | `bcs1986_reading_matrices` | 3,651 | 183 |
| 8547 | 46, 2016–18 (main and nurse visit) | 2 | `bcs_age46_main` + spell, medication and diet files | 8,580 | 1,275 |
| 9347 | 51, 2021–24 | 2 | `bcs11_age51_main`, `_unfolding` + spell, income, benefit and diet files | 8,016 | 1,487 + 320 |
| 6943 | activity histories, 16–51 (1986–2024) | 5 | `bcs70_age16-51_activity_histories_long` | 106,534 spells | 106 |
| 3535 | 16, 1986 | 6 | `bcs7016x` (stata13_se), `bcs4derived`, `jiig-cal_occupational_interests` | 11,614 | 4,691 + 17 + 195 |
| 5641 | response, 1970–2021 | 4 | `bcs70_response_1970-2021`: `sex`, `cob`, twins, `outcme01`–`outcme11`, `data_availability` | 18,038 | 17 |

2666, 6943, 8288, 8547 and 9347 were downloaded by 2026-11-20 (exact date not recorded). They
arrived in `data/analysis/bcs70/` and were moved here unchanged. `data/analysis/bcs70/` also held a
byte-identical copy of every older study (same editions, `diff -rq` empty). That copy is redundant;
the owner may delete it.

## Missing (checked against UKDS and CLS, 2026-11-20)

| SN | what | licence | why it matters |
|---|---|---|---|
| 8006 | deaths dataset (dates) | Special Licence | only if death timing becomes an outcome; 5641 already codes "Dead" per sweep |

3535 and 5641 arrived on 2026-11-20, in place.

Not needed: the 22- and 42-month subsamples (about 2,500 people), COVID-19 surveys,
and the secure or sensitive files (9115, 8787, 9391, 9392).

## Schema report on the real files (2026-11-20)
- Every file present; ids unique in each; response file 18,038 cases.
- 2666 (birth) holds 17,194 ids, 607 of them not in the response file. The table is aligned
  on the response file, so those 607 are dropped (no later sweep can reach them either).
- Age 30: the benefits question has five mention slots (`bencod01`-`05`), not ten;
  `bencod11`+ is the separate health-benefits question. Dictionary and fixture corrected.

## Counts report on the real files (2026-11-20), and the fixes it led to
- Productive by sweep: 16,589 at birth, 13,135 at 5, 14,870 at 10, 11,615 at 16, 9,003 at 26,
  11,261 at 30, 9,665 at 34, 8,874 at 38, 9,841 at 42, 8,581 at 46, 8,016 at 51. Dead by 51: 1,047.
- Tasks (kept / cases): obese_46 7,411 / 2,458; diabetes_46 6,083 / 345; hypertension_46
  7,551 / 1,396; malaise_new_51 4,947 / 379; disabled_51 7,957 / 1,812; degree_34 9,576 / 3,747;
  not_working_51 7,913 / 995; benefits_51 7,321 / 751.
- Fixed after this report (dictionary and fixture; the counts must be rerun):
  - cognition 5/10/16: the scores are z-scores, and the old 0-300 range dropped everyone below
    the mean (about half the cells). Now only the code -1 is missing.
  - behaviour 5/10/16: Rutter totals as a share of their maximum (38; 1,900 for the age-10
    visual-analogue items; 38). Raw totals let age 10 dominate the window benchmark's 0-16 mean.
  - benefits 34: `b7bnco*` is one variable per benefit, holding the benefit's code when
    received and -1 when not; -1 had been read as missing, so only yes answers survived (464).
  - benefits 38: `b8inc05`/`b8inc06` (income support / "other state benefits") gave 43% yes and
    is not comparable with the other sweeps; the cell is dropped.
- Noted, not changed: highest NVQ falls from 2.69 (46) to 2.05 (51). The age-51 cell is in
  no image (every image ends at 46 or earlier). Malaise at 16 averages 0.40 of 22 items
  against about 0.16-0.21 later; it is a different instrument, and the networks scale it per sweep.
  Gestation is missing for 23% of each task's sample.

## Label changes after the D56-D59 runs (D60, 2026-12-14)

- **hypertension_46** is a case at a mean of readings 2–3 of 140+ systolic or 90+ diastolic, **or**
  on an antihypertensive medicine: any row of `bcs_age46_medication` (SN 8547, long, one row per
  medicine) with BNF subchapter `B10DRC4` 2.2 diuretics, 2.4 beta-blockers, 2.5 hypertension and
  heart failure or 2.6 nitrates and calcium-channel blockers, unless "not used in the last 7 days"
  (`B10MEDBIA = 2`). The subchapter does not split nitrates (2.6.1) from calcium-channel blockers
  (2.6.2). A treated person is a case even without a reading. The ledger's hypertension_46 rows
  use the measured definition only. Also available, not used: `B10HGHBPD` (doctor-diagnosed).
- **degree_34**'s manual life-course benchmark uses childhood windows [0, 6), [6, 11), [11, 17)
  (`benchmarks.windows_by_task`); the default windows gave it one.
- **Class at birth** enters once, as the image's age-0 `social_class` cell; the `birth_class` static (the same
  `BD1PSOC`) is no longer in analysis 05's `static_set` (D60, C3).

## Clock

One birth cohort, so age, sweep and calendar year coincide. The time axis is age at the sweep
(D49): 0, 5, 10, 16, 26, 30, 34, 38, 42, 46, 51. The bins are irregular. Fieldwork for some
sweeps spans two years (29/30, 34, 38, 46, 51), so the interview age varies within a sweep.
The age-21 sample (10%) is not a grid bin.

## Repeated measures seen in the codebooks (candidates, not yet a dictionary)

| row | sweeps (age) | where |
|---|---|---|
| Malaise | parent: 5, 10 · cohort member: 26, 30, 34, 42 (and 16, 46, 51 once downloaded) | `BD2MAL`, `bd3mmal`, `BD5MAL`, `BD6MAL`, `BD7MAL` (9 items), `BD9MAL` (9 items); the item count changes across sweeps |
| Rutter behaviour | 5, 10 | `BD2RUTT`, `bd3mrutt` |
| reading / maths | 5 (EPVT), 10 | `BD2READ`, `bd3read`, `bd3maths` |
| parental social class | 5, 10 | `BD2SOC`, `bd3psoc` |
| family income, benefits | 10 | `bd3inc`, `bd3ben` |
| BMI or height / weight | 5, 10, 30, 34, 42 | `BD9BMI` at 42; raw height and weight elsewhere |
| qualifications | 30, 34, 38, 42 | `HINVQ00`, `BD7HNVQ`, `BD8HNVQ`, `BD9HNVQ` (cumulative "up to") |
| economic activity, benefits | 38, 42 | `BD8ECACT`, `BD8STBE`, `BD9ECACT`, `BD9WRBEN` |
| smoking, alcohol | 38 / 42 | `BD8SMOKE`, `BD9NUALC`, `BD9AUDIT` |
| mental wellbeing | 42 | `BD9WEMWB` |
| diabetes, longstanding illness | 38, 42 | `b8khpb03`, `B9KHPB04`, `B9LOIL` |
| Malaise (9 items) | 46, 51 | `BD10MAL`, `bd11mal` |
| BMI | 46 (self-report and nurse-measured), 51 (self-report) | `BD10BMI`, `BD10MBMI`, `bd11bmi` |
| measured biomarkers | 46 | `B10HBA1C` (mmol/mol), `B10CHOL`, `B10HDL`, `B10BPSYSR1–3` / `B10BPDIAR1–3`, `B10WAISTAV` |
| doctor-diagnosed diabetes | 46, 51 | `B10DIABD`, `b11diabd` |
| WEMWBS, AUDIT, smoking | 46, 51 | `bd11wemwb`, `bd11audit`, `bd11smoke` (46: item-level) |
| economic activity, NS-SEC, tenure | 46, 51 | `BD10ECACT`, `BD10CNS8`, `BD10TENURE`; `b11econact2`, `b11cjnss8`, `bd11tenure` |
| income, benefits | 46, 51 | `B10INCW`; `bd11avg_inc`, `bd11bene` |
| disability (Equality Act) | 42, 46, 51 | `BD9DISEQ`, `BD10DISEQ`, `bd11diseq` |
| birth statics | 0 | `BD1PSOC` (class at birth), `BD1MAGE` (mother's age), `a0043b` (smoking in pregnancy), `a0009` (mother's age left education); birthweight and gestation to be located in `bcs7072a` |
| Malaise, Rutter, vocabulary, social class | 16 | `BD4MAL` (cohort member, 22 items), `BD4MMAL` (parent), `BD4RUTT`, `BD4READ`, `BD4PSOC` |
| height, weight | 16 (self-report) | `ha1.1` (kg), `ha1.2` (m); a measured version is still to be located |
| smoking | 16 | `f43a` (cigarettes in the last 24 h), `c6.18` (per week) |
| response per sweep | 0–51 | `outcme01`–`outcme11`: 1 productive, 0/2 refusal, 3 non-contact, 4 other, 5 ineligible, 6 not issued, 7 emigrant, 8 dead |
| sex | every sweep | `sex` in 5641 (birth sex; the reference), `SEX` / `cmsex` / `B9CMSEX` / `B10CMSEX` / `b11sex` (one per file, to be reconciled) |

Missing codes are negative numbers (for example −1 not known or not computed, −2 not stated),
with labels in each dictionary. They differ by sweep and are recorded per variable in the
dictionary module when it is written.

## Seams to handle

- In childhood the informant is a parent, nurse or teacher; from 16 it is the cohort member.
  Childhood and adult Malaise are not the same scale (the parent rates the parent's own
  distress at 5 and 10).
- The Malaise item count changes (24 items early, 9 from 34).
- Mode changes: the age-26 survey is postal and the age-38 survey is by phone, with a short questionnaire.
- Attrition is heavy and not at random. Use the response dataset and the CLS non-response
  guidance (`ncds_and_bcs70_response.pdf`).
