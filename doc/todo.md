# TODO

*Working list, started 2026-12-01. Items come from [`STATE.md`](STATE.md) (open
questions §3, extensions §4) plus the network fine-tuning plan. `STATE.md` stays the
authority on results; tick items here, record decisions in
[`decisions_shared.md`](decisions_shared.md) and results in the STATE ledger.*

Legend: **[owner]** needs a human decision or document; **[run]** a script the user runs
(blind data); **[build]** new code.

---

## A. Fine-tune the networks (next free decision id, proposed)

Goal: see whether the CNN / RNN can beat the benchmarks once they are tuned properly,
without the result being an artefact of choosing on test folds already seen.
Benchmarks stay as they are (decided 2026-12-01).

### A0. Protocol first, before any tuning run

- [ ] **[owner] When D56 meets real data (2026-12-08).** Every outer fold has been read
      (D29–D55). Either (a) one diagnostic run on an already-read outcome (6-year death, where
      the CNN trailed most, or diabetes), only to confirm the fix: benchmark AUCs equal the
      ledger's, `members_mean` near the old network, the ensemble's gain. Then freeze the full
      section A recipe under fresh outer seeds or held-out tasks. Or (b) no read-fold run at
      all; D56 goes straight into the frozen recipe. Decide before any D56 report is read.

- [x] **[run] `make hrs-eg-check` (D58, built 2026-12-09).** *Run 2026-12-09 (ledger): all pass under the adopted mass-ratio rule.* 6-year death: records GRU, attention CNN,
      RNN; both randomisation controls in every fold. Read against the pass rule below, fixed first.
- [x] **[owner] Map pass rule (D58).** *Adopted 2026-12-09 (D59): mass ratio < 0.2 in every fold; similarity reported only. `eg_check` passes.* Proposed: a control passes when its EG mass ratio is below 0.2 in
      every fold; similarity reported only (D14: a correct model keeps similarity 0.96–1.00). Decide
      before the `eg_check` report is read. If the maps fail, the rerun skips EG (5× the compute).
- [ ] **[owner] Shared-layer audit findings (2026-12-09).** Decide which to fix before the lockbox: complementary
      suppression in report counts; HRS deaths with a death wave but no `RADAGE_M` left unknown;
      BCS70 measured hypertension ignores treatment; the age-0 class is both a static and an image cell.
- [ ] **[owner]** Write the tuning decision: the search space, the trial budget, the lockbox and what counts
      as a win, e.g. "network minus best benchmark > 0 with the fold-paired 95% interval
      above zero on the lockbox, on at least k of 13 tasks". Fixed before any result is read.
- [ ] **Lockbox power (2026-12-08).** A 15% lockbox gives a paired-gap interval of roughly
      ±0.012 AUC on diabetes (dementia: ~33 cases), against effects of ±0.005. Prefer holding
      out *tasks* (tune on the five D48 outcomes; open once on stroke, ADL, dementia and the
      BCS70 tasks at full size) or nested CV on fresh outer seeds. Decide in the tuning decision.
- [ ] **[build]** Lockbox split: hold out ~15% of households per cohort and task with a new
      seed (`StratifiedGroupKFold`-style, grouped by household); stored as an ID list hash in
      the report, never used for tuning or for choosing between variants.
- [ ] **[build]** Development folds: the remaining 85% gets fresh 5 × 3 folds with a new seed
      (the D29 seeds have been read in reports many times).
- [ ] **[build]** A guard in code: the lockbox profile refuses to run unless a frozen config
      hash is supplied, and writes that hash into the report.

### A1. Tier 1: cheap, likely closes the remaining deficits

- [ ] **Records GRU as the main network** (D53): it already ties the RNN and beats the CNN on
      HRS death (+0.007) and new depression (+0.011). Keep CNN for the maps.
- [ ] **Wider search** with Optuna / TPE, ~40–60 trials per task, scored by inner-fold log
      loss: width, GRU layers (1–2), dropout (0–0.4), weight decay (1e-6–1e-2), learning rate,
      batch size, cosine / one-cycle schedule, attention pooling vs final state, how statics
      enter (head vs every step).
- [ ] **Seed ensembles**: 5–10 seeds per fold, average the probabilities. *Partly done by D56:
      every network is a 5-member K-fold ensemble (distinct folds and seeds). Left open: more
      members, or several seeds per fold.*
- [ ] **Regularisation for sparse panels**: random cell masking during training (mask set
      to 0), stochastic weight averaging, early stopping on inner AUC as well as loss.
- [ ] Run on both cohorts (8 BCS70 tasks, 5 HRS outcomes); read dev results; then one
      lockbox run.

### A2. Tier 2: where networks can use information trees cannot

- [ ] **Self-supervised pretraining** (= STATE §4.2): masked-cell reconstruction on everyone,
      including people outside each task sample (HRS 45,234 vs ~12,011 per task; BCS70
      ~17,000 vs 5–10k), then fine-tune per task. Also report reconstruction vs per-person
      mean, last value carried forward and MICE. Check the synthetic-record caveat (Q1).
- [ ] **Multi-task training**: one encoder, one head per outcome (all 8 BCS70 tasks / all 5
      HRS outcomes), optional next-sweep prediction as an auxiliary loss.
- [ ] **Cross-cohort transfer** (= STATE §4.3): harmonise a shared core (BMI, smoking, work,
      partner, mental health), pretrain on one cohort, fine-tune on the other.

### A3. Tier 3: change the inputs so order can matter

- [ ] **BCS70 activity histories**: monthly employment / partnership spells, read on event
      time (records GRU or a transformer with continuous age embeddings). Files are on disk.
- [ ] **Raw survey items** before the 12-row dictionary (hundreds per sweep).
- [ ] **Survival heads** at several horizons for death and incident outcomes.

---

## B. Paper and claims

- [ ] **[owner] Q12 — what the paper claims.** The networks tie on 2 cohorts, 13 outcomes;
      D53 says a network needs the history read along time, not the grid. Decide after A1.
- [ ] **B5** (Q19): EG row shares compared across outcomes. Not built.
- [ ] **B6** (Q19): calibration and decision curves. Not built.
- [ ] **Q21 follow-up**: a timing test after named events (widowhood, leaving work) on HRS.
- [ ] **Q21 follow-up**: a simulation with a known timing effect, to show the method finds
      order when it is there (links to section D).
- [ ] **Learning curve, sharpened** (STATE §4.4): power law per model on the D32 curves,
      projected gap with an interval; repeat within strata of observed bins (sparse vs dense).
- [ ] **Incident cases** (STATE §4.5): restrict chronic outcomes to incident cases or cut the
      image at first report; needed before any trajectory claim (D41 caveat).
- [ ] **Canvas profiles** `canvas_latest`, `canvas_no_bmi_latest` (D47): built, not run.
      Run or drop.

## B2. Life patterns and predictability (D55, built 2026-12-08)

- [ ] **[run]** `make hrs-patterns`: 6-year death at 74–76 (~45 min); then
      `04_hrs_chronic_cnn.py figures --report <report>`. First check: the CNN and RNN overall AUC reproduce the run
      (0.713 / 0.720).
- [x] **[run]** `make bcs70-patterns` (2026-12-08, read; ledger): degree by 34 (~20 min); then `05_bcs70_cnn.py figures --report <report>`.
      Check: CNN / RNN 0.734 / 0.737.
- [ ] Read both into the ledger (question 24): the gap to LightGBM summary by accumulation level and by event window,
      the sensitive-only contrast, and O − E per model; and the observed bins per group (detection bias).
- [ ] If a pattern-specific gap appears, repeat on a second outcome per cohort (new depression; disabled_51).

## C. Data governance

- [ ] **[owner] Q1 — HRS tier.** Find the HRS "Conditions of Use" clause on third-party
      transfer and record it in [`data/hrs.md`](data/hrs.md). Until then HRS stays `blind`.
- [ ] **[owner] Q23 — BCS70 licence.** Quote the End User Licence clause in
      [`data/bcs70.md`](data/bcs70.md).

## D. Simulation track (paused)

- [ ] **[owner] Q2 — approve the DGP**: human review of the six diagnostic reports in
      `output/figures/data_analysis/01_dgp_diagnostics/`.
- [ ] **[owner] Q3 — confirm the D11 kill-criteria thresholds** before any `study` result
      is read.
- [ ] **[owner] Q7 — adopt or reject D14's K2 / K4 amendments**; needed before any
      attribution claim, on HRS as much as on the simulation.
- [ ] **[build] Q8 — model-independent outer folds** in the simulation job (it seeds by
      model name; HRS / BCS70 already do not).
- [ ] **[owner] Q4 — how to run the study profile** (~147 h serially): as is, minimum
      scenario set, fewer replicates, tune once per cell, or a cluster.
- [ ] **Q5 — is recovery testable at this signal strength?** (oracle gain 0.02–0.05 AUC).
- [ ] **[build] Mirror D56 in analysis 02 before the `study` profile runs.** `_fit_on` in
      `data_analysis_02_pseudo_image_cnn_job.py` holds out `early_stop_fraction` with
      `train_test_split` and never refits, and its tuning splits each inner fold again. Apply
      the same K-fold ensemble and inner-validation early stopping.

---

## Notes: the lockbox protocol

Every outer test fold has been scored and read many times (D29–D53). If we now try many
network variants and keep the one with the best outer-fold AUC, part of its "win" is luck
on those particular people: the test set has quietly become a tuning set. With gaps of
±0.005 and fold SDs of 0.006–0.010, that luck alone is enough to manufacture a win.

The lockbox fixes this:

1. **Split once, before tuning.** Set aside a slice of households (the lockbox) with a new
   seed. Nobody looks at its AUC.
2. **Develop on the rest.** All tuning, variant choice and reading of results use the
   development folds only (inner folds pick hyperparameters as now; outer dev folds
   compare variants).
3. **Freeze.** Write down the final recipe (architecture, search space, budget, seeds) and
   the win criterion in the tuning decision, and record its config hash.
4. **Open the box once.** Fit the frozen recipe on all development data, score the lockbox
   once, report that number whatever it is. No changes after opening; a second attempt
   needs a new lockbox (e.g. the other cohort, or fresh people).
