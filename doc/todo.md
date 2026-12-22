# TODO

*Working list, started 2026-12-01. Items come from [`STATE.md`](STATE.md) (open
questions §3, extensions §4) plus the network fine-tuning plan. `STATE.md` stays the
authority on results; tick items here, record decisions in
[`decisions_shared.md`](decisions_shared.md) and results in the STATE ledger.*

Legend: **[owner]** needs a human decision or document; **[run]** a script the user runs
(blind data); **[build]** new code.

---

## X. D60 rerun: pending decisions, then the build (2026-12-14)

Pending, before any code:
- [x] **[owner]** Network search space and budget: TPE, 40 trials (adopted 2026-12-14).
- [x] **[owner]** 10 seeds = 10 repeated household partitions, one seed per repeat for split and networks (2026-12-14).
- [x] **[owner]** One lockbox per task, stratified on its label (2026-12-14).
- [x] **[owner]** Secondary analyses on development data only, all 10 repeats on the cluster (2026-12-14).
- [x] **[owner]** `history`-shuffle caveat kept; complementary suppression for publication only (2026-12-14).
- [ ] **[owner]** HRS and BCS70 licences for EuroHPC (Q1, Q23): to check before any data moves.
- [x] **[owner]** Records GRU: in the main run only (2026-12-14).
- [x] **[owner]** Comparators fixed for all tasks: LightGBM cells and `elastic_net_cells`; a win needs both (2026-12-14).
- [x] **[owner]** BMRC first (2026-12-14): data in `<parent>/pseudo_image_data/`; the launcher follows `aleatoric_luck`.

Build, once those are settled:
- [x] Lockbox split (ID hash in reports) and 5 × 10 development folds; the frozen-config-hash guard (`shared_design`).
- [x] Per-fit metric rows (AUC, AUPRC, log loss, Brier, ICI, calibration intercept and slope, F1 / precision / recall,
      hyperparameters, trial log); out-of-fold predictions kept in the blind directory only (`06_rerun.py`, rows CSV).
- [x] TPE search for the networks (`search`, each network's `space`); attention pooling as the CNN default.
- [x] Data fixes: HRS death wave without `RADAGE_M`; BCS70 hypertension with medication; degree_34 childhood
      windows; new diabetes task (counts first); canvas profiles removed — *done*. Age-0 class: *decided 2026-12-14*, the image cell kept and the `birth_class` static dropped — done.
- [x] CPU determinism (torch, LightGBM, and the elastic net's saga, seeded), fixed threads, per-cell sharding and a
      merge step (`06_rerun.py` `cell` / `finalize`); figure names with the time of day; learning-curve shares weighted
      equally; ICI and calibration in the metrics; the clean-tree guard (`launch/`).
- [x] `new_diabe` in the `rerun` conditions (counts 2026-12-14 allow it; Gate 2).
- [x] Cluster Python: BMRC has no 3.12 module (2026-12-15), so `Python/3.11.3-GCCcore-12.3.0` with numpy 2.4.6 and
      scipy 1.17.1 (`requirements.txt`); the full suite passes under that set.
- [x] The cluster conductor, BMRC first (`run.sh`, `launch/`, from `aleatoric_luck`: one worker per core claiming cells
      from a shared counter, resume, finalize once all are done); EuroHPC later (a site profile).
- [x] **[owner]** BMRC: upload the data; a timing run (`--max-cells 6`), then development per cohort.
      HRS development done 2026-12-18 (`06_rerun_hrs_development_20261218_215739`, hash `e7736fa3e7308c48df16b40083ec21465f65fead76a2197bd2a1401e3efb58b3`;
      read 2026-12-19, ledger). BCS70 development done 2026-12-21 (`06_rerun_bcs70_development_20261221_075519`,
      hash `20b20c6031afa6f5929d23959e7e9060d6689e548b9aa5c1a84d7281f03edf60`; read 2026-12-22, ledger).
- [x] Read the BCS70 development report into the ledger; record its config hash (2026-12-22).
- [ ] Open both lockboxes once, after BCS70 development is read and before anything else changes:
      `--stage lockbox --frozen-hash <cohort's development hash>`, HRS 90 cells (9 tasks × 10 seeds), BCS70 80;
      then `06_rerun.py verdict --report <hrs lockbox> <bcs70 lockbox>`.
- [ ] Wire the secondary analyses to `shared_design` (development rows only, 10 repeats); never on the lockbox.

---

## R. Code review fixes (verified against the code 2026-12-08)

Do the high-priority items before any section A tuning run: they change what the networks
are compared against. *Checked:* a short note of what was checked in the code.

### R1. High priority: can change headline results

- [x] **[build] Networks lose 20% of their training data.** *Done 2026-12-08, D56: a K-fold
      ensemble per network fit (every household trains K − 1 members and stops one), tuning
      early-stops on the inner validation fold, and `inner_predictions` fits ensembles. Not
      yet run on real data (A0 decides when). The analysis 02 `_fit_on` part is in D below.* `_fit_network` holds out
      `early_stop_fraction: 0.2` of households for early stopping and never refits on the
      full fold, while the benchmarks refit on 100% of the outer training fold. Inside
      `tune()` the 3 inner folds cut this again to 2/3 × 0.8 = 53.3%. The same applies to
      `_fit_on` in `02_pseudo_image_cnn_job.py` (`train_test_split`). Fix: refit on the whole
      fold for the best epoch count. Also decouple D40 `inner_predictions`: networks lose
      the 20% there too, while LightGBM refits on the whole inner part, so stack weights lean
      toward LightGBM.
      *Checked:* `data_analysis_04_hrs_chronic_cnn.py` `_split_for_stopping`/`_fit_network`/`tune`;
      `_comparisons.py` `inner_predictions`.
- [x] **[build] Plain mean pooling over bins** *Built 2026-12-08, D57: `pooling` (masked_mean,
      attention) and `age` options for both conv heads, tested as arms in `make hrs-pooling` /
      `make bcs70-pooling`; the default is unchanged. Run 2026-12-09 (ledger): attention halves the CNN's HRS death gap to the GRU, age adds ≤ 0.002, BCS70 unchanged. Default decision: with A1's network choice.* in `PseudoImageClassifier.head_from` and
      `KernelNet.head_from` (`.mean(dim=2)`): observed and empty bins are averaged equally
      and nothing encodes age position, so recency is lost (HRS death and depression,
      BCS70). Test masked attention pooling and/or a normalised age-coordinate plane. A1
      lists attention pooling only for the GRU, so this extends it to the CNN.
- [x] **[build] Grad-CAM is not valid for `PseudoImageClassifier`.** *Dropped from the design 2026-12-09, D58: no run computes it; maps are EG only.* (1) `g.mean(dim=(2, 3))`
      gives one weight per plane, but `self.collapse = Conv1d(planes * C, hidden, 1)` weights
      each row separately, so the row-wise invariance Grad-CAM assumes does not hold. (2) Kernels
      with an even height (4×5, 10×\*) pad top = 1 and bottom = 2 (`ConvEncoder._pad`,
      `KernelNet._pad`), which shifts the maps by +0.5 row per layer, so +1.5 rows after 3
      layers. Fix: average gradients over time only (one weight per row) and use odd heights
      (3×5, 5×5). Otherwise drop Grad-CAM and keep EG.
- [x] **[build] EG references come from unobserved baseline cells** *Done 2026-12-09, D58: `attribution.reference: observed`, `n_baselines` 200.*
      (`02_pseudo_image_cnn_model.py` `expected_gradients`): `reference = where(observed,
      baselines[pick, 0], values)` checks only the explicand's mask, not the baseline's.
      Unobserved baseline cells are imputed to 0, which shrinks |values − reference| more on
      sparse rows. Fix: draw each cell's reference from training people who observed that
      cell.
- [x] **[build] D31 stability: the split and the init share one seed.** *Done 2026-12-08,
      D56: `_fit_network(split_seed=...)`; every seed and row-order refit stops on seed 0's
      households, so seeds differ only in initialisation.* `perm0..k` all call
      `_fit_network(..., net_seed + 10)`, which is seed0's seed for both the early-stopping
      split and the initialisation, while `seed1..` use `net_seed + 20, +30`, so new splits
      too. Row-shuffle Spearman is therefore inflated above the seed floor. Fix: pass a
      separate `split_seed` and `init_seed` to `_fit_network`/`fit_classifier`.
- [x] **[build] D55 patterns: O − E is biased when folds drop out.** *Done 2026-12-09, D59: fold-paired O − E and gaps only on complete folds; `oe_pooled` for every group.* `_per_fold` skips any
      fold with fewer than `MIN_CELL` (11) cases or controls in the group, so whether a fold
      counts depends on its case count, which biases O − E upward for borderline groups. Fix:
      flag or suppress O − E when `folds < outer_folds`, or compute a pooled O − E over all
      folds when the pooled cell meets `min_cell`. The uncommitted F1 work does not touch this.

### R2. Medium priority: fairness, reproducibility, statistical validity

- [ ] **[build] Networks search 4 points with fixed light regularisation.** The grid is
      `width`/`hidden` {16, 32}/{32, 64} × `lr` {3e-4, 1e-3}, with `dropout: 0.1` and
      `weight_decay: 1e-4` fixed. LightGBM searches 8 points on top of fixed regularisation
      (subsample, colsample 0.8, `reg_lambda` 1), and ridge searches 10 Cs. The CNN has 28k / 75k
      parameters (width 16 / 32; `collapse` 15k / 31k) and the RNN 26k / 69k, for ~7,800
      training people on death. *Partly done 2026-12-08:* `training.optimizer: adamw`
      (decoupled decay, weights only; `make_optimiser`, `tests/test_optimiser.py`). The default
      stays `adam` (coupled L2), so no earlier run changes. *Left open:* searching `dropout`
      and `weight_decay` (AdamW ~1e-3–1e-1). That is A1's wider search: run it under A0's
      protocol, not on the read folds. A 3 × 3 regularisation grid on the current 4 points is
      36 points, ~6.5× the network fitting time; TPE with ~40 trials costs about the same.
      *Checked:* `fit_classifier`, `tune`, the `networks` and `benchmarks` config blocks.
- [x] **[owner] LightGBM's inner score is read on its early-stopping fold.** *Decided 2026-12-09: left as is (benchmark freeze, symmetric with the networks since D56); recorded in D58.*
      `tune_lightgbm` early-stops on `val_idx` and scores `inner_log_loss` on the same
      `val_idx`, so inner scores are slightly optimistic. Since D56 the networks' `tune` does
      the same (early-stop and score on the inner validation fold), so the optimism is now
      symmetric, and only the choice between grid points uses it, never a test fold. No change
      while the benchmarks are frozen (2026-12-01). If it is fixed, fix both: e.g. stop on a
      household split of the fit part, or score with the round count averaged over the other
      inner folds. *Checked:* `_benchmarks.py` `tune_lightgbm`, `tune`.

- [x] **[build] Seeds follow each arm's position in the list.** *Done 2026-12-09, D59: `network_seed` hashes the arm's name.* `net_seed = seed + 1000 * n`
      (`run_fold`), `1000 * (n + 1)` (stability) and `1000 * n + 17 + k` (`inner_predictions`)
      tie each network's split and initialisation to its index in `config["networks"]`. The
      same network (e.g. `rnn`, `cell_z`) therefore gets other seeds in `run` and in
      `scaling` (D33) or `kernels` (D30). Fix: seed by a stable hash of the arm's name/role.
- [x] **[build] BCS70 life course: the "saturated" model is not saturated** *Done 2026-12-09, D59: 15-term path model, `lifecourse_lrt` once on complete cases.*
      (`05_bcs70_cnn_comparisons.py` `hypotheses`): `saturated = d` is the 4 additive
      indicators, so `mobility` is not nested (already flagged by `NOT_NESTED`). Use the full
      2⁴ indicator model. Compute the LRT once on the complete cases instead of averaging
      `chi2.sf` over 5 overlapping training folds (`p_mean_fold`).
- [x] **[owner] `device: auto` for the paper runs** *Decided 2026-12-14, D60: `device: cpu`, deterministic torch and LightGBM, fixed threads (build in X).* (04 and 02 configs): it selects Apple
      MPS, which does not give bit-identical results run to run. Decide whether final runs
      pin `device: cpu`.
- [ ] **[owner] Caveats to record.** *(2) decided 2026-12-14, D60: childhood windows [0, 6), [6, 11), [11, 17). (1) pending (recommended: keep and record; it biases toward finding order).* (1) `time_shuffled(..., "history")` keeps the latest
      bin with *any* observation in place, so a row missing at that bin still has its own
      latest value shuffled. (2) The degree_34 image covers ages 0–16, so `windows: [[0, 17],
      [17, 35], [35, 60]]` leaves `logistic_windows` with one window, [0, 17). If it is kept
      as a manual life-course benchmark, add childhood windows (e.g. [0, 6], [6, 11], [11, 17]).

### R3. Low priority: hygiene and docs

- [ ] **[build] Small fixes.**
      - *Decided 2026-12-09: left as is, recorded in D58 (never reaches the outer test fold).* Linear benchmarks: `_linear` fits `SimpleImputer`/`StandardScaler` on the whole fold
        before `LogisticRegressionCV` picks C, so they leak into the inner folds. Move them
        inside the CV.
      - *Done 2026-12-09, D58 (`randomised_classifier`).* `randomised_copy` resets `head[-1].bias` (the prevalence intercept) for 04/05 models.
        Keep it, as D09 does for the hazard baseline.
      - *Done 2026-12-09, D58 (all 27 profiles load as before).* `04_hrs_chronic_cnn.py` `load_config` merges profiles one level deep. Use the
        recursive `_merge` from `05_bcs70_cnn.py`.
      - Learning curve: share 1.0 runs once, while smaller shares run per repeat, so the OLS
        slope underweights 1.0. Weight it equally.
      - `figures`: `stamp = stem.rsplit("_", 2)[-2]` keeps only the date, so same-day
        reruns overwrite each other. Include HHMMSS.
- [ ] **[doc] Sync stale docs.**
      - `doc/conventions.md`: add `05_bcs70_cnn` and the new 04 submodules
        (comparisons, stability, learning_curve, subgroups, pathways, patterns).
      - `doc/data/hrs.md` and `doc/data/bcs70.md`: remove the "never run on the real file(s)"
        headers.
      - `doc/data/hrs.md`: change the death horizon default from 10 to 6 years (D48).
      - D37 and D41/D44 in `decisions_shared.md`: D37's reach note says 14 bins, which is right
        for the original image (K = status_bin − 1) but would be 15 under the D48 canvas
        image, so add a note rather than replace it. D41/D44 say diabetes and hypertension,
        but the profiles run `[diabe]` only since D45.

---

## P. Pre-BMRC audit (PI review, 2026-12-14)

Gates before launching the D60 rerun on BMRC: 1–3 locally, a clean committed tree, then 4 on BMRC.

### Gate 1. Code and config (done 2026-12-14)
- [x] `06_rerun.py`: networks are the config's `networks`, so `lightgbm_static` / `lightgbm_mask` get no gaps.
- [x] Dementia left out of the lockbox verdict (`shared_rerun.DESCRIPTIVE_ONLY`), its metrics and intervals kept.
- [x] `launch/experiment.py`: the environment lock is a POSIX record lock (`lockf`), not node-local `flock`.
- [x] `--tasks` is part of the config hash, so a subset development run can never open the whole profile's lockbox.
- [x] `new_diabetes` profile: `prediction_counts: true`.
- [x] `undated_deaths_labelled` counts kept people only.
- [x] Hygiene: `environment.yml` floors (scikit-learn ≥ 1.8, LightGBM ≥ 4.7); BCS70 hypertension title "measured or
      treated". The fixture `.dta` and `.DS_Store` were already ignored and untracked.

### Gate 2. Protocol calls (owner; before the config hash is frozen) — decided 2026-12-14 (the user took the recommendations)
- [x] Lockbox seeds: keep 10; the lockbox gap is the mean over seeds of each seed's gap, one household bootstrap
      shared by every seed (`seed_mean_gaps`), so the lockbox measures the K = 5 recipe, not a 50-member ensemble.
- [x] Expected Gradients (and the map sanity controls) in development repeat 0 and every lockbox seed only
      (`attribution.development_repeats: 1`); repeats 1–9 fit and score only.
- [x] Label-shuffle control on every fold of repeat 0 (`sanity.label_random_folds: [0, 1, 2, 3, 4]`).
- [x] Holm over the secondary networks: corrected-t p (development) and bootstrap p (lockbox), adjusted across
      `cnn` and `records` per comparator and metric (`p_holm`, `add_holm`); the verdict reads the image GRU only.
- [ ] Secondary analyses (stability, learning curve, subgroups, patterns, pathways, comparisons) still use pre-D60
      5-fold splits with no lockbox isolation: do not run them under D60 until they use `shared_design`'s
      development rows (decided: development only, 10 repeats; **not built**). Does not block the main development run.
- [x] `new_diabe` in the HRS `rerun` conditions (counts 2026-12-14: 5,598 kept, 529 cases at 74–76).

### Gate 3. Local real-data checks (owner)
- [ ] `make bcs70-schema`, `make bcs70-counts`: the medication file loads; hypertension_46 cases above the
      measured-only 1,396.
- [ ] `make hrs-new-diabetes-counts` (now with the exclusion detail).
- [ ] `make test`; commit; `git status --porcelain` empty.

### Gate 4. Governance and BMRC pre-flight (owner)
- [ ] Licence check (Q1, Q23); `chmod 700` (or the project group) on `<parent>/pseudo_image_data/`.
- [x] `module avail Python`: BMRC has 3.11.3, not 3.12 (2026-12-15); the profile and pins now use 3.11.
- [ ] `sinfo -h -N -p long -o "%c|%m|%Z"` for outlier nodes
      (worker sizing takes the smallest node and does not filter by the constraint).
- [x] Dry run, then the 6-cell timing run: the venv builds from the login-node wheels; `pytest` in it;
      seconds per cell, `failures-r*.jsonl`, `sacct -o MaxRSS`. Multi-node claiming is first exercised by development.
      Third attempt (job 38100761, 2026-12-16/17, trimmed CNN, `9d43221`): 6 repeat-0 cells (with maps), all done,
      0 failures, 30,557-37,404 s (8.5-10.4 h) each. Per cell: benchmarks ~8 min; `rnn` 1.1-1.5 h + maps ~4 min;
      `cnn` 5.1-7.3 h + maps 23-48 min; `records` 0.8-1.6 h + maps ~4 min. MaxRSS 2.0 GiB per worker (4G is enough).
      HRS development: ~450 x 9 h = ~4,000-4,500 core-hours; 19 nodes x 24 runs every cell at once.
      First attempt (job 37986442, 2026-12-15/16): no cell finished within its 24 h limit, so nothing was
      written. Second (attempt 38067046, per-trial lines): benchmarks ~8 min, `rnn` search + fit ~1 h, maps ~4 min,
      CNN trials 6-78 min each (40 would be ~15-20 h); cancelled for the trim below.
- [x] **Trim the network search before the development hash is frozen** (decided 2026-12-16 from the per-trial
      lines: the CNN only, 20 trials, width {16, 32}; GRUs keep 40. D60 in `decisions_shared.md`). Next: a
      timing run of the trimmed config (`records`, CNN ensemble and maps, MaxRSS), then development.
      At 40 trials × 3 inner fits + 5 members, up to 200 epochs each, three networks, a cell takes >24 h on one
      core, so HRS development needs ~11,000–18,000 core-hours (BCS70 on top). Options, least change to the
      design first:
      1. Optuna pruning: stop a trial after its first inner fold when it is clearly worse than the median.
      2. Search-only early stopping: e.g. `max_epochs` 100, `patience` 10 in the inner fits; the final ensemble unchanged.
      3. Fewer trials: 25 (startup 8) instead of 40.
      4. If still too slow: 2 inner folds, or the `records` network on the lockbox only.
      Each one changes the config hash; record the choice in D60 and `decisions_shared.md`.
      BMRC (2026-12-16): QOS `normal`, 600 CPUs per user; `long` MaxTime 10 days. So the untrimmed search fits
      (HRS development on 19 nodes × 24, every cell at once, ~2 days); trimming now saves the project's fair
      share (mills.prj FairShare 0.68; the run would be ~25× its recent usage), not feasibility.

### Gate 5. Documentation (done 2026-12-14)
- [x] D60 header, comparator bullet, TPE budget per cell; this file's A0/A1; `doc/data/` status headers and the
      6-year death default; STATE's D55/D58/D59 status and test count.

---

## A. Fine-tune the networks (next free decision id, proposed)

Goal: see whether the CNN / RNN can beat the benchmarks once they are tuned properly,
without the result being an artefact of choosing on test folds already seen.
Benchmarks stay as they are (decided 2026-12-01).

### A0. Protocol first, before any tuning run

- [x] **[owner] When D56 meets real data (2026-12-08).** *Closed 2026-12-14, D60: option (a) was taken (death, pooling, `eg_check`, BCS70 main run on read folds); the rerun uses a lockbox and fresh development folds.* Every outer fold has been read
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
- [x] **[owner] Shared-layer audit findings (2026-12-09).** *Decided 2026-12-14, D60: fix the HRS death label, BCS70 hypertension (medication) and the age-0 class (first: blank the image cell; reversed the same day: the `birth_class` static dropped, the image cell kept); complementary suppression pending (recommended: publication tables only).* Decide which to fix before the lockbox: complementary
      suppression in report counts; HRS deaths with a death wave but no `RADAGE_M` left unknown;
      BCS70 measured hypertension ignores treatment; the age-0 class is both a static and an image cell.
- [x] **[owner]** *Written 2026-12-14 (D60): lockbox, 5 × 10 development folds, win/tie/loss, image GRU primary, per-fit metrics, the TPE search space and its 40-trial budget.* Write the tuning decision: the search space, the trial budget, the lockbox and what counts
      as a win, e.g. "network minus best benchmark > 0 with the fold-paired 95% interval
      above zero on the lockbox, on at least k of 13 tasks". Fixed before any result is read.
- [x] **Lockbox power (2026-12-08).** *Decided 2026-12-14, D60: a 15% household lockbox on all 16 tasks; dementia's lockbox result descriptive only.* A 15% lockbox gives a paired-gap interval of roughly
      ±0.012 AUC on diabetes (dementia: ~33 cases), against effects of ±0.005. Prefer holding
      out *tasks* (tune on the five D48 outcomes; open once on stroke, ADL, dementia and the
      BCS70 tasks at full size) or nested CV on fresh outer seeds. Decide in the tuning decision.
- [x] **[build]** *Built 2026-12-14 (`shared_design`).* Lockbox split: hold out ~15% of households per cohort and task with a new
      seed (`StratifiedGroupKFold`-style, grouped by household); stored as an ID list hash in
      the report, never used for tuning or for choosing between variants.
- [x] **[build]** *Built 2026-12-14 (`shared_design`): 5 outer folds × 10 repeats (each a new household partition), 3 inner folds.* Development folds: the remaining 85% gets fresh 5 × 3 folds with a new seed
      (the D29 seeds have been read in reports many times).
- [x] **[build]** *Built 2026-12-14 (`require_frozen`; `launch/` also checks for a finalized development run).* A guard in code: the lockbox profile refuses to run unless a frozen config
      hash is supplied, and writes that hash into the report.

### A1. Tier 1: cheap, likely closes the remaining deficits

- [x] ~~**Records GRU as the main network** (D53)~~ *Replaced 2026-12-14, D60: the image GRU (`rnn`, D24) is
      primary, the attention CNN secondary, the records GRU a reference (does the grid cost anything).*
- [x] *Built 2026-12-14 (D60: 40 trials per network per cell, constant or cosine).* **Wider search** with Optuna / TPE, ~40–60 trials per task, scored by inner-fold log
      loss: width, GRU layers (1–2), dropout (0–0.4), weight decay (1e-6–1e-2), learning rate,
      batch size, cosine / one-cycle schedule, attention pooling vs final state, how statics
      enter (head vs every step).
- [ ] **Seed ensembles**: 5–10 seeds per fold, average the probabilities. *Partly done by D56:
      every network is a 5-member K-fold ensemble (distinct folds and seeds). Left open: more
      members, or several seeds per fold.*
- [x] *D60: random cell masking {0, 0.1, 0.2} built into the search; no SWA; one stopping criterion (loss).* **Regularisation for sparse panels**: random cell masking during training (mask set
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
- [x] **Canvas profiles** `canvas_latest`, `canvas_no_bmi_latest` (D47): built, not run.
      Run or drop. *Dropped 2026-12-14, D60.*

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

## D. Simulation track (paused; not run on EuroHPC, D60)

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
