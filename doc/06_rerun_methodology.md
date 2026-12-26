# 06 — The D60 rerun: models and methodology

**Purpose.** This file covers how the current analysis runs: which models are fitted, on what input, how
they are tuned and scored, and where the work stands. It brings together the model decisions D23–D60 as
they hold today, and the secondary analyses' design (D61, §8). Every setting in §2–§7 was checked against the code and
the `rerun` profiles on 2026-12-23, and every number against the aggregate reports named in §9.

*Last updated: 2026-12-26 (rev. 2: both lockboxes scored; §8 is now D61's secondary design).*

| | |
|---|---|
| **Entry point** | [`src/data_analysis/06_rerun.py`](../src/data_analysis/06_rerun.py) (`prepare` → `cell` → `finalize` → `verdict`); cluster conductor [`run.sh`](../run.sh) + [`launch/`](../launch/README.md) |
| **Models** | [`src/utils/data_analysis_04_hrs_chronic_cnn.py`](../src/utils/data_analysis_04_hrs_chronic_cnn.py) (networks, training, search, ensembles, maps) · [`src/utils/data_analysis_04_hrs_chronic_cnn_benchmarks.py`](../src/utils/data_analysis_04_hrs_chronic_cnn_benchmarks.py) · conv encoder in [`src/utils/data_analysis_02_pseudo_image_cnn_model.py`](../src/utils/data_analysis_02_pseudo_image_cnn_model.py) |
| **Design / statistics** | [`src/utils/shared_design.py`](../src/utils/shared_design.py) (lockbox, folds, frozen hash) · [`src/utils/shared_rerun.py`](../src/utils/shared_rerun.py) (corrected t, bootstrap, Holm, verdict) |
| **Config** | [`data_analysis_04_hrs_chronic_cnn_config.yaml`](../src/utils/data_analysis_04_hrs_chronic_cnn_config.yaml) profile `rerun` · [`data_analysis_05_bcs70_cnn_config.yaml`](../src/utils/data_analysis_05_bcs70_cnn_config.yaml) profile `rerun` (inherits analysis 04's settings) |
| **Decisions** | D24 (GRU), D29 (benchmarks), D53 (records GRU), D56 (ensembles), D57 (pooling), D58–D59 (maps), D60 (protocol), D61 (secondary analyses) in [`decisions_shared.md`](decisions_shared.md) |
| **Sources** | HRS (RAND v2, `blind`) · BCS70 (`blind`). Only aggregate reports leave the blind directory (D22) |

---

## §1 The workflow now

What runs and in what order, with status. Solid arrows are the order of work; the colours show status as of
2026-12-26.

```mermaid
flowchart TD
    classDef done fill:#75BBD4,stroke:#274668,color:#274668
    classDef now fill:#E66859,stroke:#274668,color:#FFFFFF
    classDef next fill:#FEE7BA,stroke:#274668,color:#274668
    classDef paused fill:#E5E5E5,stroke:#555555,color:#555555

    subgraph DATA["Data → life image"]
        H["HRS RAND v2<br/>30 rows · 11 statics<br/>2-year bins from age 50"]:::done
        B["BCS70<br/>12 rows · 6 statics<br/>sweeps 0–46"]:::done
        IMG["Life image per person<br/>3 planes × rows × bins:<br/>value · mask · Δ"]:::done
        T["17 tasks<br/>HRS 9 at ages 74–76 · BCS70 8"]:::done
        H --> IMG
        B --> IMG
        IMG --> T
    end

    T --> SPLIT["Per task: 15% household lockbox<br/>stratified on the label, hash in reports"]:::done
    SPLIT --> DEV["Development: other 85%<br/>5 outer folds × 10 repeats"]:::done

    subgraph CELL["One cell = task × repeat × fold (cluster job)"]
        TUNE["Tune networks on 3 inner household folds<br/>Optuna TPE: GRUs 40 trials · CNN 20"]
        FIT["Fit K = 5 ensembles: image GRU · attention CNN · records GRU<br/>Fit 10 benchmarks (tuned on the same inner folds)"]
        SCORE["Score the test fold: AUC, AUPRC, log loss, Brier, ICI,<br/>calibration · EG maps + controls (repeat 0 only)"]
        TUNE --> FIT --> SCORE
    end

    DEV --> CELL
    CELL --> FIN["finalize: rows per cell × model;<br/>gaps vs LightGBM cells and elastic net cells,<br/>Nadeau–Bengio corrected t (k = 50)"]
    FIN --> HDEV["HRS development<br/>450 cells, 2026-12-18 · read"]:::done
    FIN --> BDEV["BCS70 development<br/>400 cells, 2026-12-21 · read"]:::done
    HDEV --> FROZEN["Recipe frozen: config hash per cohort"]:::done
    BDEV --> FROZEN

    FROZEN --> BLB["BCS70 lockbox: 80 cells (8 tasks × 10 seeds)<br/>scored 2026-12-22"]:::done
    FROZEN --> HLB["HRS lockbox: 90 cells (9 tasks × 10 seeds)<br/>scored 2026-12-24"]:::done
    BLB --> VER["verdict over both lockboxes:<br/>win / tie / inconclusive, image GRU vs both comparators"]:::now
    HLB --> VER
    VER --> SEC["Secondary analyses (D61), full sample, exploratory:<br/>image GRU vs LightGBM cells + elastic net cells<br/>time order · disagreement · life course · learning curve<br/>map stability · pathways · two cohorts · statics"]:::next
    SEC --> PAPER["What the paper claims (open question 12)"]:::next

    SIM["Simulation track: DGP + hazard CNN<br/>(analyses 01–03)"]:::paused
```

Status: light blue = done · red = in progress · cream = next · grey = paused.

**How we got here**, in short. Each step moved the comparison to a fairer or harder test. None of them
changed the headline: the networks tie or slightly beat the tuned benchmarks.

```mermaid
flowchart LR
    classDef step fill:#FFFFFF,stroke:#416FA0,color:#274668
    A["D23–D25<br/>HRS task, CNN + GRU<br/>on the image"]:::step --> Bm["D29<br/>tuned benchmarks<br/>(LightGBM, elastic net)"]:::step
    Bm --> C["D30–D47<br/>kernels, maps, scaling,<br/>time order, BMI, SES:<br/>tie; levels, not order"]:::step
    C --> D["D48–D54<br/>prediction design,<br/>BCS70, format test,<br/>new outcomes"]:::step
    D --> E["D56–D59<br/>K-fold ensembles,<br/>attention pooling,<br/>EG fixes"]:::step
    E --> F["D60<br/>lockbox rerun<br/>(now)"]:::step
```

---

## §2 Input: the life image

Each person is one tensor `(3, C, K)`: `C` rows (variables) by `K` time bins, in three planes
(`tensors()` in analysis 04):

| plane | content | scaling |
|---|---|---|
| value | the variable's value in the bin; unobserved cells get the scaled fill (0) | `cell_z`: per row and bin, mean and SD from same-age peers in the training fold (D33) |
| mask | 1 if observed, 0 if not | — |
| Δ | bins since the row was last observed, divided by `K` | — |

Static covariates are z-scored on the training fold. A static missing in that fold is filled with its
mean and gets a 0/1 indicator (`Scaler`).

| | HRS | BCS70 |
|---|---|---|
| clock | age at interview, 2-year bins from 50 (D17) | age at sweep: 0, 5, 10, 16, 26, 30, 34, 38, 42, 46 (D49) |
| rows | 30 (D26, D27): income, wealth, poverty, working, unemployed, Medicaid, not homeowner, financial strain, chronic stress, married/partnered, separated/divorced, times divorced, loneliness, life satisfaction, negative and positive affect, Big Five (5), depressive symptoms, BMI, smoking, ever smoked, drinking days, drinks per day, vigorous and moderate activity, sleep problems | 12 (D50): BMI, own Malaise, parent Malaise, behaviour, cognition, smoker, social class, owner-occupier, benefits, qualification, partner, paid work (9 for degree by 34: no adult rows) |
| statics | 11: birth year, female, Black, other race, Hispanic, foreign born, years of education, father's and mother's education, never married, lower occupation | 6: female, mother's age, mother left school, maternal smoking, birthweight, gestation (class at 0 is the image cell, not a static; D60) |
| image width | conditions: 12 bins (ages 50–74), status interview excluded · death, new depression, new diabetes: 13 bins (50–76), status interview included (D48) | everything before the label sweep: 9 sweeps (labels at 46), 10 (labels at 51), 4 (degree by 34: 0–16) |

### Tasks (17)

Counts are from the development reports; the percentage is the case rate (cases / n). The lockbox is 15% of households, stratified on the label, so its case rate matches development to within 0.2 points.

| cohort | task | label | dev n | dev cases (%) | lockbox n | lockbox cases (%) |
|---|---|---|---:|---:|---:|---:|
| HRS | `diabe` | diabetes ever, at the 74–76 interview | 10,209 | 2,521 (24.7%) | 1,802 | 445 (24.7%) |
| HRS | `hearte` | heart disease ever | 10,208 | 3,160 (31.0%) | 1,803 | 558 (30.9%) |
| HRS | `cancre` | cancer ever | 10,208 | 1,888 (18.5%) | 1,803 | 333 (18.5%) |
| HRS | `stroke` | stroke ever (D54) | 10,209 | 1,099 (10.8%) | 1,802 | 195 (10.8%) |
| HRS | `dementia` | dementia (waves 10+; D54) — *descriptive only* | 4,786 | 189 (3.9%) | 843 | 33 (3.9%) |
| HRS | `adl` | any ADL difficulty (D54) | 10,198 | 3,219 (31.6%) | 1,801 | 569 (31.6%) |
| HRS | `death` | death within 6 years, full follow-up only (D48, D60 fix) | 8,340 | 1,987 (23.8%) | 1,472 | 351 (23.8%) |
| HRS | `depression` | CES-D ≥ 4 at the next wave among those < 4 (D48) | 6,789 | 603 (8.9%) | 1,197 | 107 (8.9%) |
| HRS | `new_diabe` | first diabetes report within 3 waves (~6 y) among those free of it (D60) | 4,755 | 448 (9.4%) | 843 | 81 (9.6%) |
| BCS70 | `obese_46` | BMI ≥ 30 at 46 | 6,298 | 2,089 (33.2%) | 1,113 | 369 (33.2%) |
| BCS70 | `diabetes_46` | HbA1c ≥ 48 or diagnosed, at 46 | 5,170 | 293 (5.7%) | 913 | 52 (5.7%) |
| BCS70 | `hypertension_46` | measured BP ≥ 140/90 or medication, at 46 (D60) | 6,438 | 1,544 (24.0%) | 1,137 | 273 (24.0%) |
| BCS70 | `malaise_new_51` | new Malaise case at 51 among non-cases at 46 | 4,203 | 322 (7.7%) | 744 | 57 (7.7%) |
| BCS70 | `disabled_51` | disability at 51 | 6,763 | 1,539 (22.8%) | 1,194 | 273 (22.9%) |
| BCS70 | `degree_34` | degree by 34, from the childhood image (0–16) | 8,139 | 3,185 (39.1%) | 1,437 | 562 (39.1%) |
| BCS70 | `not_working_51` | not in paid work at 51 | 6,725 | 845 (12.6%) | 1,188 | 150 (12.6%) |
| BCS70 | `benefits_51` | on benefits at 51 | 6,222 | 637 (10.2%) | 1,099 | 114 (10.4%) |

---

## §3 The networks

All three share the same input tensor, statics and head: `Linear(summary + statics → h) → ReLU →
Dropout → Linear(h → 1)`. The output bias starts at the training prevalence's log-odds. The loss is binary
cross-entropy.

### 3.1 Image GRU — `rnn` (primary; D24, D60)

`RecurrentClassifier`. The image read as a sequence of bins:

* **Step input:** every row's value, mask and Δ at that bin (`3C` numbers), plus the statics if
  `statics: steps`.
* **GRU:** bidirectional, 1–2 layers, hidden {16, 32, 64}. Bidirectional is allowed because every bin comes
  before the label.
* **Summary:** `final`, the last state of each direction, or `attention`, a learnt softmax over the outputs
  of observed bins.
* **Why primary:** it matched or led every other network on both cohorts (D53, D56). It reads missingness
  explicitly through mask and Δ, which works like GRU-D without the learnt decay.

### 3.2 Attention CNN — `cnn` (secondary; D13, D57, D60)

`PseudoImageClassifier`: the image as a 2-D picture, rows × bins.

* **Encoder** (`ConvEncoder`): 3 conv layers with 4 × 5 kernels (rows × bins) and time dilations 1, 2, 4.
  Each layer uses ReLU and dropout. Same padding, not causal. Width (channels per layer) {16, 32}.
  * Receptive field: 1 + 4 · (1 + 2 + 4) = 29 bins, so 15 either side, which covers every image (13 bins
    at most). `build_network` refuses a CNN that cannot see the whole history (D13).
* **Collapse:** a 1 × 1 convolution from all rows' features at a bin to 32 units, so one vector per bin.
* **Pooling** (`BinPool`, `attention`): a learnt score per bin, softmax over the bins the person observed.
  Empty bins get no weight. This is the default since D60. The mean-pooled CNN of earlier runs survives only
  in the `pooling` profile.
* **Search budget:** trimmed to 20 trials (8 random first) and width {16, 32}. The CNN costs 35–150× the GRU
  per batch on one core (2026-12-16).

### 3.3 Records GRU — `records` (reference, main run only; D53)

`RecordsClassifier`: the long panel, no grid.

* **Steps:** only bins where the person observed any row. Each step holds the rows' values and masks
  (`2C`), the bin's age, and the gap since the previous record. Age and gap are both scaled 0–1 over the
  image's span; BCS70 uses the true sweep ages, so 16 → 26 is a longer gap than 5 → 10.
* **GRUs:** two of them, forward and backward, each read at the last record (or attention over records).
  Empty bins never enter a state, and no mask of whole bins or Δ is given.
* **Role:** it tests whether the fixed-clock grid costs or adds anything. So far it matches the image GRU
  (≤ 0.003 AUC on both cohorts).

### 3.4 Training, ensembles and the search

| setting | value (code) |
|---|---|
| optimiser | AdamW in the rerun (`training.optimizer: adamw`): decoupled weight decay on weights only, not on biases or the intercept |
| epochs | up to 200, early stopping on validation log loss with patience 20; the best epoch's weights are kept |
| batch / schedule | from the search: batch {128, 256, 512}, constant or cosine learning rate |
| augmentation | random cell masking {0, 0.1, 0.2}: an observed cell is dropped (value → fill, mask → 0, Δ recounted), training only |
| **ensemble (D56)** | every network fit is **K = 5 members**. Member *k* trains on all household folds of the training set but *k* and early-stops on *k*. P(case) and EG maps are the members' means. Each member is also scored alone (`members_mean`). So every training household is used, and the networks no longer learn from 80% while the benchmarks use 100% |
| **search (D60)** | Optuna TPE, seeded and sequential. Objective: mean log loss over 3 inner household folds; each inner fit trains on its fit part and early-stops on its validation part. GRUs: 40 trials (10 random first). CNN: 20 (8) |
| GRU search space | hidden {16, 32, 64} · layers {1, 2} · dropout 0–0.4 · weight decay 1e-6–1e-2 (log) · lr 1e-4–3e-3 (log) · batch · schedule · pooling {final, attention} · statics {head, steps} · cell mask |
| CNN search space | width {16, 32} · dropout · weight decay · lr · batch · schedule · cell mask (same ranges) |
| seeds | `network_seed(seed, name)`: a hash of the network's name, so a network's fits do not depend on its place in the list (D59). One seed per repeat drives both the household split and the networks |
| compute | CPU only, `torch.use_deterministic_algorithms(True)`, 1 thread per job. A cell recomputed in a fresh process gives bit-identical predictions |

### 3.5 Networks used before, not in the rerun

| model | what it was | decision | why it is not in the rerun |
|---|---|---|---|
| mean-pooled CNN | the same encoder, unweighted mean over every bin | D13, D23 | lost recency; attention pooling halved its HRS death gap (D57) |
| 15 kernel arms (`KernelNet`) | row × time kernel grid, 1 × k, k × 1, mixtures | D30 | all within 0.006 AUC of each other; kernel size does not matter |
| flat MLP (`flat`) | every cell's value and mask as one vector, 2 × 64 MLP | D53 | 0.003–0.021 AUC short of the image GRU: a network needs the data read along time |
| hazard CNN (analysis 02) | causal 4 × 5 CNN with a per-bin competing-risks head, on the simulation | D09, D13 | simulation track paused (D60) |
| Grad-CAM | class-activation maps for the CNN | D23 → dropped D58 | invalid for this head (one weight per feature map, half-row shift); failed randomisation |

---

## §4 The benchmarks

All are fitted in every cell on the same training and test rows as the networks
(`fit_benchmarks`). Everything tuned is tuned by log loss on the same 3 household-grouped inner folds.
Cells observed by fewer than 20 training people are dropped from the cell-level models. Benchmarks are
frozen since 2026-12-01.

| model | input | fit |
|---|---|---|
| `logistic_static` | statics only | logistic, sklearn defaults (L2, C = 1), not tuned |
| `logistic_summary` | per row: mean of observed bins, last observed value, share observed; + statics | ridge logistic, 10 strengths |
| `logistic_windows` | per row: mean over age windows (HRS 50–59, 60–69, 70+; BCS70 0–17, 17–35, 35–60; degree by 34: 0–5, 6–10, 11–16); + statics | ridge logistic — the "manual life-course" model |
| **`elastic_net_cells`** (comparator) | every cell + missing indicators; + statics | saga elastic net, 6 strengths × l1 ratio {0.2, 0.5, 0.8}, seeded |
| `boosting_cells` | every cell; + statics | sklearn HistGradientBoosting, untuned (kept for continuity) |
| `lightgbm_snapshot` | last observed value per row; + statics (one-time-point design, Yan 2026) | LightGBM, tuned |
| `lightgbm_summary` | the summary features | LightGBM, tuned |
| **`lightgbm_cells`** (comparator) | every cell (NaN where unobserved); + statics | LightGBM, tuned |
| `lightgbm_static` (extra) | statics only | LightGBM, tuned |
| `lightgbm_mask` (extra) | which cells are observed (0/1), no values; + statics | LightGBM, tuned |

Linear models mean-impute with a missing indicator per column, then standardise. **LightGBM:** a 2 × 2 × 2
grid (leaves {15, 63} × learning rate {0.03, 0.1} × min child {20, 100}). Fixed settings: subsample 0.8,
colsample 0.8, λ = 1, deterministic, row-wise. Early stopping after 50 rounds (up to 2,000 trees). The final
model is refitted on the whole training fold with the inner folds' mean best tree count.

**Comparators** (fixed for every task before any result, D60): `lightgbm_cells` and `elastic_net_cells`,
trees and linear on identical cells. Every other benchmark is reported next to them, never as the yardstick.

---

## §5 Attribution maps

* **Method:** Expected Gradients (EG) on P(case) only (D58). 2,000 explained test people per fold,
  200 training baselines, 32 path samples.
  * **Observed-cell references:** each cell's reference is drawn from baselines who observed that cell.
  * An ensemble's map is the mean of its members' maps (exact, since EG is linear in the output).
* **Maps per cell:** averaged over the people who observed it, for cases and controls, then case − control.
  Map cells with fewer than 11 observers in any repeat are suppressed.
* **Sanity controls** (D14, D58), per network:
  * **parameter control:** weights re-drawn, with the prevalence intercept kept;
  * **label control:** an ensemble refitted on shuffled labels, with splits stratified on those labels.
* **Pass rule** (D59, adopted before any result was read): a control passes if its **EG mass ratio**
  (control mass / trained mass) is **< 0.2 in every fold**. Similarity is reported but not used. A network
  × task pair that fails either control has its maps left unread.
* **When:** development repeat 0 (both controls on all 5 folds) and every lockbox seed. Never inside tuning.

---

## §6 Evaluation and the verdict

* **Recorded per fit** (one row per task × repeat × fold × model): AUC, AUPRC, log loss, Brier, ICI,
  calibration intercept and slope, F1 / precision / recall of the prevalence flag, the tuned hyperparameters
  and the trial log. Out-of-fold predictions stay in the blind directory.
* **Development intervals:** each (repeat, fold) gives one paired gap, network − comparator. The interval
  is the Nadeau–Bengio corrected resampled t, with variance `(1/k + n_test/n_train) · s²`, k = 50.
  Development verdicts are **descriptive**: these folds were used for choices.
* **Lockbox:** the frozen recipe (`--frozen-hash` must equal the development config hash, or
  `require_frozen` refuses) trains on every development person with 10 seeds and scores the lockbox once.
  * The gap is the mean over seeds of each seed's gap.
  * Intervals and p-values come from 2,000 household bootstrap draws, each shared by every seed and model.
* **Secondary networks** (attention CNN, records GRU): their p-values are Holm-adjusted across the two, per
  comparator and metric. The verdict reads the image GRU only.
* **Verdict rule** (written before any lockbox, `shared_rerun.verdict`), over tasks, image GRU − comparator
  AUC:
  * **win:** 95% interval above 0 on ≥ 2 tasks and below 0 on none;
  * **tie:** 90% interval within ±0.01 on more than half the tasks;
  * **inconclusive:** otherwise. D60 as written called this "loss"; it was relabelled on 2026-12-25, after both
    lockboxes were opened, with the rule unchanged. It means neither a win nor a tie, not that the GRU did worse.
  * An overall **win needs a win against both comparators**. Dementia (~33 lockbox cases) is reported but
    left out of every count.

---

## §7 Results so far (development, descriptive)

Image GRU AUC, and its gap to each comparator with the corrected-t 95% interval. Values come from the
reports in §9 (k = 50 per task).

| task | GRU AUC | − LightGBM cells | − elastic net cells |
|---|---|---|---|
| HRS diabetes | 0.747 | +0.007 [+0.001, +0.013] | +0.011 [+0.006, +0.016] |
| HRS heart | 0.646 | +0.010 [+0.004, +0.016] | +0.008 [+0.003, +0.013] |
| HRS cancer | 0.593 | +0.015 [+0.005, +0.025] | +0.014 [+0.007, +0.021] |
| HRS stroke | 0.660 | +0.021 [+0.010, +0.033] | +0.014 [+0.003, +0.025] |
| HRS dementia *(descriptive)* | 0.793 | +0.026 [−0.003, +0.054] | +0.026 [−0.002, +0.053] |
| HRS ADL | 0.784 | +0.003 [−0.001, +0.008] | +0.010 [+0.005, +0.014] |
| HRS death 6 y | 0.720 | +0.000 [−0.008, +0.008] | +0.001 [−0.005, +0.006] |
| HRS new depression | 0.803 | +0.006 [−0.004, +0.017] | −0.002 [−0.010, +0.005] |
| HRS new diabetes | 0.664 | +0.022 [−0.002, +0.046] | +0.016 [−0.003, +0.035] |
| BCS70 obese 46 | 0.927 | −0.000 [−0.003, +0.003] | +0.005 [+0.002, +0.007] |
| BCS70 diabetes 46 | 0.830 | +0.011 [−0.002, +0.024] | +0.010 [−0.004, +0.024] |
| BCS70 hypertension 46 | 0.688 | +0.009 [+0.001, +0.018] | −0.003 [−0.007, +0.001] |
| BCS70 new Malaise 51 | 0.798 | +0.015 [+0.002, +0.028] | +0.015 [+0.003, +0.027] |
| BCS70 disabled 51 | 0.738 | +0.007 [−0.000, +0.014] | +0.008 [+0.001, +0.014] |
| BCS70 degree 34 | 0.739 | +0.003 [−0.002, +0.008] | +0.002 [−0.000, +0.005] |
| BCS70 not working 51 | 0.859 | +0.007 [−0.003, +0.016] | +0.015 [+0.006, +0.024] |
| BCS70 benefits 51 | 0.841 | +0.002 [−0.006, +0.010] | +0.012 [+0.003, +0.021] |

* **Descriptive verdict:** a win against both comparators on both cohorts. No interval lies below 0.
* **Against every other benchmark:** the GRU is level with the best of them (HRS within −0.003 to +0.009;
  BCS70 −0.003 to +0.008). The summary and window logistic models are often the best. So the claim is about
  models on the same cells, not about every benchmark.
* **The secondary networks:** the records GRU is within 0.003 of the image GRU everywhere. The attention CNN
  trails on some HRS tasks (death −0.006, stroke −0.011, dementia −0.036).
* **Map controls failing the 0.2 rule** (maps left unread):
  * HRS: image GRU on new diabetes (label 0.28); CNN on cancer (0.55) and new depression (0.27); records
    GRU on cancer, new depression, dementia and new diabetes (0.23–0.41).
  * BCS70: image GRU on hypertension (0.23) and not working (0.30); records GRU on hypertension (0.30) and
    new Malaise (0.31).
  * Every parameter control passes.

---

## §8 Secondary analyses (D61)

Decided 2026-12-25/26; built 2026-12-26 (`06_rerun.py --stage secondary --part <part>`, `data_analysis_06_secondary`), not yet run. They replace D60's secondary list. Only the lockbox verdict (§6) is confirmatory;
everything here is exploratory.

**Sample and design.**
* **Full sample:** every person of a task, development and lockbox together. Both lockboxes have been scored with their
  frozen hashes, so nothing run now can change them.
* **Folds:** the same household-grouped, label-stratified 5 folds × 10 repeats (`shared_design`, with no lockbox parts).
* **Recipe:** frozen; each cell tunes on its own inner folds, as in the main run.
* **One sample per comparison:** each part refits its own reference arm on the full-sample folds, so its gaps are never
  set against the main run's 85% numbers.

**Models.** The image GRU against LightGBM cells and elastic net cells. The attention CNN is dropped; the records GRU
stays in the main run only. Other benchmarks are shown where a part already fits them, never as the yardstick.

**Order and repeats.** Statics runs first: its timings set how many repeats the costlier parts get
(`secondary.parts.<part>.repeats`; time order is on hold until then; likely 3 or 5 for time order, shared rows, the
learning curve and stability).

**Base fits reused (`--base-run`).** Statics keeps each cell's fits (the GRU ensemble and every model's test-fold
predictions) in its blind run directory, and a later part prepared with `--base-run` reuses them instead of tuning
and refitting the same models on the same rows with the same seeds:
* time order and shared rows: the original arm;
* disagreement and pathways: predictions and EG maps;
* life course: the three models' predictions;
* learning curve: the 100% share;
* stability: the GRU's hyperparameters.

On the fixture the results are bit-identical with and without it, except stability, which otherwise searches with
its own seed. Every part still runs alone.

| part | question | outcomes | design |
|---|---|---|---|
| 1. time order (D38, D47) | Does order or recency matter, and more for the GRU than for LightGBM? | all 17 | arms `history` (earlier waves shuffled, latest kept), `person` (all shuffled), `latest` (latest observation only); GRU retuned per arm, comparators refitted; headline: fold-paired GRU − LightGBM cells loss difference under the same arm |
| 2. disagreement (D34) | Where does the GRU do better or worse than each comparator? | all 17 | consensus concordance ranks people; the top-10% disagreements against each comparator described; BCS70 entry groups by first sweep age (birth / childhood / adult) and birth-static groups; tasks the GRU won are marked, never selected |
| 3. life course (D55) | Do gaps differ by accumulation level (0/1/2/3+ persistent risk factors) or by events in sensitive windows? | HRS all; BCS70 degree by 34 only | O − E, AUC within group, fold-paired gaps, contrasts; Holm over the contrasts within each outcome (per network, comparator, metric); degree by 34 has its own rules, the BCS70 adult outcomes none yet |
| 4. learning curve (D32) | Would the GRU pull ahead with more data? | all 17 | shares 10, 20, 35, 50, 70, 100% (a share with too few households of the rarer class to tune is skipped, NaN); inverse power law AUC(n) = a − b·n^(−c) per fold, also log loss, on the finite shares; asymptote *a* and the GRU − comparator gap at twice the largest n (`at_twice_n_gap`), corrected t; no crossing n, no projection further |
| 5. map stability (D31) | Are the GRU's EG maps stable over seeds, folds, row shuffles? | all 17 | read only where the GRU passes both D59 controls |
| 6. pathways (D35) | Do cases' maps form stable clusters? | all 17 | the GRU's row-level EG; kept only if stable over seeds, bootstraps, folds; same control rule |
| 7. two cohorts | Is the sequence worth more early or late in life? | diabetes, depression / Malaise, ADL / disability | compare the GRU's gaps, time-order losses, static share, asymptotes (not raw AUC); an arm in each cohort on the six rows both share (BMI, smoking, depressive symptoms / Malaise, paid work, partner, home ownership), on the paired outcomes only |
| 8. statics | How much do fixed traits carry, and does sex change how the image is read? | all 17 | EG over statics, EG vs TreeSHAP / elastic-net ranks, D59 controls on repeat 0, sex flip, permutation importance (below) |

**Part 8, in detail.**
* **EG over the statics.**
  * Each static's reference comes from the sampled baseline and moves along the path with the cells; missing
    indicators move with their static.
  * Cells and statics then share one total, which gives a signed per-person attribution for female and an
    image-versus-static share (Σ|EG|).
  * The mask and Δ planes still do not move, so the total is the part attributed to values.
  * LightGBM is decomposed with TreeSHAP, the elastic net exactly; every model's observed-cell maps are kept with the
    same per-repeat floor.
* **EG against TreeSHAP and the elastic net.** Spearman of the GRU's and each comparator's ranks, on the population maps
  and per cell-run (mean, corrected t): cells (|attribution|, top-10% Jaccard, row and column profiles; signed),
  rows, statics and rows + statics together, absolute and signed. Over observed cells only: EG gives an unobserved cell
  no mass, while TreeSHAP and missing indicators credit missingness, so the static share is value-only for the GRU but
  value plus missingness for the comparators.
* **D59 controls.** On every fold of repeat 0, the weight-redrawn and the label-shuffled GRU, explained by the same
  joint EG: mass ratio and similarity for cells, statics and both; maps are read only if the mass ratio is below 0.2
  in every fold.
* **Map figure.**
  * The statics form a band below the image rows. Each static is one cell spanning every bin, on the same colour
    scale, with its value printed in it; repeating it per bin would show K times its mass.
  * A margin column gives each image row's total over bins, so a static is compared with a whole row.
* **Sex flip.**
  * Female set to the other value. Reported: the mean, SD and quantiles of each person's change in log-odds; the spread
    is the interaction.
  * The elastic net, whose flip is the same constant for everyone, is the reference.
  * People whose sex is missing are left out: their flip would be 0 by construction.
  * Reported by the search's `statics: head / steps` choice: only `steps` lets sex change how the sequence is read.
* **Permutation importance.**
  * The AUC and log-loss loss per static, 20 shuffles per fold, fold-paired.
  * Also shuffled as groups: socioeconomic background, and race/ethnicity.
  * Also each image row shuffled whole across people, for a static-versus-image importance independent of EG.

**Dropped:** format (flat MLP) and status ages (2026-12-26); inputs, stacking, kernels, scaling.

**Still open:** what the paper claims (STATE question 12). Licences for EuroHPC (Q1, Q23) before any data moves.

---

## §9 Verification (2026-12-23)

What was checked, and against what:

* **Code against decisions:**
  * Network classes, `BinPool`, the encoder's dilations and receptive-field check, `fit_classifier`
    (AdamW split, cosine, cell masking, prevalence bias), `search` (TPE, startup trials, inner folds), the
    benchmark list and LightGBM grid all match D24, D29, D53, D56–D60.
  * `shared_design` (20 stratified household parts, 3 of them for the lockbox = 15%, hash guard) and
    `shared_rerun` (corrected t, shared bootstrap, Holm, verdict, dementia excluded) match D60.
  * The `rerun` profiles of both cohorts carry the search spaces and the CNN trim listed above.
* **Reports against the STATE ledger:**
  * `06_rerun_hrs_development_20261218_215739` (hash `e7736fa3…`, git `9d43221`, clean tree, 450 cells,
    19 hosts, 4,746 CPU-h, torch 2.14.1+cpu, 1 thread).
  * `06_rerun_bcs70_development_20261221_075519` (hash `20b20c60…`, git `9d43221`, clean, 400 cells,
    17 hosts, 1,364 CPU-h).
  * Every mean AUC, gap interval, verdict list and map-control failure in ledger rows 175–180 matches the
    reports, except the rounding notes below.
* **Rounding slips in the ledger** (≤ 0.001, values just under a half at the 4th decimal, rounded up):
  * row 175: HRS heart CNN 0.6425 → 0.642 (ledger 0.643); death elastic net 0.7195 → 0.719 (0.720);
    stroke GRU 0.6605 → 0.660 (0.661);
  * row 178: BCS70 obese LightGBM cells 0.9275 → 0.927 (0.928); disabled LightGBM cells 0.731 (0.732),
    elastic net 0.730 (0.731).
  * row 176 (and STATE's text): HRS new depression, GRU − elastic net −0.0025 → −0.002 (ledger −0.003).
  * None changes a reading.
* **"Best other benchmark" is defined two ways:**
  * HRS row 175's column leaves out the two comparators (death: LightGBM summary 0.717, though LightGBM
    cells has 0.720);
  * BCS70 row 178's column includes them (obese, not working, benefits: LightGBM cells).
  * Row 176's text includes them. Worth making one rule before the paper's tables.
* **Lockboxes (updated 2026-12-26):** both reports are on disk, checked by metadata only. Their results are not read
  into this file:
  * `06_rerun_bcs70_lockbox_20261222_203746`: frozen hash `20b20c60…`, git `9d43221`, 80 cells.
  * `06_rerun_hrs_lockbox_20261224_051117`: frozen hash `e7736fa3…`, git `9d43221`, clean tree.
