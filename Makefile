.PHONY: all bcs70-fixture bcs70-smoke bcs70-schema bcs70-counts bcs70-run bcs70-comparisons bcs70-childhood bcs70-childhood-rows bcs70-format bcs70-images dgp test diagnostics cnn-smoke cnn-probe cnn-ablation cnn-architecture oracle hrs-fixture hrs-schema hrs-counts hrs-run hrs-images hrs-kernels hrs-stability hrs-learning-curve hrs-scaling hrs-subgroups hrs-pathways hrs-pathways-no-bmi hrs-outcomes hrs-outcomes-stability hrs-outcomes-learning-curve hrs-outcomes-scaling hrs-outcomes-subgroups hrs-outcomes-pathways hrs-b hrs-comparisons hrs-ages hrs-bmi-trajectory hrs-ses-order hrs-bmi-changers hrs-row-trajectory hrs-canvas-test hrs-canvas-no-bmi hrs-canvas-time-order hrs-format hrs-prediction-counts hrs-prediction-test clean hrs-new-outcomes-counts hrs-new-diabetes-counts hrs-new-outcomes hrs-new-outcomes-dementia-82 hrs-patterns bcs70-patterns hrs-pooling bcs70-pooling hrs-eg-check bcs70-records rerun-smoke rerun-hrs-prepare rerun-bcs70-prepare rerun-hrs-finalize rerun-bcs70-finalize rerun-hrs-lockbox-prepare rerun-bcs70-lockbox-prepare

PYTHON ?= python

all: dgp

## The reviewed first deliverable: DGP unit tests plus the six diagnostic reports.
dgp: test diagnostics

test:
	$(PYTHON) -m pytest

diagnostics:
	$(PYTHON) src/data_analysis/01_dgp_diagnostics.py

## Analysis 02. The smoke profile proves the plumbing; the study profile is not run
## by make -- size it with cnn-probe and run it through the .sh driver.
cnn-smoke:
	PROFILE=smoke PYTHON=$(PYTHON) src/utils/data_analysis_02_pseudo_image_cnn_job.sh local

cnn-probe:
	PROFILE=study PYTHON=$(PYTHON) src/utils/data_analysis_02_pseudo_image_cnn_job.sh probe

## Development comparison: the CNN with and without the midstream channels.
cnn-ablation:
	PROFILE=midstream_ablation PYTHON=$(PYTHON) src/utils/data_analysis_02_pseudo_image_cnn_job.sh local

## Development comparison: which CNN architecture the study uses (D13). Fold 0 only.
cnn-architecture:
	for i in 0 1 2 3 20 21 22 23; do $(PYTHON) src/utils/data_analysis_02_pseudo_image_cnn_job.py local --profile architecture_dev --shard $$i; done
	$(PYTHON) src/utils/data_analysis_02_pseudo_image_cnn_job.py merge --profile architecture_dev

## Analysis 03: the bounds a correctly specified model sets (prediction and attribution).
oracle:
	$(PYTHON) src/data_analysis/03_oracle_checks.py

## BCS70 (D49: blind). The fixture is synthetic, written from the codebooks; the smoke run
## uses it. schema, counts and run read the real files: for the user to run, in that order,
## each writing one aggregate report under output/reports/blind/ (D22).
bcs70-fixture:
	$(PYTHON) tests/fixtures/bcs70_fixture.py

bcs70-smoke: bcs70-fixture
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py run --profile smoke --data-root tests/fixtures/bcs70_fixture

bcs70-schema:
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py schema

bcs70-counts:
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py counts

bcs70-run:
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py run

bcs70-comparisons:
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py comparisons

bcs70-childhood:
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py comparisons --profile childhood

bcs70-childhood-rows:
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py comparisons --profile childhood_rows

bcs70-format:
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py comparisons --profile format

## D57: analysis 04's pooling arms on BCS70's comparison tasks.
bcs70-pooling:
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py run --profile pooling

## All eight tasks with D56 ensembles and the records GRU beside the CNN and RNN
bcs70-records:
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py run --profile records

## D55: life patterns and predictability, degree by 34 (~20 min). Draw: 05_bcs70_cnn.py figures --report <the report>
bcs70-patterns:
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py patterns --profile patterns

bcs70-images:  # aggregate means only (D22, D28); then draw: 05_bcs70_cnn.py figures --report <the new report>
	$(PYTHON) src/data_analysis/05_bcs70_cnn.py images

## HRS (D07: blind). The fixture is synthetic, written from the codebook; the real
## ingest (shared_hrs_ingest.ingest_rand) is run by a human and has no target.
hrs-fixture:
	$(PYTHON) tests/fixtures/rand_hrs_fixture.py

## HRS is blind (D07, D22): these are for the user to run. Each writes one aggregate
## report under output/reports/blind/; send that file, nothing else.
hrs-schema:
	$(PYTHON) src/data_creation/01_hrs_schema_report.py

hrs-counts:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py counts

hrs-run:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run

## D30: the kernel-size experiment on diabetes (15 CNN arms, ~5 h on the Apple GPU).
hrs-kernels:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --profile kernels

## D31: map stability and faithfulness on diabetes (4 networks + LightGBM SHAP, ~3 h).
hrs-stability:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py stability --profile stability

## D32: learning curve, diabetes and 10-y death (CNN, RNN, 4 benchmarks at 10-100% of training data, ~5 h).
hrs-learning-curve:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py learning-curve --profile learning_curve

## D33: per-age vs per-variable image scaling, CNN and RNN, diabetes and death.
hrs-scaling:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --profile scaling

## D57: CNN pooling over bins (mean, masked mean, age term, attention) against the records GRU.
hrs-pooling:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --profile pooling

## D58: EG randomisation checks on 6-year death: records GRU, attention CNN, RNN; label control in every fold.
hrs-eg-check:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --profile eg_check

## D34: who is predictable, and subgroups where the CNN/RNN differ from LightGBM; diabetes (~1 h).
hrs-subgroups:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py subgroups --profile subgroups

## D35: do cases' individual EG maps fall into pathways that recur across seeds and folds? diabetes (~1.5-2 h).
hrs-pathways:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py pathways --profile pathways

## D36: D35 with the BMI row left out, so the smaller rows can separate; diabetes (~40 min).
hrs-pathways-no-bmi:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py pathways --profile pathways_no_bmi

hrs-images:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py images

## D31-D35 extended from diabetes (and death) to the other outcomes (cancer added, hypertension dropped, 2026-11-09;
## new depression added 2026-11-13, D48); same profiles, folds
## and seeds, outcomes overridden on the command line. `make -k hrs-outcomes` runs all five and
## keeps going past a failure; each writes its own report. Times scaled from the diabetes runs.
## The stability profile's networks include mix_stacked and k1x5, so it also re-checks D30 per outcome.
hrs-outcomes: hrs-outcomes-stability hrs-outcomes-learning-curve hrs-outcomes-scaling hrs-outcomes-subgroups hrs-outcomes-pathways

hrs-outcomes-stability:  # ~10 h
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py stability --profile stability --conditions hearte cancre death depression

hrs-outcomes-learning-curve:  # ~5 h
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py learning-curve --profile learning_curve --conditions hearte cancre

hrs-outcomes-scaling:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --profile scaling --conditions hearte cancre

hrs-outcomes-subgroups:  # ~4 h
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py subgroups --profile subgroups --conditions hearte cancre death depression

hrs-outcomes-pathways:  # ~6 h
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py pathways --profile pathways --conditions hearte cancre death depression

## Step B (STATE question 19). `make -k hrs-b` runs all three; each command writes its own report(s).
hrs-b: hrs-comparisons hrs-ages hrs-bmi-trajectory

## D38-D40: time-order shuffles, image only vs statics only, and stacking, against the original
## fits on the run's folds; the five default outcomes (~2.5 h each, ~12 h in all). Time order:
## person and history shuffles (D47; v1 reports: fixed and person).
hrs-comparisons:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py comparisons

## D37: the main run (every benchmark, CNN, RNN, maps) at three more ages of the status
## interview: bin 9 is 66-68, 11 is 70-72, 15 is 78-80; one report per age (~4-5 h each).
hrs-ages:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --status-bin 9
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --status-bin 11
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --status-bin 15

## D41: the BMI row removed, kept at one wave, flattened to its level, or shuffled; networks and
## LightGBM refitted against the original fits; diabetes (~2.5 h; hypertension dropped 2026-11-09).
hrs-bmi-trajectory:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py comparisons --profile bmi_trajectory

## D42-D43: socioeconomic rows removed / at the person mean / shuffled together, fitted on people with a
## socioeconomic shock only (wealth or income fall, Medicaid, poverty, home loss); the five default outcomes (under ~11 h).
hrs-ses-order:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py comparisons --profile ses_order

## D44: the D41 BMI arms fitted on people whose BMI rose or fell by 3+ kg/m2 only; diabetes
## (under ~2.5 h; hypertension dropped 2026-11-09).
hrs-bmi-changers:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py comparisons --profile bmi_changers

## D41's arms on the other outcomes' top rows: depressive symptoms (heart and new depression),
## vigorous activity and smoking (death); one report each (~2-3 h each, ~10 h in all).
hrs-row-trajectory:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py comparisons --profile row_trajectory_heart
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py comparisons --profile row_trajectory_death_activity
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py comparisons --profile row_trajectory_death_smoking
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py comparisons --profile row_trajectory_depression

## A test of the canvas design (D46, tested, not adopted): diabetes on one age grid from 50 for everyone,
## labelled at the last interview, with the gray-pattern benchmark and AUC by age band.
hrs-canvas-test:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --profile canvas_test

## A canvas test of the image itself (D47): diabetes without BMI. (The latest-value-only
## profiles were never run and were dropped, D60.)
hrs-canvas-no-bmi:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --profile canvas_no_bmi

## D38's time shuffles on the canvas (D47): the whole history, and the earlier waves only.
hrs-canvas-time-order:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py comparisons --profile canvas_time_order

hrs-format:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py comparisons --profile format

## The prediction test run on v1 (2026-11-13) that became D48, the v2 defaults: death within 6 years
## (full follow-up) and new depression at the next wave, the interview at 74-76 in the image.
RAND_V1 = data/hrs/randhrs1992_2022v1_STATA/randhrs1992_2022v1.dta
hrs-prediction-counts:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py counts --profile prediction_test --rand-file $(RAND_V1)

hrs-prediction-test:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --profile prediction_test --rand-file $(RAND_V1)
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py comparisons --profile prediction_test --rand-file $(RAND_V1)

## New outcomes (2026-12-01): cancer, stroke, dementia, any ADL difficulty at ages 74-76; CNN, RNN,
## logistic_static/summary, lightgbm_snapshot/cells. Counts first (minutes), then the run.
hrs-new-outcomes-counts:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py counts --profile new_outcomes

## New diabetes within 3 waves (D60): counts first; the task joins the rerun only if they allow.
hrs-new-diabetes-counts:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py counts --profile new_diabetes

hrs-new-outcomes:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --profile new_outcomes

## Dementia at ages 82-84 (bin 17), the CNN with one more dilation to see all 16 bins (D13).
hrs-new-outcomes-dementia-82:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py run --profile new_outcomes_dementia_82

## D55: life patterns and predictability, death within 6 years at 74-76 (~45 min). Draw: 04_hrs_chronic_cnn.py figures --report <the report>
hrs-patterns:
	$(PYTHON) src/data_analysis/04_hrs_chronic_cnn.py patterns --profile patterns

clean:
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache

## D60 rerun (06_rerun.py): prepare writes the datasets and plan under the blind data folder; the cells are the
## cluster's work (one process per cell, or --all on one machine); finalize writes the report. The lockbox needs
## the development run's config hash: make rerun-hrs-lockbox-prepare FROZEN=<hash>.
rerun-smoke:
	rm -rf tmp/rerun_smoke
	$(PYTHON) src/data_analysis/06_rerun.py prepare --profile smoke --rand-file tests/fixtures/randhrs_fixture.dta --tasks death --run-dir tmp/rerun_smoke --report-dir tmp/rerun_smoke/reports
	$(PYTHON) src/data_analysis/06_rerun.py cell --run-dir tmp/rerun_smoke --all
	$(PYTHON) src/data_analysis/06_rerun.py finalize --run-dir tmp/rerun_smoke --report-dir tmp/rerun_smoke/reports

rerun-hrs-prepare:
	$(PYTHON) src/data_analysis/06_rerun.py prepare --cohort hrs --profile rerun

rerun-bcs70-prepare:
	$(PYTHON) src/data_analysis/06_rerun.py prepare --cohort bcs70 --profile rerun

rerun-hrs-finalize:
	$(PYTHON) src/data_analysis/06_rerun.py finalize --cohort hrs --profile rerun

rerun-bcs70-finalize:
	$(PYTHON) src/data_analysis/06_rerun.py finalize --cohort bcs70 --profile rerun

rerun-hrs-lockbox-prepare:
	$(PYTHON) src/data_analysis/06_rerun.py prepare --cohort hrs --profile rerun --stage lockbox --frozen-hash $(FROZEN)

rerun-bcs70-lockbox-prepare:
	$(PYTHON) src/data_analysis/06_rerun.py prepare --cohort bcs70 --profile rerun --stage lockbox --frozen-hash $(FROZEN)
