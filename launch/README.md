# Running the D60 rerun on a Slurm cluster

The launcher runs one **stage** (development, lockbox, or a secondary part) of one **cohort** (HRS or BCS70) of the D60 rerun. The work is split into cells: one cell is one task × repeat × fold for development, or one task × seed for the lockbox. Cells are computed on a Slurm cluster, and one aggregate report is written once every cell is done. It is adapted from the `aleatoric_luck` launcher: the same login-node checks, the same Slurm journal, the same shared counter for handing out cells and the same rules for resuming.

- [Before you start](#before-you-start)
- [The order of runs](#the-order-of-runs)
- [Following a run](#following-a-run)
- [Resuming a run](#resuming-a-run)
- [How a run executes](#how-a-run-executes)
- [Options](#options)

## Before you start

You need:

- **A checkout on the cluster with every change committed.** A run records its commit, and every job refuses to work if the checkout has changed or has uncommitted files. Do not edit or switch branches in it while a run is going.
- **The data in `pseudo_image_data/`, beside the checkout** (`<parent>/pseudo_image_data/` next to `<parent>/<repo>/`), laid out as `data/` is locally:
  - `hrs/randhrs1992_2022v2_STATA/randhrs1992_2022v2.dta`;
  - `bcs70/UKDA-<SN>-stata/...`, every BCS70 download that `05_bcs70_cnn.py schema` lists, including SN 8547 (the age-46 medication file).

  `PSEUDO_IMAGE_DATA=/path` overrides that location. The folder must be on shared storage that the compute nodes see. Run directories are created inside it (`analysis/rerun/`), because they hold per-person datasets and predictions. **The licence check (D60 G1) comes before any data moves.**
- **A Slurm project account** (BMRC: e.g. `mills.prj`).
- **On BMRC, the Python module.** `launch/profiles/bmrc.sh` loads `Python/3.11.3-GCCcore-12.3.0` (BMRC has no 3.12; checked 2026-12-15, and the one `aleatoric_luck` uses). `requirements.txt` pins numpy 2.4.6 and scipy 1.17.1 for it, the newest with 3.11 wheels.

## The order of runs

Run every command from the repository root on the login node (`cluster1.bmrc.ox.ac.uk`). Add `--dry-run` first: it prints the settings without reading data, installing anything or submitting.

**1. A timing run.** This computes a few real cells, writes no report, and tells you the time and memory of a cell:

```bash
bash run.sh slurm --profile bmrc --account YOUR_ACCOUNT --cohort hrs --tasks diabe \
  --nodes 1 --time 1-00:00:00 --max-cells 6
```

A timing run asks for only as many workers as it has cells (here 6 cores). Cells with maps go first, so these 6 are the task's 5 repeat-0 cells (with Expected Gradients maps and the label-shuffle control) and one later-repeat cell (fit and score only). Read the seconds of each cell in `RUN_DIR/logs/work-JOBID.out` (the logs are in the run directory, not the checkout) and the job's memory (`sacct -j JOBID -o MaxRSS`). Then size `--nodes`, `--time` and `--memory` for the full run.

**2. Development, one cohort at a time:**

```bash
bash run.sh slurm --profile bmrc --account YOUR_ACCOUNT --cohort hrs --nodes 4 --time 7-00:00:00
bash run.sh slurm --profile bmrc --account YOUR_ACCOUNT --cohort bcs70 --nodes 2 --time 7-00:00:00
```

When a run's last cell is done, the same job writes the report: `output/reports/blind/06_rerun_<cohort>_development_<stamp>.json` and its `_rows.csv` in the checkout. It also writes `finalized.json` in the run directory. The bootstrap log and the prepare report print the run's **config hash**.

**3. Write down the recipe and the comparators** from the development reports (D60) before the lockbox is opened.

**4. The lockbox**, once per cohort, with that cohort's development hash:

```bash
bash run.sh slurm --profile bmrc --account YOUR_ACCOUNT --cohort hrs --stage lockbox \
  --frozen-hash HASH --nodes 1 --time 3-00:00:00
```

The launcher refuses any hash that is not the hash of a finalized development run of that cohort and profile. The compute job checks the hash again against the config it actually loads. Afterwards, `python src/data_analysis/06_rerun.py verdict --report <hrs lockbox report> <bcs70 lockbox report>` gives D60's win / tie / inconclusive over all tasks.

**5. The secondary analyses (D61)**, after both lockboxes, one part at a time, with the cohort's development hash. `statics` comes first:

```bash
bash run.sh slurm --profile bmrc --account YOUR_ACCOUNT --cohort hrs --stage secondary --part statics \
  --frozen-hash HASH --nodes 1 --time 3-00:00:00
```

Statics saves each cell's base fits in its run directory: the GRU ensemble (`cells/<task>/secondary_r<repeat>_f<fold>_rnn.pt`), and every model's test-fold predictions in the cell's arrays. Once statics is finalized, each later part can reuse those fits with `--base-run`. It then does not tune or refit the GRU, LightGBM cells or the elastic net where it would fit them on the same rows with the same seeds:

```bash
bash run.sh slurm --profile bmrc --account YOUR_ACCOUNT --cohort hrs --stage secondary --part time_order \
  --frozen-hash HASH --base-run <statics run directory> --nodes 1 --time 3-00:00:00
```

What each part reuses:
- time order and shared rows: the original arm;
- disagreement and pathways: the predictions and the GRU's EG maps, drawn from the saved ensemble;
- life course: the three models' predictions;
- the learning curve: its 100% share;
- stability: the GRU's hyperparameters.

On the fixture, every part except stability gives bit-identical results with and without `--base-run`. Stability then fits at statics' hyperparameters rather than its own search, so its results can differ.

`--base-run` is optional; every part also runs alone. The launcher refuses `--base-run` with `--part statics`, with `--resume`, and for a statics run that is not finalized or came from another cohort or recipe. `prepare` also checks the data file, the folds and that the statics run has every repeat and task the part needs. Each cell checks its base cell's config hash, seed, thread count and test rows.

Parts: `statics`, `time_order`, `shared_rows`, `disagreement`, `life_course`, `learning_curve`, `stability`, `pathways`. Every person of a task enters 5 folds × 10 repeats (no lockbox), or fewer where a part sets `repeats`. The launcher takes the frozen recipe from the finalized development run with that hash: its `config.json`, keeping only the image GRU. Each part's own settings come from the current config's `secondary` block. A timing run (`--max-cells`) works as for development. Afterwards:
- `python src/data_analysis/06_rerun.py figures --report <secondary reports>` draws the figures;
- `python src/data_analysis/06_rerun.py cohorts --report <both cohorts' time_order, shared_rows, learning_curve and statics reports>` tabulates the same outcome in both cohorts.

Reports are aggregate (D22); they and the `_rows.csv` are what you bring back. **The run directories never leave the cluster.**

## Following a run

The launcher prints the run directory, `<data>/analysis/rerun/<cohort>_<profile>_<stage>-<ID>/`, and the bootstrap job's ID. `squeue -u "$USER"` lists the run's jobs.

| Log | Written by |
|---|---|
| `RUN_DIR/logs/bootstrap-JOBID.out` / `.err` | Building the environment, `prepare` (datasets, plan, config hash) and submitting the workers |
| `RUN_DIR/logs/work-JOBID.out` / `.err` | The workers (a line as each stage of a cell ends: benchmarks, each search trial with its inner fits' best epochs, each network's search and fit, its maps; then `cell N done` with the cell's seconds), then `status` and `finalize` |

Progress: `python src/data_analysis/06_rerun.py status --run-dir RUN` reports the cells done and the failures logged.

A cell that fails is logged in `attempt-JOBID/failures-rNNNNN.jsonl` with where it failed (file, line, function), never the error's message: that could carry a person's values. The other workers go on. `finalize` publishes nothing until every cell is done.

| File in the run directory | Contents |
|---|---|
| `launch.json` | The launch request and the source commit |
| `bootstrap-journal.json` | Every job the run submitted |
| `allocation.json` | The worker allocation's sbatch arguments (a resume reuses them) |
| `plan.json`, `config.json` | The cells and the frozen config with its hash (`06_rerun.py prepare`) |
| `datasets/`, `cells/` | Per-person datasets, and per cell its metrics (JSON) and predictions and map totals (npz). Blind |
| `attempt-JOBID/` | Each allocation's cell order, claim counter and failure logs |
| `finalized.json` | Written once the report is written: the run is complete |

## Resuming a run

If an allocation ended before every cell was done (its time limit, a failed cell, a node failure), resume from the same clean checkout:

```bash
bash run.sh slurm --profile bmrc --account YOUR_ACCOUNT --resume /absolute/run/directory
```

This submits another allocation with the same resources. It computes only the cells that are not done, then finalizes. It refuses while an earlier allocation of the run is still queued or running, and it refuses a finalized run. If the launcher lost Slurm's reply to the bootstrap submission, recover the job ID rather than submitting again:

```bash
python launch/experiment.py recover-bootstrap --request /absolute/run/directory/launch.json
```

## How a run executes

1. **On the login node**, with the standard library only, the launcher:
   - checks the arguments and that the checkout is clean;
   - downloads the dependency wheels where the compute nodes cannot reach PyPI (BMRC);
   - writes `launch.json` and submits the bootstrap job.
2. **The bootstrap job** (one CPU, 32 GB, 4 h by default):
   - loads the profile's Python module;
   - builds or reuses the shared environment, `pseudo-image-envs/deps-<key>/` beside the checkout (from `requirements.txt` only; the project's code always comes from the run's checkout);
   - runs `06_rerun.py prepare`;
   - submits one worker allocation.
3. **The worker allocation** runs one worker per physical core, as many per node as `--memory` allows, each with one thread for every fit (`PSEUDO_IMAGE_THREADS=1`; the config hash records it). Workers take cells from a counter shared across nodes, under a POSIX record lock, largest training sets first. Each cell's files are written atomically, and the cell's JSON last, so a cell is either done or not.
4. **After the workers**, the same job runs `status`, then `finalize`.

## Options

| Option | Meaning | Default |
|---|---|---|
| `--profile NAME` | Site defaults from `launch/profiles/NAME.sh` (`bmrc`; copy `example.sh` for another site) | none; then give `--partition` and `--time` |
| `--account ACCOUNT` | Slurm project account | required, also to resume |
| `--cohort hrs\|bcs70` | The cohort | required for a new run |
| `--stage development\|lockbox` | The stage | `development` |
| `--frozen-hash HASH` | Lockbox only: the finalized development run's config hash | |
| `--analysis-profile NAME` | The 04 / 05 config profile | `rerun` |
| `--tasks NAME ...` | A subset of the profile's tasks (HRS conditions or BCS70 tasks) | all |
| `--max-cells N` | A timing run: N cells, no report | |
| `--rand-file`, `--data-root` | HRS file / BCS70 folder, if not the data folder's defaults | |
| `--nodes N` | Nodes of the worker allocation | required for a new run |
| `--memory SIZE` | Memory per worker | `4G` |
| `--time TIME` | Worker allocation time limit | the profile's maximum |
| `--partition`, `--qos`, `--constraint` | Override the profile (`--constraint none` sends none) | profile |
| `--plan-memory`, `--plan-time` | The bootstrap job's memory and time | `32G`, `04:00:00` |
| `--dry-run` | Print the settings only | |
| `--update` | Fast-forward the checked-out branch from `origin` first | |
