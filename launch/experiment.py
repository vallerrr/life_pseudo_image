"""Single-command launch of one D60 rerun stage (one cohort) on a Slurm cluster.

Adapted from the aleatoric_luck launcher. The login node uses the standard library only: it checks the arguments,
the checkout and the run directory, writes ``launch.json`` and submits the bootstrap job. The bootstrap job builds
(or reuses) the shared dependency environment, runs ``06_rerun.py prepare`` on the blind data and submits one worker
allocation; its workers claim cells from a shared counter (``06_rerun.py work``), and the allocation finalizes the
report once every cell is done. Numerical code runs in the shared environment and imports this checkout's ``src``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
RERUN = ROOT / "src/data_analysis/06_rerun.py"
REQUIREMENTS = ROOT / "requirements.txt"
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "PSEUDO_IMAGE_THREADS")
STAGES = ("development", "lockbox", "secondary")
PARTS = ("statics", "time_order", "shared_rows", "disagreement", "life_course", "learning_curve", "stability",
         "pathways")  # D61, statics first; as data_analysis_06_secondary.PARTS
COHORTS = ("hrs", "bcs70")


def command(args, *, capture=False, cwd=ROOT, env=None):
    return subprocess.run([str(a) for a in args], check=True, cwd=cwd, env=env, text=True, capture_output=capture)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def data_dir():
    """The data folder the analysis code will use (``shared_paths``: stdlib only, safe on the login node)."""
    sys.path.insert(0, str(SRC))
    from utils.shared_paths import DATA_DIR
    return Path(DATA_DIR)


def parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("target", choices=("slurm", "bootstrap", "execute", "check-source", "recover-bootstrap"))
    p.add_argument("--profile", help="Site defaults loaded by run.sh from launch/profiles/NAME.sh")
    p.add_argument("--cohort", choices=COHORTS)
    p.add_argument("--stage", choices=STAGES, default="development")
    p.add_argument("--analysis-profile", default="rerun", help="The analysis config profile (04/05); default rerun")
    p.add_argument("--tasks", nargs="+", help="A subset of the profile's tasks / conditions")
    p.add_argument("--frozen-hash", help="Lockbox and secondary: the finalized development run's config hash")
    p.add_argument("--part", choices=PARTS, help="Secondary (D61): the part to run")
    p.add_argument("--base-run", help="Secondary parts after statics (D61): the finalized statics run directory "
                                      "whose base fits this part reuses")
    p.add_argument("--max-cells", type=positive, help="A timing run: compute this many cells and do not finalize")
    p.add_argument("--rand-file", help="HRS: the RAND file, if not the data folder's default")
    p.add_argument("--data-root", help="BCS70: the folder of UKDA downloads, if not the data folder's default")
    p.add_argument("--dry-run", action="store_true", help="Print the settings; no data reads, installation or submission")
    p.add_argument("--resume", help="Resume the run in this run directory")
    p.add_argument("--account", help="Slurm project account; required, also when resuming")
    p.add_argument("--qos")
    p.add_argument("--constraint")
    p.add_argument("--partition")
    p.add_argument("--time", dest="time_limit")
    p.add_argument("--nodes", type=positive, help="Nodes of the worker allocation")
    p.add_argument("--memory", help="Memory of each worker; default 4G")
    p.add_argument("--plan-memory", help="Memory of the bootstrap job (it builds the datasets); default 32G")
    p.add_argument("--plan-time", help="Time limit of the bootstrap job; default 04:00:00")
    p.add_argument("--request", help=argparse.SUPPRESS)
    return p


def wall_seconds(value):
    """A positive Slurm duration in minutes or day/hour clock form, in seconds."""
    if not re.fullmatch(r"(?:\d+-)?\d+(?::\d{1,2}){0,2}", value):
        raise ValueError("Time must be a finite Slurm duration")
    day, clock = value.split("-", 1) if "-" in value else (None, value)
    fields = [int(part) for part in clock.split(":")]
    if any(part >= 60 for part in fields[1:]):
        raise ValueError("invalid Slurm clock fields")
    if day is not None:
        fields += [0] * (3 - len(fields))
        seconds = int(day) * 86400 + fields[0] * 3600 + fields[1] * 60 + fields[2]
    elif len(fields) == 1:
        seconds = fields[0] * 60
    elif len(fields) == 2:
        seconds = fields[0] * 60 + fields[1]
    else:
        seconds = fields[0] * 3600 + fields[1] * 60 + fields[2]
    if seconds <= 0:
        raise ValueError("Job time must be positive")
    return seconds


def development_hashes(base, cohort, profile):
    """Config hashes of this cohort's finalized development runs: the only recipes a lockbox may open with."""
    return set(development_runs(base, cohort, profile))


def development_runs(base, cohort, profile):
    """Config hash -> run directory of this cohort's finalized development runs (D61: the secondary stage reads the
    frozen recipe from that directory's config.json)."""
    return {json.loads(path.read_text())["config_hash"]: path.parent
            for path in Path(base).glob(f"{cohort}_{profile}_development-*/finalized.json")}


def launch_spec(args):
    if not args.account or not args.account.strip():
        raise ValueError("Slurm requires an explicit --account (also when resuming); no default account is used")
    if args.resume:
        if args.base_run:
            raise ValueError("--resume reuses the run's own plan, --base-run included; --base-run starts a new run")
        if any((args.cohort, args.tasks, args.frozen_hash, args.part, args.max_cells, args.nodes, args.partition, args.time_limit,
                args.memory, args.plan_memory, args.plan_time, args.constraint, args.rand_file, args.data_root)):
            raise ValueError("--resume reuses the run's frozen design and resources; give only --profile and --account")
        return None
    if not args.cohort:
        raise ValueError("New runs require --cohort hrs or bcs70")
    if args.nodes is None:
        raise ValueError("New runs require --nodes, the nodes of the worker allocation")
    if args.stage == "lockbox":
        if not args.frozen_hash or not re.fullmatch(r"[0-9a-f]{64}", args.frozen_hash):
            raise ValueError("The lockbox stage needs --frozen-hash, the development run's 64-character config hash")
        if args.max_cells:
            raise ValueError("The lockbox is opened once, whole: no --max-cells")
    elif args.stage == "secondary":
        if not args.frozen_hash or not re.fullmatch(r"[0-9a-f]{64}", args.frozen_hash):
            raise ValueError("The secondary stage needs --frozen-hash, the development run's 64-character config hash: "
                             "its config.json is the frozen recipe (D61)")
        if not args.part:
            raise ValueError("The secondary stage needs --part")
    elif args.frozen_hash:
        raise ValueError("--frozen-hash belongs to the lockbox stage (and the secondary stage, D61)")
    if args.part and args.stage != "secondary":
        raise ValueError("--part belongs to the secondary stage")
    if args.base_run and (args.stage != "secondary" or args.part in (None, "statics")):
        raise ValueError("--base-run belongs to a secondary part after statics: statics makes the base fits (D61)")
    for name in ("analysis_profile",):
        if not re.fullmatch(r"[A-Za-z0-9_]+", getattr(args, name)):
            raise ValueError(f"--{name.replace('_', '-')} may contain only letters, digits and _")
    for task in args.tasks or ():
        if not re.fullmatch(r"[A-Za-z0-9_]+", task):
            raise ValueError("task names may contain only letters, digits and _")
    defaults = os.environ if args.profile else {}
    partition = args.partition or defaults.get("PI_PARTITION")
    if not partition:
        raise ValueError("Slurm requires --partition or a profile partition")
    maximum = defaults.get("PI_MAX_TIME")
    time_limit = args.time_limit or maximum
    if not time_limit:
        raise ValueError("Give --time (no profile maximum to default to)")
    plan_time = args.plan_time or "04:00:00"
    for value in (time_limit, plan_time):
        if maximum and wall_seconds(value) > wall_seconds(maximum):
            raise ValueError("Requested time exceeds the profile maximum")
    default_qos = defaults.get("PI_QOS")
    qos = args.qos or (args.account if default_qos == "account" else default_qos)
    cluster = dict(account=args.account, qos=qos, constraint=args.constraint or defaults.get("PI_CONSTRAINT") or "none",
                   partition=partition, nodes=args.nodes, time_limit=time_limit, memory=args.memory or "4G",
                   query_interval=int(defaults.get("PI_SLURM_QUERY_INTERVAL", 0)))
    for value in [*cluster.values(), plan_time, args.plan_memory]:
        if isinstance(value, str) and ("\n" in value or "\r" in value or "\x00" in value):
            raise ValueError("scheduler fields must be single-line strings")
    base = data_dir() / "analysis" / "rerun"
    stage = f"{args.stage}_{args.part}" if args.stage == "secondary" else args.stage
    output = base / f"{args.cohort}_{args.analysis_profile}_{stage}-{uuid.uuid4().hex[:12]}"
    rerun = dict(cohort=args.cohort, stage=args.stage, profile=args.analysis_profile, tasks=args.tasks,
                 frozen_hash=args.frozen_hash, part=args.part, max_cells=args.max_cells,
                 base_run=str(Path(args.base_run).resolve()) if args.base_run else None,
                 rand_file=str(Path(args.rand_file).resolve()) if args.rand_file else None,
                 data_root=str(Path(args.data_root).resolve()) if args.data_root else None)
    spec = dict(format_version=1, profile=args.profile, rerun=rerun, output=str(output), cluster=cluster,
                plan_memory=args.plan_memory or "32G", plan_time=plan_time)
    env_root = shared_env_root()
    spec["bootstrap"] = {"shared_env_root": str(env_root), "python_module": defaults.get("PYTHON_MODULE", ""),
                         "wheelhouse": str(wheelhouse(env_root)) if defaults.get("PI_OFFLINE_COMPUTE") else None}
    return spec


# --- the shared dependency environment -------------------------------------------------------
@contextmanager
def environment_lock(environment):
    """Exclusive across nodes: a POSIX record lock (``flock`` was node-local in the BMRC GPFS probe, see
    slurm_submission._lock), so two cohorts' bootstrap jobs never build one environment at once."""
    import fcntl
    environment.parent.mkdir(parents=True, exist_ok=True)
    with (environment.parent / (environment.name + ".env.lock")).open("a+b") as handle:  # a persistent inode
        fcntl.lockf(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.lockf(handle.fileno(), fcntl.LOCK_UN)


def shared_env_root():
    """Where cluster runs keep dependency environments: beside the checkout, or ``PSEUDO_IMAGE_ENV_ROOT``."""
    return Path(os.environ.get("PSEUDO_IMAGE_ENV_ROOT") or ROOT.parent / "pseudo-image-envs")


def environment_key():
    return {"requirements": sha256(REQUIREMENTS), "python_module": os.environ.get("PYTHON_MODULE", ""),
            "cpu_type": os.environ.get("MODULE_CPU_TYPE", "")}


def shared_environment_path(root):
    """Content-keyed: the same pinned requirements, Python module and CPU type share one environment."""
    digest = hashlib.sha256(json.dumps(environment_key(), sort_keys=True).encode()).hexdigest()[:16]
    return Path(root).expanduser().resolve() / ("deps-" + digest)


def wheelhouse(root):
    """Wheels fetched on the login node for sites whose compute nodes cannot reach PyPI."""
    return Path(root).expanduser().resolve() / ("wheels-" + sha256(REQUIREMENTS)[:16])


def download_wheels(directory):
    """On the login node, with the Python module the compute nodes load."""
    command([sys.executable, "-m", "pip", "download", "--only-binary=:all:", "--no-cache-dir", "--dest", directory,
             "-r", REQUIREMENTS])


PROBE = ("import pathlib, sys, numpy, scipy, pandas, sklearn, lightgbm, torch, optuna, yaml, pyarrow; "
         "import utils.shared_paths as P; "
         "assert pathlib.Path(P.__file__).resolve() == pathlib.Path(sys.argv[1]).resolve(), 'src from another checkout'; "
         "print('shared environment ready: torch', torch.__version__, 'numpy', numpy.__version__)")


def ensure_shared_environment(root, wheels):
    """Third-party dependencies only, installed once and never changed: the project's code always comes from the
    run's own checkout through PYTHONPATH. A missing stamp means an interrupted build, rebuilt under the lock."""
    environment = shared_environment_path(root)
    python = environment / "bin/python"
    stamp = environment / ".pseudo-image-environment.json"
    with environment_lock(environment):
        if not stamp.exists():
            pip = {**os.environ, "PIP_CACHE_DIR": os.environ.get("PIP_CACHE_DIR") or str(Path(root) / "pip-cache")}
            command([sys.executable, "-m", "venv", "--clear", environment])
            source = ["--no-index", "--find-links", wheels] if wheels else []
            command([python, "-m", "pip", "install", *source, "-r", REQUIREMENTS], env=pip)
            command([python, "-m", "pip", "check"])
            atomic_json(stamp, environment_key())
        elif json.loads(stamp.read_text()) != environment_key():
            raise ValueError(f"Shared environment {environment} does not match its key; do not edit it in place")
        command([python, "-c", PROBE, SRC / "utils/shared_paths.py"], env={**os.environ, "PYTHONPATH": str(SRC)})
    return python, environment


# --- the checkout ----------------------------------------------------------------------------
def frozen_source():
    return {"commit": command(["git", "rev-parse", "HEAD"], capture=True).stdout.strip(),
            "dirty": bool(command(["git", "status", "--porcelain"], capture=True).stdout.strip())}


def validate_source(spec):
    """Every job of a run computes with the commit it was launched from, and nothing else."""
    state = frozen_source()
    if state["commit"] != spec["source"]["commit"] or state["dirty"]:
        raise ValueError("checkout changed after submission or is dirty; use a clean checkout and leave it alone "
                         "while the run goes")
    if sha256(REQUIREMENTS) != spec["source"]["requirements_sha256"]:
        raise ValueError("requirements.txt changed after launch; start a new run")


def rerun_arguments(spec, action):
    """``06_rerun.py`` arguments of one action on this run."""
    rerun = spec["rerun"]
    args = [RERUN, action, "--run-dir", spec["output"]]
    if action == "prepare":
        args += ["--cohort", rerun["cohort"], "--profile", rerun["profile"], "--stage", rerun["stage"]]
        if rerun["tasks"]:
            args += ["--tasks", *rerun["tasks"]]
        if rerun["frozen_hash"]:
            args += ["--frozen-hash", rerun["frozen_hash"]]
        if rerun.get("part"):
            runs = development_runs(Path(spec["output"]).parent, rerun["cohort"], rerun["profile"])
            args += ["--part", rerun["part"], "--frozen-config", runs[rerun["frozen_hash"]] / "config.json"]
        if rerun.get("base_run"):
            args += ["--base-run", rerun["base_run"]]
        if rerun["rand_file"]:
            args += ["--rand-file", rerun["rand_file"]]
        if rerun["data_root"]:
            args += ["--data-root", rerun["data_root"]]
    return args


def execute(spec, request):
    """In the shared environment on the bootstrap node: prepare the datasets and plan, then submit the workers."""
    validate_source(spec)
    output = Path(spec["output"])
    if not (output / "plan.json").exists():
        command([sys.executable, *rerun_arguments(spec, "prepare")], env={**os.environ, "PYTHONPATH": str(SRC)})
    from bootstrap import submit_workers
    submit_workers(request, python=str(Path(sys.executable).absolute()))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser().parse_args(argv)
    if args.target in ("recover-bootstrap", "bootstrap", "execute", "check-source") and not args.request:
        raise ValueError(f"{args.target} requires --request")
    if args.target == "recover-bootstrap":
        from bootstrap import submit_bootstrap
        print("Bootstrap job: " + submit_bootstrap(args.request))
        return
    if args.target == "check-source":
        validate_source(json.loads(Path(args.request).read_text(encoding="utf-8")))
        return
    if args.target == "bootstrap":
        from bootstrap import bootstrap
        bootstrap(args.request)
        return
    if args.target == "execute":
        if not os.environ.get("SLURM_JOB_ID"):
            raise ValueError("execute requires a Slurm compute allocation")
        execute(json.loads(Path(args.request).read_text(encoding="utf-8")), args.request)
        return
    spec = launch_spec(args)
    if args.resume:
        from bootstrap import resume
        resume(args)
        return
    from bootstrap import launch
    launch(args, spec)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError, subprocess.CalledProcessError) as exc:
        print(f"pseudo-image launch: {exc}", file=sys.stderr)
        raise SystemExit(2)
