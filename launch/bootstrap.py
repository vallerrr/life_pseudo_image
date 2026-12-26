"""Bootstrap job and worker allocations of one run (adapted from the aleatoric_luck launcher).

The login node checks arguments, the checkout and the run directory with the standard library only. The bootstrap
job builds or reuses the shared environment, prepares the datasets and the plan (``06_rerun.py prepare``, on the
blind data, inside the run directory) and submits one worker allocation. A resumed run submits another allocation
for the cells still missing.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import experiment as common
import slurm_resources as resources
from slurm_submission import Journal, Slurm, _lock, batch_environment, now, read


def bootstrap_command(spec, request):
    output = Path(spec["output"])
    cluster = spec["cluster"]
    args = ["sbatch", "--parsable", "--job-name=pi-bootstrap",
            "--nodes=1", "--ntasks-per-node=1", "--ntasks-per-core=1", "--cpus-per-task=1",
            "--account=" + cluster["account"], "--partition=" + cluster["partition"],
            "--mem=" + spec["plan_memory"], "--time=" + spec["plan_time"],
            "--chdir=" + str(output), "--output=" + str(output / "logs/bootstrap-%j.out"),
            "--error=" + str(output / "logs/bootstrap-%j.err"), "--export=ALL"]
    if cluster.get("qos"):
        args.append("--qos=" + cluster["qos"])
    if cluster["constraint"] != "none":
        args.append("--constraint=" + cluster["constraint"])
    return args + [str(common.ROOT / "launch/bootstrap.sbatch"), str(request), spec["bootstrap"]["python_module"],
                   str(common.ROOT / "launch/experiment.py")]


def submit_bootstrap(request, *, slurm=None):
    """Submit (or, after a lost reply, recover) the run's one bootstrap job."""
    request = Path(request).resolve()
    spec = read(request)
    common.validate_source(spec)
    path = request.parent / "bootstrap-journal.json"
    with _lock(request.parent / ".bootstrap.lock"):
        digest = common.sha256(request)
        if path.exists():
            state = read(path)
            if state["request_sha256"] != digest:
                raise ValueError("Bootstrap request identity changed")
        else:
            state = {"run_id": uuid.uuid4().hex, "jobs": {}, "request_sha256": digest, "request": str(request),
                     "created_at_utc": now()}
        journal = Journal(path, state, slurm or Slurm(spec))
        arguments = [a for a in bootstrap_command(spec, request)[2:] if not a.startswith("--job-name=")]
        return journal.submit("B0", arguments)


def launch(args, spec):
    if args.dry_run:
        print(json.dumps({"launch": spec, "actions": [
            "download the dependency wheels on this login node" if spec["bootstrap"]["wheelhouse"] else
            "install dependencies from PyPI on the compute node",
            "submit the bootstrap job: build or reuse the shared environment; 06_rerun.py prepare (reads the blind "
            "data, writes datasets and plan.json into the run directory)",
            "submit one worker allocation of --nodes nodes, one worker per physical core: 06_rerun.py work",
            "finalize the report once every cell is done" if not spec["rerun"]["max_cells"] else
            "a timing run: compute --max-cells cells, no report"],
            "note": "No data reads, installation or submission."}, indent=2))
        return
    if sys.platform == "win32":
        raise ValueError("Run this in a Linux cluster login shell; --dry-run works anywhere")
    source = common.frozen_source()
    if source["dirty"]:
        raise ValueError("Slurm requires a clean committed checkout; commit (or remove) every change first")
    output = Path(spec["output"])
    if output.exists():
        raise FileExistsError(f"run directory already exists: {output}")
    if output.is_relative_to(common.ROOT):
        result = subprocess.run(["git", "check-ignore", "-q", str(output / "launch.json")], cwd=common.ROOT)
        if result.returncode:
            raise ValueError("A run directory inside the checkout must be Git-ignored (it holds blind data)")
    rerun = spec["rerun"]
    if rerun["stage"] in ("lockbox", "secondary"):
        finalized = common.development_hashes(output.parent, rerun["cohort"], rerun["profile"])
        if rerun["frozen_hash"] not in finalized:
            raise ValueError("--frozen-hash is not the config hash of a finalized development run of this cohort and "
                             "profile; the lockbox opens, and the secondary analyses start (D61), only from a recipe "
                             "written down from development results")
    if rerun.get("base_run"):
        check_base_run(rerun)
    if spec["bootstrap"]["wheelhouse"]:
        common.download_wheels(spec["bootstrap"]["wheelhouse"])
    spec.update(source={**source, "requirements_sha256": common.sha256(common.REQUIREMENTS)})
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    request = output / "launch.json"
    common.atomic_json(request, spec)
    job = submit_bootstrap(request)
    receipt = request.with_name(request.stem + ".submission.json")
    common.atomic_json(receipt, {"bootstrap_job": job, "request": str(request)})
    print(f"Run directory: {output}\nBootstrap job: {job}\nReceipt: {receipt}")


def check_base_run(rerun):
    """D61 ``--base-run``, on the login node before anything is submitted: a finalized statics run of this cohort
    from the same frozen development recipe. ``06_rerun.py prepare`` checks the rest (data file, folds, repeats,
    tasks) and each cell its own base cell."""
    base = Path(rerun["base_run"])
    if not (base / "finalized.json").exists():
        raise ValueError(f"--base-run {base} is not a finalized run (no finalized.json)")
    plan = json.loads((base / "plan.json").read_text())
    found = (plan.get("cohort"), plan.get("stage"), plan.get("part"), plan.get("frozen_recipe_hash"))
    if found != (rerun["cohort"], "secondary", "statics", rerun["frozen_hash"]):
        raise ValueError("--base-run must be a secondary statics run of this cohort from the same --frozen-hash; "
                         f"it is cohort {found[0]}, stage {found[1]}, part {found[2]}, recipe {str(found[3])[:12]}")


def bootstrap(request):
    if not request or not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("bootstrap requires a request and a Slurm compute allocation")
    spec = json.loads(Path(request).read_text(encoding="utf-8"))
    common.validate_source(spec)
    options = spec["bootstrap"]
    if sys.platform == "win32" or not (3, 11) <= sys.version_info[:2] < (3, 15):
        raise ValueError("Bootstrap requires Linux and Python 3.11-3.14")
    if os.environ.get("PYTHON_MODULE", "") != options["python_module"]:
        raise ValueError("bootstrap Python module differs from the submitted request")
    # Compute-node /tmp can be too small for the wheels: keep pip's cache and temporary files on shared storage.
    temporary = Path(spec["output"]) / "tmp" / ("bootstrap-" + os.environ["SLURM_JOB_ID"])
    temporary.mkdir(parents=True, exist_ok=True)
    for key in ("TMPDIR", "TEMP", "TMP"):
        os.environ[key] = str(temporary)
    import tempfile
    tempfile.tempdir = None
    os.environ["PIP_CACHE_DIR"] = str(Path(options["shared_env_root"]) / "pip-cache")
    python, venv = common.ensure_shared_environment(options["shared_env_root"], options["wheelhouse"])
    environment = batch_environment()
    environment.update(VENV=str(venv), PYTHON=str(python), PYTHONPATH=str(common.SRC))
    # Relaunch inside the verified environment before anything imports numpy or torch.
    common.command([python, common.ROOT / "launch/experiment.py", "execute", "--request", request], env=environment)


def worker_arguments(spec, python, *, geometry=resources.node_geometry):
    """sbatch arguments of a worker allocation: one worker per physical core, as many per node as memory allows."""
    cluster = spec["cluster"]
    nodes = geometry(cluster["partition"])
    threads = max(int(node["threads"]) for node in nodes)
    memory = resources.memory_mb(cluster["memory"])
    per_node = min(min(int(node["cpu"]) // threads, int(float(node["mem"]) // memory)) for node in nodes)
    if per_node < 1:
        raise ValueError("No node of the partition fits one worker with the requested --memory")
    if spec["rerun"].get("max_cells"):  # a timing run: no idle workers holding cores
        per_node = min(per_node, -(-int(spec["rerun"]["max_cells"]) // int(cluster["nodes"])))
    output = Path(spec["output"])
    arguments = ["--nodes=" + str(cluster["nodes"]), "--ntasks-per-node=" + str(per_node),
                 "--cpus-per-task=" + str(threads), "--mem=" + str(int(per_node * memory)) + "M",
                 "--time=" + cluster["time_limit"], "--account=" + cluster["account"],
                 "--partition=" + cluster["partition"], "--chdir=" + str(output),
                 "--output=" + str(output / "logs/work-%j.out"), "--error=" + str(output / "logs/work-%j.err"),
                 "--export=ALL"]
    if cluster.get("qos"):
        arguments.append("--qos=" + cluster["qos"])
    if cluster["constraint"] != "none":
        arguments.append("--constraint=" + cluster["constraint"])
    return arguments + [str(common.ROOT / "launch/cells.sbatch"), str(output), python, str(common.ROOT),
                        spec["bootstrap"]["python_module"], str(spec["rerun"]["max_cells"] or "")]


def submit_allocation(spec, arguments):
    """Submit the next worker allocation unless an earlier one is still queued or running."""
    output = Path(spec["output"])
    with _lock(output / ".bootstrap.lock"):
        path = output / "bootstrap-journal.json"
        journal = Journal(path, read(path), Slurm(spec))
        labels = sorted((label for label in journal.state["jobs"] if label.startswith("W")), key=lambda l: int(l[1:]))
        if journal.active(labels):
            raise ValueError("A worker allocation of this run is still queued or running")
        label = "W" + str(len(labels) + 1)
        job = journal.submit(label, arguments)
    print(f"Worker allocation {label}: {job}", flush=True)
    return job


def submit_workers(request, *, python):
    """Called by the bootstrap job once the plan is fixed."""
    spec = read(request)
    arguments = worker_arguments(spec, python)
    common.atomic_json(Path(spec["output"]) / "allocation.json", {"arguments": arguments})
    return submit_allocation(spec, arguments)


def resume(args):
    """Login node: another allocation with the run's own arguments, for the cells still missing."""
    output = Path(args.resume).resolve()
    spec = read(output / "launch.json")
    common.validate_source(spec)
    if args.account != spec["cluster"]["account"]:
        raise ValueError("--account differs from the run's account")
    if (output / "finalized.json").exists():
        raise ValueError("The run is complete; a finalized run cannot be resumed")
    if not (output / "allocation.json").exists():
        raise ValueError("No worker allocation was ever submitted: read logs/bootstrap-*.err and start a new run")
    arguments = read(output / "allocation.json")["arguments"]
    if args.dry_run:
        print(json.dumps({"resume": str(output), "sbatch": arguments}, indent=2))
        return None
    return submit_allocation(spec, arguments)
