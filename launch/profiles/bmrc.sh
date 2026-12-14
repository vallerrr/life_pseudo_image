# BMRC CPU partition (Oxford); supply the project account on the command line.
# Python 3.12: numpy 2.5 has no 3.11 wheel. Confirm the module name with `module avail Python` before the first run.
export PYTHON_MODULE=Python/3.12.3-GCCcore-13.3.0
export PI_PARTITION=long
export PI_CONSTRAINT=skl-compat
export PI_MAX_TIME=10-00:00:00
# BMRC asks automated tools to leave at least 100 s between squeue/sacct calls.
export PI_SLURM_QUERY_INTERVAL=100
# CPU compute nodes cannot reach PyPI; wheels are downloaded on the login node.
export PI_OFFLINE_COMPUTE=1
