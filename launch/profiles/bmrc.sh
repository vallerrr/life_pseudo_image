# BMRC CPU partition (Oxford); supply the project account on the command line.
# BMRC has no Python 3.12 module (checked 2026-12-15); requirements.txt pins numpy and scipy for 3.11.
export PYTHON_MODULE=Python/3.11.3-GCCcore-12.3.0
export PI_PARTITION=long
export PI_CONSTRAINT=skl-compat
export PI_MAX_TIME=10-00:00:00
# BMRC asks automated tools to leave at least 100 s between squeue/sacct calls.
export PI_SLURM_QUERY_INTERVAL=100
# CPU compute nodes cannot reach PyPI; wheels are downloaded on the login node.
export PI_OFFLINE_COMPUTE=1
