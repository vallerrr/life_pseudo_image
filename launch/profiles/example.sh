# Copy to NAME.sh and select it with --profile NAME (EuroHPC sites: one profile each).
# Set the partition and its maximum wall time.
export PI_PARTITION=compute
export PI_MAX_TIME=24:00:00
# Include these only when the site needs them:
# export PYTHON_MODULE=Python/3.11
# export PI_CONSTRAINT=cpu_feature
# export PI_QOS=normal                 # `account` means the value of --account
# export PI_SLURM_QUERY_INTERVAL=100   # the site's minimum seconds between squeue/sacct calls
# export PI_OFFLINE_COMPUTE=1          # compute nodes without PyPI: wheels downloaded on the login node
