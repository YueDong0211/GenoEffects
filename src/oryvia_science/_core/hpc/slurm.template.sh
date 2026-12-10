#!/usr/bin/env bash
#SBATCH --job-name=genoeffects
#SBATCH --array=1-@@COUNT@@%@@CONCURRENCY@@
#SBATCH --cpus-per-task=@@THREADS@@
#SBATCH --mem=@@MEMORY@@
#SBATCH --time=@@WALLTIME@@
#SBATCH --partition=@@PARTITION@@
#SBATCH --account=@@ACCOUNT@@
#SBATCH --output=genoeffects-%A_%a.scheduler.log
set -euo pipefail
# Placeholders: replace <PARTITION> and <ACCOUNT>, or pass --partition and --account when the script is written.
# The script names no path of the machine that wrote it. Submit it from the folder that holds the manifest,
# with genoeffects on the PATH of the cluster nodes (install it there first; see the README, "Cluster").
# Submission is explicit: sbatch this-file.sh
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the folder that holds the manifest}"
MANIFEST="${MANIFEST:-@@MANIFEST@@}"
OUTPUT="${OUTPUT:-@@OUTPUT@@}"
task_index="${SLURM_ARRAY_TASK_ID:?Submit this file as a Slurm job array}"
@@PROCESS_ENVIRONMENT@@
exec @@COMMAND@@ "$task_index"
