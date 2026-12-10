#!/usr/bin/env bash
#PBS -N genoeffects
#PBS -J 1-@@COUNT@@%@@CONCURRENCY@@
#PBS -l select=1:ncpus=@@THREADS@@:mem=@@PBS_MEMORY@@
#PBS -l walltime=@@WALLTIME@@
#PBS -q @@PARTITION@@
#PBS -A @@ACCOUNT@@
#PBS -j oe
set -euo pipefail
# OpenPBS/PBS Professional syntax. Torque uses different array directives.
# Placeholders: replace <PARTITION> (the queue) and <ACCOUNT>, or pass --partition and --account when the script is written.
# The script names no path of the machine that wrote it. Submit it from the folder that holds the manifest,
# with genoeffects on the PATH of the cluster nodes (install it there first; see the README, "Cluster").
# Submission is explicit: qsub this-file.sh
cd "${PBS_O_WORKDIR:?Submit with qsub from the folder that holds the manifest}"
MANIFEST="${MANIFEST:-@@MANIFEST@@}"
OUTPUT="${OUTPUT:-@@OUTPUT@@}"
task_index="${PBS_ARRAY_INDEX:?Submit this file as an OpenPBS/PBS Professional array}"
@@PROCESS_ENVIRONMENT@@
exec @@COMMAND@@ "$task_index"
