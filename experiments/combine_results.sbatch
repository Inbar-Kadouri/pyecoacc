#!/bin/bash
# Combines the finished task results into <results>/all_*.csv.
# Submitted by submit_pipeline.sh with --dependency=afterany on the model array,
# so it runs when the array ends, even if some tasks failed.
#SBATCH --job-name=thesis_combine
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/combine_%j.out
#SBATCH --error=logs/combine_%j.err
#SBATCH --partition=power-general-shared-pool
#SBATCH --account=noamk-users_v2
#SBATCH --qos=public

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-${SLURM_SUBMIT_DIR}/.venv-slurm/bin/python}"
CV_METHOD="${CV_METHOD:-LOIO}"
if [[ -z "${RESULTS_DIR:-}" ]]; then
    if [[ "${CV_METHOD}" == "LOIO" ]]; then RESULTS_DIR=results; else RESULTS_DIR="results_${CV_METHOD}"; fi
fi
srun "${PYTHON_BIN}" combine_results.py --results-dir "${RESULTS_DIR}"
