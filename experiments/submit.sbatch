#!/bin/bash
# SLURM array: one task per (dataset, model) pair; task i runs `run.py --task-index i`.
# `python run.py --list-tasks` shows the table. Submit through submit_pipeline.sh
# (it sets the array size and adds the combine step).
#
#SBATCH --job-name=thesis_models
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/task_%A_%a.out
#SBATCH --error=logs/task_%A_%a.err
#SBATCH --partition=power-general-shared-pool
#SBATCH --account=noamk-users_v2
#SBATCH --qos=public

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

# Every library uses exactly the CPUs given to this task.
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX=2

# Separate numba / joblib caches per task, so tasks compiling ROCKET at the same time do not collide.
CACHE_ROOT="${SLURM_TMPDIR:-${SLURM_SUBMIT_DIR}/.slurm_tmp}"
export NUMBA_CACHE_DIR="${CACHE_ROOT}/numba_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
export JOBLIB_TEMP_FOLDER="${CACHE_ROOT}/joblib_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${NUMBA_CACHE_DIR}" "${JOBLIB_TEMP_FOLDER}"

PYTHON_BIN="${PYTHON_BIN:-${SLURM_SUBMIT_DIR}/.venv-slurm/bin/python}"
[[ -x "${PYTHON_BIN}" ]] || { echo "No environment at ${PYTHON_BIN}. Run first: bash setup_environment.sh" >&2; exit 1; }

# Validation scheme: LOIO by default; e.g. `CV_METHOD=stratified bash submit_pipeline.sh`.
# RESULTS_DIR can be set when submitting; otherwise results/ for LOIO, results_<cv-method>/ for the others.
CV_METHOD="${CV_METHOD:-LOIO}"
if [[ -z "${RESULTS_DIR:-}" ]]; then
    if [[ "${CV_METHOD}" == "LOIO" ]]; then RESULTS_DIR=results; else RESULTS_DIR="results_${CV_METHOD}"; fi
fi

echo "Array task ${SLURM_ARRAY_TASK_ID} on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs, ${CV_METHOD} -> ${RESULTS_DIR}/, $(date)"
srun "${PYTHON_BIN}" run.py \
    --task-index "${SLURM_ARRAY_TASK_ID}" \
    --cpus "${SLURM_CPUS_PER_TASK}" \
    --cv-method "${CV_METHOD}" \
    --output-dir "${RESULTS_DIR}"
echo "Finished $(date)"
