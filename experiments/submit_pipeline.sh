#!/bin/bash
# Submits the full run in one command:
#   1. the model array (submit.sbatch): one task per (dataset, model)
#   2. the combine job, which starts when the array has ended (afterany),
#      even if some tasks failed, so you always get the tables of what finished.
#
# One-time prerequisite: bash setup_environment.sh
#
# Usage (from the experiments/ folder on the login node):
#   bash submit_pipeline.sh                       # LOIO -> results/
#   CV_METHOD=stratified bash submit_pipeline.sh  # k-fold over windows -> results_stratified/
#
# To re-run only failed tasks, run this script again: finished tasks find their summary.csv and exit.
set -euo pipefail
cd "$(dirname "$0")"

for required in submit.sbatch combine_results.sbatch run.py combine_results.py; do
    [[ -f "${required}" ]] || { echo "Missing required file: ${required}" >&2; exit 1; }
done
[[ -x .venv-slurm/bin/python ]] || { echo "Run first: bash setup_environment.sh" >&2; exit 1; }
mkdir -p logs

# Array size = datasets x models in run.py, so adding a dataset or model needs no manual change.
N_TASKS=$(.venv-slurm/bin/python -c "import run; print(len(run.TASKS))")
echo "Tasks: ${N_TASKS} (array 0-$((N_TASKS - 1))), validation: ${CV_METHOD:-LOIO}"
ARRAY_ID=$(sbatch --parsable --array="0-$((N_TASKS - 1))%16" submit.sbatch)
ARRAY_ID="${ARRAY_ID%%;*}"
echo "Submitted model array:  ${ARRAY_ID}"
COMBINE_ID=$(sbatch --parsable --dependency="afterany:${ARRAY_ID}" combine_results.sbatch)
COMBINE_ID="${COMBINE_ID%%;*}"
echo "Submitted combine job:  ${COMBINE_ID}  (runs after ${ARRAY_ID} ends)"
echo ""
echo "Monitor:   squeue -u \$USER"
echo "Task logs: logs/task_${ARRAY_ID}_<index>.out   (index table: .venv-slurm/bin/python run.py --list-tasks)"
