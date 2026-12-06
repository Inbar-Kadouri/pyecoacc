"""Combine the per-task results of run.py into a few all-dataset tables.

Reads every <results-dir>/<dataset>/<model>/ folder that has a summary.csv (a finished task) and writes:
    all_summary.csv        one row per (dataset, model)
    all_per_behavior.csv   one row per (dataset, model, behaviour)
    all_folds.csv          one row per (dataset, model, split)
    missing_tasks.csv      tasks with no summary.csv yet (if any)
    skipped_tasks.csv      tasks not applicable to this validation scheme (if any)

Safe to run at any time: it combines whatever is finished and lists what is missing.

Usage (from the experiments/ folder):
    python combine_results.py                          # results/ (LOIO)
    python combine_results.py --results-dir results_stratified
"""

import argparse
from pathlib import Path

import pandas as pd

from run import TASKS, HERE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=str(HERE / "results"))
    results = Path(parser.parse_args().results_dir)

    summaries, behaviours, folds, missing, skipped = [], [], [], [], []
    for index, (dataset, model) in enumerate(TASKS):
        task_dir = results / dataset / model
        if (task_dir / "skipped.txt").exists():
            skipped.append({"task_index": index, "dataset": dataset, "model": model,
                            "reason": (task_dir / "skipped.txt").read_text().strip()})
        elif not (task_dir / "summary.csv").exists():
            missing.append({"task_index": index, "dataset": dataset, "model": model})
        else:
            summaries.append(pd.read_csv(task_dir / "summary.csv"))
            behaviours.append(pd.read_csv(task_dir / "per_behavior.csv"))
            folds.append(pd.read_csv(task_dir / "folds.csv").assign(dataset=dataset, model=model))

    if not summaries:
        raise SystemExit(f"No finished tasks found under {results}/")

    # Tables keep the task order (dataset, then model); dataset and model come first.
    def ordered(frames):
        frame = pd.concat(frames, ignore_index=True)
        front = ["dataset", "model"]
        return frame[front + [c for c in frame.columns if c not in front]]

    ordered(summaries).to_csv(results / "all_summary.csv", index=False)
    ordered(behaviours).to_csv(results / "all_per_behavior.csv", index=False)
    ordered(folds).to_csv(results / "all_folds.csv", index=False)

    for name, rows in (("missing_tasks.csv", missing), ("skipped_tasks.csv", skipped)):
        path = results / name
        if rows:
            pd.DataFrame(rows).to_csv(path, index=False)
        elif path.exists():
            path.unlink()   # a stale list from an earlier combine
    if missing:
        print(f"WARNING: {len(missing)} tasks have no results yet (see {results / 'missing_tasks.csv'}). "
              f"Resubmit the array to run only those.")
    print(f"Combined {len(summaries)} of {len(TASKS) - len(skipped)} applicable tasks "
          f"({len(skipped)} skipped) into {results}/all_*.csv")


if __name__ == "__main__":
    main()
