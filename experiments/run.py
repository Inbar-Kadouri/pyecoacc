"""Run ONE (dataset, model) combination with one validation scheme.

Every SLURM array task calls this script once. Models are built with the pyecoacc
package; their settings are the package / library defaults, plus the few values below.

Usage (from the experiments/ folder):
    python run.py --dataset Harel-Baboons --model RF
    python run.py --dataset Harel-Baboons --model RF --cv-method stratified
    python run.py --task-index 17          # used by the SLURM array
    python run.py --list-tasks             # print the index -> (dataset, model) table

Outputs (<output-dir>/<dataset>/<model>/):
    folds.csv              one row per split: accuracy, balanced accuracy, macro/weighted F1, MCC
    per_behavior.csv       mean and SD over splits per behaviour, and in how many individuals it was seen
    predictions.csv        one row per test window (split, true, predicted behaviour)
    confusion_counts.csv / confusion_normalized.csv   pooled over all splits
    run_metadata.json      settings, data description, package versions, SLURM ids
    summary.csv            one-row summary; written LAST, so its presence means the task finished
"""

import argparse
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

from pyecoacc.datasets.loader import load_dataset, reg
from pyecoacc.util.analytics import model_analytics_cv, compute_confusion_matrix

HERE = Path(__file__).resolve().parent

# Expected under LOIO: a model may predict a behaviour that the held-out animal never shows.
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")

SEED = 42
N_SPLITS = 5            # stratified and animal-groups (the pyecoacc default)
DATASETS = list(reg.index)
MODELS = ("ROCKET", "MiniROCKET", "MultiROCKET", "RF", "XGBoost", "SVM", "KNN", "CNN",
          "ROCKET_noNorm")   # last = ablation: ROCKET without per-window normalisation

# The SLURM array index points into this list, so its order depends only on DATASETS and MODELS.
TASKS = [(dataset, model) for dataset in DATASETS for model in MODELS]


def set_global_seed(seed):
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def cnn_conv_filters(sequence_length):
    """pyecoacc's 4 conv blocks, fewer only if the window is too short (each block halves it)."""
    n_blocks = min(4, int(sequence_length).bit_length() - 1)   # = floor(log2(sequence_length))
    return [32, 64, 128, 256][:n_blocks]


def build_model(name, sequence_length, num_classes, cpus, allow_cuda):
    """Return (unfitted model, settings to record). Imports are inside, so e.g. RF needs no torch."""
    if name in ("ROCKET", "MiniROCKET", "MultiROCKET", "ROCKET_noNorm"):
        from pyecoacc.models.rocket import make_rocket_model
        variant = {"ROCKET": "rocket", "ROCKET_noNorm": "rocket",
                   "MiniROCKET": "minirocket", "MultiROCKET": "multirocket"}[name]
        extra = {"normalise": False} if name == "ROCKET_noNorm" else {}
        # MultiROCKET always on one thread: its numba code was unstable with parallel threads
        n_jobs = 1 if name == "MultiROCKET" else cpus
        return make_rocket_model(variant, random_state=SEED, n_jobs=n_jobs, **extra), {"variant": variant, **extra}

    from pyecoacc.features.transform import ACCStatsTransformer
    from pyecoacc.models.pipeline import get_default_random_forest_pipeline, make_classifier_pipeline

    if name == "RF":
        # n_jobs only changes the speed, not the result
        return get_default_random_forest_pipeline(random_state=SEED).set_params(model__n_jobs=cpus), {}
    if name == "XGBoost":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=250, random_state=SEED, n_jobs=cpus)   # as in the pyecoacc README
        return make_classifier_pipeline(ACCStatsTransformer(), model), {"n_estimators": 250}
    if name == "SVM":
        from sklearn.svm import LinearSVC
        return make_classifier_pipeline(ACCStatsTransformer(), LinearSVC(random_state=SEED),
                                        feature_scaler=True, impute_missing=True), {}
    if name == "KNN":
        from sklearn.neighbors import KNeighborsClassifier
        return make_classifier_pipeline(ACCStatsTransformer(), KNeighborsClassifier(n_jobs=cpus),
                                        feature_scaler=True, impute_missing=True), {}
    if name == "CNN":
        import torch
        from pyecoacc.models.deep.cnn import make_cnn_model
        torch.set_num_threads(max(1, cpus))
        conv_filters = cnn_conv_filters(sequence_length)
        model = make_cnn_model(sequence_length, num_classes, conv_filters=conv_filters,
                               verbose=0, allow_cuda=allow_cuda)
        return model, {"conv_filters": conv_filters}
    raise ValueError(f"Unknown model {name!r}")


def package_versions():
    versions = {}
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "sktime", "numba", "xgboost", "torch", "skorch"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", help="dataset name as in the pyecoacc registry, e.g. Harel-Baboons")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--task-index", type=int, help="index into TASKS (alternative to --dataset/--model)")
    parser.add_argument("--list-tasks", action="store_true", help="print the task table and exit")
    parser.add_argument("--data-dir", default=str(HERE.parent / "data"), help="folder with the dataset files")
    parser.add_argument("--cv-method", default="LOIO", choices=("LOIO", "stratified", "animal-groups"),
                        help="validation scheme (stratified = k-fold over windows)")
    parser.add_argument("--output-dir", default=None,
                        help="default: results/ for LOIO, results_<cv-method>/ otherwise")
    parser.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    parser.add_argument("--allow-cuda", action="store_true", help="let the CNN use a GPU (default: CPU)")
    parser.add_argument("--overwrite", action="store_true", help="re-run even if summary.csv exists")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_tasks:
        for index, (dataset, model) in enumerate(TASKS):
            print(f"{index:3d}  {dataset:18s}  {model}")
        print(f"\n{len(TASKS)} tasks")
        return

    if args.task_index is not None:
        dataset, model_name = TASKS[args.task_index]
    elif args.dataset in DATASETS and args.model:
        dataset, model_name = args.dataset, args.model
    else:
        raise SystemExit(f"Give --task-index, or --dataset (one of {DATASETS}) and --model.")

    output_dir = args.output_dir or str(HERE / ("results" if args.cv_method == "LOIO" else f"results_{args.cv_method}"))
    out_dir = Path(output_dir).resolve() / dataset / model_name
    summary_path = out_dir / "summary.csv"
    if summary_path.exists() and not args.overwrite:
        print(f"Already done (found {summary_path}); use --overwrite to re-run.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(SEED)
    X, y, individuals = load_dataset(dataset, data_dir=args.data_dir)
    sequence_length = X.shape[1] // 3
    behaviours = sorted(np.unique(y))

    # LOIO needs 2 individuals, animal-groups one per group; otherwise skip with a note.
    n_individuals = len(np.unique(individuals))
    needed = {"LOIO": 2, "animal-groups": N_SPLITS}.get(args.cv_method, 1)
    if n_individuals < needed:
        message = (f"Skipped: {dataset} has {n_individuals} individual(s); "
                   f"{args.cv_method} needs at least {needed}.")
        (out_dir / "skipped.txt").write_text(message + "\n", encoding="utf-8")
        print(message)
        return

    model, settings = build_model(model_name, sequence_length, len(behaviours), args.cpus, args.allow_cuda)
    print(f"Task: {dataset} / {model_name} / {args.cv_method}: {len(X)} windows of {sequence_length} samples, "
          f"{n_individuals} individuals, {len(behaviours)} behaviours, {args.cpus} CPUs", flush=True)

    metadata = {"dataset": dataset, "species": reg.loc[dataset, "species"].strip(), "model": model_name,
                "model_settings": settings, "cv_method": args.cv_method,
                "n_splits": None if args.cv_method == "LOIO" else N_SPLITS, "seed": SEED,
                "data_dir": str(Path(args.data_dir).resolve()), "n_windows": int(len(X)),
                "window_length": int(sequence_length), "individuals": sorted(np.unique(individuals).tolist()),
                "behaviours": behaviours, "cpus": args.cpus, "python": sys.version, "platform": platform.platform(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
                "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
                "package_versions": package_versions()}
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # The CNN's Checkpoint writes into the working folder: use this task's folder,
    # so parallel tasks never overwrite each other (the last split's best model is kept).
    os.chdir(out_dir)

    start = time.perf_counter()
    _, mean_report, std_report, _, details = model_analytics_cv(
        X, y, model, cv=N_SPLITS, cv_method=args.cv_method, individuals=individuals,
        random_state=SEED, relabel_per_fold=(model_name == "XGBoost"), return_details=True)
    total_seconds = time.perf_counter() - start

    # One row per split, metrics from sklearn (macro F1 over the behaviours present in the split)
    folds = pd.DataFrame([{"split": split, "n_test": len(d["y_true"]),
                           "accuracy": np.mean(d["y_true"] == d["y_pred"]),
                           "balanced_accuracy": balanced_accuracy_score(d["y_true"], d["y_pred"]),
                           "macro_f1": f1_score(d["y_true"], d["y_pred"], average="macro", zero_division=0),
                           "weighted_f1": f1_score(d["y_true"], d["y_pred"], average="weighted", zero_division=0),
                           "mcc": matthews_corrcoef(d["y_true"], d["y_pred"])}
                          for split, d in details.items()])
    folds.to_csv(out_dir / "folds.csv", index=False)

    predictions = pd.concat([pd.DataFrame({"split": split, "true": d["y_true"], "pred": d["y_pred"]})
                             for split, d in details.items()], ignore_index=True)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    compute_confusion_matrix(predictions["true"], predictions["pred"], normalize=None).to_csv(out_dir / "confusion_counts.csv")
    compute_confusion_matrix(predictions["true"], predictions["pred"], round=4).to_csv(out_dir / "confusion_normalized.csv")

    # Per behaviour: mean and SD over splits, and how many individuals show it.
    # A behaviour seen in one individual only cannot be evaluated under LOIO.
    per_behavior = pd.concat({"mean": mean_report[behaviours].T, "std": std_report[behaviours].T}, axis=1)
    per_behavior.columns = [f"{metric}_{stat}" for stat, metric in per_behavior.columns]
    per_behavior = per_behavior.drop(columns=["support_mean", "support_std"])
    per_behavior["n_windows"] = pd.Series(y).value_counts()
    per_behavior["n_individuals"] = pd.Series(individuals).groupby(y).nunique()
    per_behavior["single_individual"] = per_behavior["n_individuals"] == 1
    per_behavior.index.name = "behaviour"
    per_behavior = per_behavior.reset_index().assign(dataset=dataset, model=model_name)
    first = ["dataset", "model", "behaviour", "n_windows", "n_individuals", "single_individual"]
    per_behavior[first + [f"{m}_{s}" for m in ("precision", "recall", "f1-score") for s in ("mean", "std")]].to_csv(
        out_dir / "per_behavior.csv", index=False)

    # The one-row summary LAST: it marks the task as complete.
    metrics = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mcc"]
    summary = {"dataset": dataset, "species": metadata["species"], "model": model_name,
               "cv_method": args.cv_method, "n_splits": len(folds),
               **{f"{m}_{s}": getattr(folds[m], s)() for m in metrics for s in ("mean", "std")},
               "total_seconds": total_seconds}
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    print(f"Done in {total_seconds:.1f}s: macro-F1 = {summary['macro_f1_mean']:.3f} "
          f"(SD {summary['macro_f1_std']:.3f}). Results in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
