from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from datasets import load_dataset
from dcdist import DCTree
from interaction import (
    ExperimentConfig,
    evaluate_clustering,
    fit_improved_shade,
    fit_original_shade,
)


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"
DATASET_NAMES = ("Synth_low", "Synth_high", "Pendigits", "HAR", "TCGA")
CSV_FIELDS = (
    "dataset",
    "model",
    "seed",
    "ari",
    "nmi",
    "dcsi_input",
    "dcsi_embedding",
    "dcsi_sample_size",
    "n_clusters",
    "noise_ratio",
    "runtime_seconds",
    "dc_tree_setup_seconds",
    "parameter_count",
    "interaction_rank",
    "gamma",
)


def _existing_keys(path: Path) -> set[tuple[str, str, int, int, float]]:
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as file:
        return {
            (
                row["dataset"],
                row["model"],
                int(row["seed"]),
                int(row["interaction_rank"]),
                float(row["gamma"]),
            )
            for row in csv.DictReader(file)
        }


def _append_result(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _run_one(
    dataset_name: str,
    x: np.ndarray,
    truth: np.ndarray,
    seed: int,
    model_name: str,
    config: ExperimentConfig,
    rank: int,
    gamma: float,
    device: torch.device,
    dc_distance_matrix: np.ndarray,
) -> tuple[dict[str, object], np.ndarray]:
    if model_name == "A":
        labels, embedding, parameter_count, runtime = fit_original_shade(
            x, seed, config, device, dc_distance_matrix
        )
        actual_rank, actual_gamma = 0, 0.0
    else:
        model_kind = {"B": "interaction", "C": "sparse", "D": "capacity"}[model_name]
        labels, embedding, parameter_count, runtime = fit_improved_shade(
            x,
            seed,
            config,
            model_kind=model_kind,
            interaction_rank=rank,
            gamma=gamma if model_name == "C" else 0.0,
            device=device,
            dc_distance_matrix=dc_distance_matrix,
        )
        actual_rank = rank
        actual_gamma = gamma if model_name == "C" else 0.0

    metrics = evaluate_clustering(
        x, embedding, truth, labels, config.min_points, seed=seed
    )
    row: dict[str, object] = {
        "dataset": dataset_name,
        "model": model_name,
        "seed": seed,
        **metrics,
        "runtime_seconds": round(runtime, 3),
        "parameter_count": parameter_count,
        "interaction_rank": actual_rank,
        "gamma": actual_gamma,
    }
    return row, labels


def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "runs.csv"
    labels_dir = output_dir / "labels"
    labels_dir.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ExperimentConfig(
        batch_size=args.batch_size,
        embedding_size=args.embedding_size,
        epochs=args.epochs,
        min_points=args.min_points,
        learning_rate=args.learning_rate,
    )
    metadata = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(device),
        "datasets": args.datasets,
        "seeds": args.seeds,
        "models": ["A", "B", "C", "D"],
        "config": config.__dict__,
        "interaction_rank": args.rank,
        "sparse_gamma": args.gamma,
        "normalization": "feature-wise z-score; labels used only for metrics",
        "baseline": "dm_project implementation of the repository SHADE architecture and loss",
        "dcsi_sample_limit": 2000,
    }
    (output_dir / "config.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    completed = _existing_keys(results_path)
    for dataset_name in args.datasets:
        print(f"Loading {dataset_name} ...", flush=True)
        x, truth = load_dataset(dataset_name)
        print(f"{dataset_name}: X={x.shape}, labels={np.unique(truth).size}", flush=True)
        dc_setup_start = time.perf_counter()
        dc_distance_matrix = DCTree(x, min_points=config.min_points).dc_distances()
        dc_tree_setup_seconds = time.perf_counter() - dc_setup_start
        print(
            f"{dataset_name}: shared DCTree distance matrix built in "
            f"{dc_tree_setup_seconds:.3f}s",
            flush=True,
        )
        for seed in args.seeds:
            for model_name in ("A", "B", "C", "D"):
                run_rank = args.rank if model_name != "A" else 0
                run_gamma = args.gamma if model_name == "C" else 0.0
                key = (dataset_name, model_name, seed, run_rank, run_gamma)
                if key in completed:
                    print(f"Skipping completed run: {key}", flush=True)
                    continue
                print(f"Running dataset={dataset_name} model={model_name} seed={seed}", flush=True)
                row, labels = _run_one(
                    dataset_name,
                    x,
                    truth,
                    seed,
                    model_name,
                    config,
                    args.rank,
                    args.gamma,
                    device,
                    dc_distance_matrix,
                )
                label_path = labels_dir / (
                    f"{dataset_name}_{model_name}_seed{seed}_"
                    f"r{row['interaction_rank']}_g{row['gamma']:g}.npy"
                )
                np.save(label_path, labels)
                row["dc_tree_setup_seconds"] = round(dc_tree_setup_seconds, 3)
                _append_result(results_path, row)
                completed.add(key)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    write_summary(results_path, output_dir / "summary.csv")


def write_summary(results_path: Path, summary_path: Path) -> None:
    if not results_path.exists():
        raise FileNotFoundError(f"No run results found at {results_path}")
    import pandas as pd

    runs = pd.read_csv(results_path)
    metric_names = (
        "ari",
        "nmi",
        "dcsi_input",
        "dcsi_embedding",
        "dcsi_sample_size",
        "n_clusters",
        "noise_ratio",
        "runtime_seconds",
        "dc_tree_setup_seconds",
        "parameter_count",
    )
    summary = runs.groupby(
        ["dataset", "model", "interaction_rank", "gamma"]
    )[list(metric_names)].agg(["mean", "std"])
    summary.columns = [
        "_".join(str(part) for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else str(column)
        for column in summary.columns
    ]
    summary = summary.reset_index()
    summary.to_csv(summary_path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SHADE feature-interaction experiments.")
    parser.add_argument("--datasets", nargs="+", choices=DATASET_NAMES, default=list(DATASET_NAMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--embedding-size", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--min-points", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--gamma", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


if __name__ == "__main__":
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    run(parse_args())
