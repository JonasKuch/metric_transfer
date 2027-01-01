"""Check on development people whether LMNN reaches the same loss from different starts.

Usage: uv run python scripts/check_convergence.py [--jobs 6]

Every local minimum of the LMNN loss in a square L is a global one, so fits that found a minimum
have the same loss wherever they started. Learns the LMNN and blended LMNN chosen for kNN with 10
enrolled photos again in the five folds of tuning: from the Euclidean distance, as always, and from
random matrices. Equal losses speak for convergence, but do not prove it.

Writes results/summary/convergence.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from metric_transfer.data import to_arrays
from metric_transfer.experiment import (
    N_FOLDS,
    FeatureSettings,
    Task,
    development_faces,
    load_selected,
    split_fold,
)
from metric_transfer.features import learn_lmnn, whitening
from metric_transfer.figures import find_one
from metric_transfer.final_test import N_TRAINING_PHOTOS

SUMMARY = Path(__file__).resolve().parents[1] / "results" / "summary"
N_PEOPLE = [10, 20, 40]
N_RANDOM_STARTS = 2


def compare_starts(features: FeatureSettings, n_people: int, fold: int) -> dict:
    """Return how far the losses of the starts are apart, relative to the lowest."""
    task = Task(features, n_people, N_TRAINING_PHOTOS, fold, seed=0, n_rounds=0)
    training, _ = split_fold(development_faces(), task)
    X, y = to_arrays(training)
    X = (X - X.mean(axis=0)) @ whitening(X, features.n_components).T

    size = features.n_components, features.n_components
    random_starts = [
        np.random.default_rng(seed).normal(0, 1 / np.sqrt(features.n_components), size)
        for seed in range(N_RANDOM_STARTS)
    ]
    fits = [
        learn_lmnn(X, y, features.push, features.trace, start)
        for start in (None, *random_starts)
    ]
    losses = [fit.losses[-1] for fit in fits]
    return {
        "training_people": n_people,
        "method": features.method,
        "fold": fold,
        "converged": [fit.converged for fit in fits],
        "losses": losses,
        "spread": max(losses) / min(losses) - 1,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    jobs = []
    for n_people in N_PEOPLE:
        selected = load_selected(
            SUMMARY / f"{n_people}x{N_TRAINING_PHOTOS}_selected.json"
        )
        for method in ("lmnn", "blended lmnn"):
            features = find_one(selected, method, "knn", 10).features
            jobs += [(features, n_people, fold) for fold in range(N_FOLDS)]

    rows = Parallel(parser.parse_args().jobs)(
        delayed(compare_starts)(*job) for job in jobs
    )
    for row in rows:
        print(row)
    print(f"largest spread: {max(row['spread'] for row in rows):.1e}")
    (SUMMARY / "convergence.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
