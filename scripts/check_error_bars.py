"""Check on development people whether the error bars of the final test are honest.

Usage: uv run python scripts/check_error_bars.py [--jobs 6]

1. The bootstrap picks single people, although people of one group are each other's candidates.
   So: learn a metric, split the other people into two random halves, and run the recognition
   again inside each half. Compare the real error, from the difference of the halves, with the one
   predicted from single people.
2. Simulate tests with a known truth, and count how often the 95% interval contains it, when the
   bootstrap picks 7 groups or 81 people.

Writes results/summary/error_bars.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from metric_transfer.data import (
    by_person,
    count_test_photos,
    draw_training_faces,
    shuffled,
)
from metric_transfer.experiment import development_faces, load_selected
from metric_transfer.figures import find_one
from metric_transfer.final_test import (
    N_TRAINING_PHOTOS,
    Trial,
    bootstrap_draws_and_people,
    score_rounds,
)

SUMMARY = Path(__file__).resolve().parents[1] / "results" / "summary"
HALF = {
    10: 24,
    40: 11,
}  # new people per half, in groups of 11 or 12, by training people
N_DRAWS, N_SPLITS, N_ROUNDS = 12, 40, 8
FIRST_DRAW = 1000  # other training people than in the dry run and the test

METHODS = {
    "blend": ("blended lmnn", "knn"),
    "whitening": ("whitened", "knn"),
    "svm": ("whitened", "svm"),
}
QUANTITIES = {
    "accuracy": lambda score: score["blend"],
    "gain over whitening": lambda score: score["blend"] - score["whitening"],
    "gain over the SVM": lambda score: score["blend"] - score["svm"],
}

# Size of the effects in the simulation, in points, like the gains in the pilot
N_SIMULATED = 1500
SD_DRAW, SD_PERSON, SD_CELL = 1, 13, 6
N_TEST_DRAWS, N_GROUPS, N_TEST_PEOPLE = 20, 7, 81


# ---- 1. two halves ---------------------------------------------------------------------------


def compare_halves(n_people: int, n_enrolled: int, draw: int) -> dict[str, tuple]:
    """Return the real and the predicted squared error of one half, averaged over the splits."""
    faces = development_faces()
    training = draw_training_faces(faces, n_people, N_TRAINING_PHOTOS, draw)
    known = set(by_person(training))
    rng = np.random.default_rng(draw)
    photo_counts = count_test_photos()
    new = {
        person: shuffled(photos, rng)[: rng.choice(photo_counts)]
        for person, photos in by_person(faces).items()
        if person not in known
    }
    entries = load_selected(SUMMARY / f"{n_people}x{N_TRAINING_PHOTOS}_selected.json")
    chosen = {
        name: find_one(entries, *method, n_enrolled) for name, method in METHODS.items()
    }
    mapped = {}
    for name, entry in chosen.items():
        feature_map = entry.features.fit(training)
        mapped[name] = {p: feature_map.transform(new[p]) for p in new}

    def score_half(names: list[str], seed: int) -> dict[str, np.ndarray]:
        scores = {}
        for name, entry in chosen.items():
            half = [face for person in names for face in mapped[name][person]]
            trial = Trial(entry.features, n_people, seed, N_ROUNDS)
            (score,) = score_rounds(half, [(n_enrolled, entry.classifier)], trial)
            scores[name] = np.array(list(score.accuracy.values()))
        return scores

    size = HALF[n_people]
    errors = {quantity: [] for quantity in QUANTITIES}
    for split in range(N_SPLITS):
        names = shuffled(list(new), rng)
        halves = [
            score_half(half, seed=1000 * draw + split)
            for half in (names[:size], names[size : 2 * size])
        ]
        for quantity, compute in QUANTITIES.items():
            one, two = (compute(half) for half in halves)
            real = (one.mean() - two.mean()) ** 2 / 2
            predicted = (one.var(ddof=1) + two.var(ddof=1)) / 2 / size
            errors[quantity].append((real, predicted))
    return {q: tuple(np.mean(pairs, axis=0)) for q, pairs in errors.items()}


def summarise_halves(n_people: int, n_enrolled: int, draws: list[dict]) -> list[dict]:
    rows = []
    for quantity in QUANTITIES:
        real, predicted = np.sqrt(np.mean([draw[quantity] for draw in draws], axis=0))
        rows.append(
            {
                "training_people": n_people,
                "photos": n_enrolled,
                "quantity": quantity,
                "real_error": round(100 * float(real), 2),
                "predicted_error": round(100 * float(predicted), 2),
                "ratio": round(float(real / predicted), 2),
            }
        )
    return rows


# ---- 2. simulated tests ----------------------------------------------------------------------


def simulate(seed: int) -> dict[str, tuple[float, float]]:
    """Return the interval of one made-up test whose true value is 0, for both units."""
    rng = np.random.default_rng(seed)
    table = (
        rng.normal(0, SD_DRAW, (N_TEST_DRAWS, 1))
        + rng.normal(0, SD_PERSON, N_TEST_PEOPLE)
        + rng.normal(0, SD_CELL, (N_TEST_DRAWS, N_TEST_PEOPLE))
    )
    groups = [table[:, group::N_GROUPS].mean(axis=1) for group in range(N_GROUPS)]
    return {
        "7 groups": bootstrap_draws_and_people(np.stack(groups, axis=1)),
        "81 people": bootstrap_draws_and_people(table),
    }


def summarise_simulation(intervals: list[dict]) -> list[dict]:
    rows = []
    for unit in intervals[0]:
        low, high = np.array([interval[unit] for interval in intervals]).T
        rows.append(
            {
                "unit": unit,
                "contains_truth": round(float(np.mean((low <= 0) & (0 <= high))), 3),
                "mean_width": round(float(np.mean(high - low)), 2),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parallel = Parallel(parser.parse_args().jobs)

    halves = []
    for n_people in HALF:
        for n_enrolled in (2, 10):
            draws = parallel(
                delayed(compare_halves)(n_people, n_enrolled, FIRST_DRAW + number)
                for number in range(N_DRAWS)
            )
            halves += summarise_halves(n_people, n_enrolled, draws)
    simulation = summarise_simulation(
        parallel(delayed(simulate)(seed) for seed in range(N_SIMULATED))
    )
    for row in (*halves, *simulation):
        print(row)
    (SUMMARY / "error_bars.json").write_text(
        json.dumps({"halves": halves, "simulation": simulation}, indent=1)
    )


if __name__ == "__main__":
    main()
