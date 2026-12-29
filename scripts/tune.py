"""Tune every method by 5-fold cross-validation over the 62 development people.

Usage: uv run python scripts/tune.py [--photos 20] [--jobs 6]

Learns from 10, 20 and 40 people, and tunes each size on its own. Appends every finished model to
results/tuning/<people>x<photos>.jsonl, and continues from there if it is started again. Then
writes the best settings to results/tuning/<people>x<photos>_selected.json.

After changing the code or the classifier windows, delete results/tuning/ first.
"""

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path

from joblib import Parallel, delayed

from metric_transfer.experiment import (
    N_FOLDS,
    ClassifierSettings,
    FeatureSettings,
    Result,
    Selected,
    Task,
    development_faces,
    file_names,
    load,
    run_task,
    save,
    select,
    split_fold,
)

RESULTS = Path(__file__).resolve().parents[1] / "results" / "tuning"
SEED = 0
N_ROUNDS = 10
N_PEOPLE = [10, 20, 40]

# ---- search windows, from simple to complex --------------------------------------------------

COMPONENTS = [10, 20, 30, 40, 50, 70, 100, 150]
DIRECTIONS = [5, 7, 9, 12, 15, 19, 25, 30]  # and all
PUSH = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6]
TRACE = [0, 0.1, 0.3, 1, 3]
# Blends with whitening. Without it (weight 1) and with whitening only (0) are methods of their own
BLEND = [0.1, 0.25, 0.5, 0.75]
BLENDED_PUSH = [0.001, 0.003, 0.01, 0.1, 0.6]

SVM = [
    ClassifierSettings("svm", C=C, gamma=gamma)
    for gamma, C in product([None, 0.3, 0.5, 1, 2, 4], [0.3, 1, 3, 10, 30])
]
# With 1 photo per person, every SVM gives the same answers as the closest photo
CLASSIFIERS = {
    1: [ClassifierSettings("knn", k=1), ClassifierSettings("svm", C=1)],
    2: [ClassifierSettings("knn", k=1), *SVM],
    5: [ClassifierSettings("knn", k=k) for k in (1, 3, 5)] + SVM,
    10: [ClassifierSettings("knn", k=k) for k in (1, 3, 5, 7, 9)] + SVM,
}


def feature_window(n_people: int, n_photos: int) -> list[FeatureSettings]:
    components = [n for n in COMPONENTS if n < n_people * n_photos]
    lda = [
        FeatureSettings("lda", n, directions)
        for n in components
        for directions in lda_directions(n, n_people)
    ]
    lmnn = [
        FeatureSettings("lmnn", n, push=push, trace=trace)
        for n, push, trace in product(components, PUSH, TRACE)
    ]
    blended_lda = [
        FeatureSettings("blended lda", n, directions, blend=weight)
        for n in components
        for directions in lda_directions(n, n_people)
        for weight in BLEND
    ]
    blended_lmnn = [
        FeatureSettings("blended lmnn", n, push=push, trace=0, blend=weight)
        for n, push, weight in product(components, BLENDED_PUSH, BLEND)
    ]
    whitened = [FeatureSettings("whitened", n) for n in components]
    return [
        FeatureSettings("pixels"),
        *whitened,
        *lda,
        *lmnn,
        *blended_lda,
        *blended_lmnn,
    ]


def lda_directions(n_components: int, n_people: int) -> list[int]:
    most = min(n_components, n_people - 1)
    return [n for n in DIRECTIONS if n < most] + [most]


# ---- running ---------------------------------------------------------------------------------


def list_tasks(n_people: int, n_photos: int) -> list[Task]:
    return [
        Task(features, n_people, n_photos, fold, SEED, N_ROUNDS)
        for features in feature_window(n_people, n_photos)
        for fold in range(N_FOLDS)
    ]


def result_file(n_people: int, n_photos: int) -> Path:
    return RESULTS / f"{n_people}x{n_photos}.jsonl"


def load_current(n_people: int, n_photos: int) -> list[Result]:
    """Load the results whose training photos are still the ones we would draw today."""
    return [
        result
        for result in load(result_file(n_people, n_photos))
        if result.training_files
        == file_names(split_fold(development_faces(), result.task)[0])
    ]


def run(task: Task) -> Result:
    return run_task(task, development_faces(), CLASSIFIERS)


def expected_cost(task: Task) -> tuple:
    features = task.features
    return features.push or 0, task.n_people * (features.n_components or 0)


def run_missing(tasks: list[Task], n_jobs: int) -> None:
    """Run the tasks without a saved result, and save each one as soon as it is done."""
    sizes = {(task.n_people, task.n_photos) for task in tasks}
    done = {result.task for size in sizes for result in load_current(*size)}
    missing = [task for task in tasks if task not in done]
    missing.sort(key=expected_cost, reverse=True)  # no slow fits left over at the end
    print(
        f"{len(tasks) - len(missing)} models saved, {len(missing)} to run", flush=True
    )

    start = time.perf_counter()
    results = Parallel(n_jobs, return_as="generator_unordered")(
        delayed(run)(task) for task in missing
    )
    for number, result in enumerate(results, 1):
        save(result, result_file(result.task.n_people, result.task.n_photos))
        if number % 100 == 0 or number == len(missing):
            minutes = (time.perf_counter() - start) / 60
            print(f"{number}/{len(missing)} in {minutes:.1f} min", flush=True)


# ---- summary ---------------------------------------------------------------------------------


def settings_text(settings: FeatureSettings | ClassifierSettings) -> str:
    used = {
        name: value for name, value in asdict(settings).items() if value is not None
    }
    return " ".join([used.pop("method"), *(f"{k}={v}" for k, v in used.items())])


def at_edge(chosen: Selected, n_people: int, n_photos: int) -> list[str]:
    """Return the chosen parameters that could lie further out than their window."""
    features, classifier = chosen.features, chosen.classifier
    window = feature_window(n_people, n_photos)
    edges = []
    for settings, candidates in (
        (features, window),
        (classifier, CLASSIFIERS[chosen.n_enrolled]),
    ):
        for name, value in asdict(settings).items():
            if name == "method" or value is None:
                continue
            values = {
                getattr(candidate, name)
                for candidate in candidates
                if candidate.method == settings.method
            } - {None}
            if len(values) > 1 and value in (min(values), max(values)):
                edges.append(name)

    # these cannot go further
    limits = {
        "trace": features.trace == 0,
        "k": classifier.k == 1,
        "n_directions": features.n_directions == n_people - 1,
        "blend": True,
    }
    return [name for name in edges if not limits.get(name)]


def outcome(result: Result) -> str:
    if result.collapsed:
        return "collapsed"
    return "converged" if result.converged else "not converged"


def report(n_people: int, n_photos: int) -> None:
    """Select the best settings, save them and print them."""
    tasks = list_tasks(n_people, n_photos)
    file = result_file(n_people, n_photos)
    results = load_current(n_people, n_photos)
    selected = select(results, tasks, CLASSIFIERS)
    file.with_name(f"{file.stem}_selected.json").write_text(
        json.dumps([asdict(chosen) for chosen in selected], indent=1)
    )

    print(f"\n{n_people} training people, {n_photos} photos each")
    for chosen in selected:
        edges = at_edge(chosen, n_people, n_photos)
        print(
            f"  {chosen.n_enrolled:2} enrolled  {100 * chosen.mean_accuracy:4.1f}%  "
            f"{settings_text(chosen.features)} | {settings_text(chosen.classifier)}"
            + (f"  <- at the edge: {', '.join(edges)}" if edges else "")
        )
    current = set(tasks)
    for method in ("lmnn", "blended lmnn"):
        counts = Counter(
            outcome(r)
            for r in results
            if r.task in current and r.task.features.method == method
        )
        print(f"  {method} fits: {dict(counts)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--photos", type=int, default=20, help="per training person")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    run_missing([t for n in N_PEOPLE for t in list_tasks(n, args.photos)], args.jobs)
    for n_people in N_PEOPLE:
        report(n_people, args.photos)


if __name__ == "__main__":
    main()
