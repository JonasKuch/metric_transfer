"""The final test: learn the frozen settings on several draws, and score them on new people.

Usage: uv run python scripts/test.py [--people development|test] [--draws 20] [--rounds 20]

By default a dry run, in which 20 development people play the new ones. `--people test` uses the
81 test people. That happens once, after everything is fixed.

Appends every finished fit to results/test/ (or results/dry_run/), which git ignores, and continues
from there if it is started again. Shows no accuracies before all fits are done. Then writes the
results of every setting to results/test_summary/ (or results/dry_run/summary/).
"""

import argparse
import time
from pathlib import Path

from joblib import Parallel, delayed

from metric_transfer.experiment import save
from metric_transfer.final_test import (
    N_TRAINING_PHOTOS,
    Recognisers,
    Trial,
    TrialResult,
    collect,
    frozen_settings,
    load_faces,
    load_finished,
    run_trial,
    save_tested,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
FOLDERS = {  # every fit, summary
    "development": (RESULTS / "dry_run", RESULTS / "dry_run" / "summary"),
    "test": (RESULTS / "test", RESULTS / "test_summary"),
}
N_PEOPLE = [10, 20, 40]


def list_trials(n_people: int, n_draws: int, n_rounds: int) -> dict[Trial, Recognisers]:
    settings = frozen_settings(n_people, RESULTS / "summary")
    return {
        Trial(features, n_people, draw, n_rounds): recognisers
        for draw in range(n_draws)
        for features, recognisers in settings.items()
    }


def run(trial: Trial, recognisers: Recognisers, people: str) -> TrialResult:
    return run_trial(trial, *load_faces(people), recognisers)


def expected_cost(trial: Trial) -> tuple:
    features = trial.features
    return features.push or 0, trial.n_people * (features.n_components or 0)


def run_missing(
    trials: dict[Trial, Recognisers], path: Path, people: str, n_jobs: int
) -> None:
    """Run the trials without a saved result, and save each one as soon as it is done."""
    done = load_finished(path, trials, *load_faces(people))
    missing = [trial for trial in trials if trial not in done]
    missing.sort(key=expected_cost, reverse=True)  # no slow fits left over at the end
    print(f"{path.stem}: {len(done)} fits saved, {len(missing)} to run", flush=True)

    start = time.perf_counter()
    results = Parallel(n_jobs, return_as="generator_unordered")(
        delayed(run)(trial, trials[trial], people) for trial in missing
    )
    for number, result in enumerate(results, 1):
        save(result, path)
        if number % 50 == 0 or number == len(missing):
            minutes = (time.perf_counter() - start) / 60
            print(f"{number}/{len(missing)} in {minutes:.1f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--people", choices=FOLDERS, default="development")
    parser.add_argument("--sizes", type=int, nargs="+", default=N_PEOPLE)
    parser.add_argument("--draws", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()

    fits, summary = FOLDERS[args.people]
    for folder in (fits, summary):
        folder.mkdir(parents=True, exist_ok=True)

    plans = {n: list_trials(n, args.draws, args.rounds) for n in args.sizes}
    paths = {n: fits / f"{n}x{N_TRAINING_PHOTOS}.jsonl" for n in args.sizes}
    for n, trials in plans.items():
        run_missing(trials, paths[n], args.people, args.jobs)

    # only now, so that nobody can look at a part and then decide whether to go on
    for n, trials in plans.items():
        finished = load_finished(paths[n], trials, *load_faces(args.people))
        if finished.keys() != trials.keys():
            raise RuntimeError(f"{len(trials) - len(finished)} fits are missing.")
        save_tested(
            collect([finished[trial] for trial in trials]),
            summary / f"{paths[n].stem}.json",
        )
    print(f"All fits are done, results in {summary}")


if __name__ == "__main__":
    main()
