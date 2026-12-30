"""Learn the frozen settings on several draws of development people, and score them on new people.

A `Trial` is one fit. All methods of a draw get the same training photos, groups, enrolled and
scored photos, so they can be compared in pairs. The new people are the test people, or in a dry
run some of the development people.
"""

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from functools import cache
from math import ceil
from pathlib import Path
from statistics import fmean

import numpy as np

from metric_transfer.data import (
    Face,
    by_person,
    count_test_photos,
    draw_enrolment,
    draw_training_faces,
    load_test_faces,
    shuffled,
    split_people,
)
from metric_transfer.experiment import (
    N_REDRAWS,
    ClassifierSettings,
    FeatureSettings,
    Score,
    Selected,
    development_faces,
    file_names,
    leave_one_out_accuracy,
    load,
    load_selected,
    parse_score,
)
from metric_transfer.features import FeatureMap, LmnnCollapsed, fit_whitened
from metric_transfer.recognition import accuracy_per_person

N_TRAINING_PHOTOS = 20  # per training person
MAX_GROUP_SIZE = 12  # as many candidates as in tuning
N_DRY_RUN_PEOPLE = 20
FIGURE_SETTINGS = ["selected", "by_components", "by_blend", "by_blend_fixed"]

# What to score with one feature map: numbers of enrolled photos and classifiers
Recognisers = list[tuple[int, ClassifierSettings]]


# ---- people and settings ---------------------------------------------------------------------


@cache
def load_faces(people: str) -> tuple[list[Face], list[Face]]:
    """Return the faces to learn from and those of the new people, once per process."""
    if people == "test":
        return development_faces(), load_test_faces()
    return split_for_dry_run(development_faces(), count_test_photos())


def split_for_dry_run(
    faces: list[Face], photo_counts: list[int]
) -> tuple[list[Face], list[Face]]:
    """Let some development people play the new ones, with as few photos as test people have."""
    rng = np.random.default_rng(0)
    people = by_person(faces)
    names = set(shuffled(list(people), rng)[:N_DRY_RUN_PEOPLE])
    new = [
        face
        for name in sorted(names)
        for face in shuffled(people[name], rng)[: rng.choice(photo_counts)]
    ]
    return [face for face in faces if face.person not in names], new


def frozen_settings(n_people: int, summary: Path) -> dict[FeatureSettings, Recognisers]:
    """Return everything the figures need, each once, as chosen in tuning."""
    settings = defaultdict(dict)  # a dict as an ordered set
    for name in FIGURE_SETTINGS:
        path = summary / f"{n_people}x{N_TRAINING_PHOTOS}_{name}.json"
        for chosen in load_selected(path):
            settings[chosen.features][chosen.n_enrolled, chosen.classifier] = None
    return {features: list(recognisers) for features, recognisers in settings.items()}


# ---- running one trial -----------------------------------------------------------------------


@dataclass(frozen=True)
class Trial:
    features: FeatureSettings
    n_people: int
    draw: int
    n_rounds: int


@dataclass(frozen=True)
class TrialResult:
    trial: Trial
    photos: str  # fingerprint of the training photos and the photos of the new people
    seconds: float
    collapsed: bool
    converged: bool | None  # only for LMNN, None if it collapsed
    known_accuracy: float  # leave-one-out on the training photos
    scores: list[Score]


def draw_training(faces: list[Face], trial: Trial) -> list[Face]:
    return draw_training_faces(faces, trial.n_people, N_TRAINING_PHOTOS, trial.draw)


def fingerprint(training: list[Face], new: list[Face]) -> str:
    names = json.dumps([file_names(training), file_names(new)])
    return hashlib.sha256(names.encode()).hexdigest()


def run_trial(
    trial: Trial, development: list[Face], new: list[Face], recognisers: Recognisers
) -> TrialResult:
    start = time.perf_counter()
    training = draw_training(development, trial)
    photos = fingerprint(training, new)
    feature_map, collapsed = fit_or_count_as_zero(trial.features, training)
    scores = score_rounds(feature_map.transform(new), recognisers, trial)
    lmnn = feature_map.lmnn
    return TrialResult(
        trial,
        photos,
        time.perf_counter() - start,
        collapsed,
        converged=lmnn.converged if lmnn else None,
        known_accuracy=leave_one_out_accuracy(feature_map.transform(training)),
        scores=scores,
    )


def fit_or_count_as_zero(
    features: FeatureSettings, faces: list[Face]
) -> tuple[FeatureMap, bool]:
    """Fit, and count a collapsed LMNN as M_learned = 0 instead of leaving it out.

    Plain LMNN then guesses, blended LMNN keeps its whitened part.
    """
    try:
        return features.fit(faces), False
    except LmnnCollapsed:
        whitened = fit_whitened(faces, features.n_components)
        weight = 1 if features.blend is None else features.blend
        return replace(whitened, L=np.sqrt(1 - weight) * whitened.L), True


def draw_rounds(
    new: list[Face], trial: Trial
) -> Iterator[tuple[int, list[list[Face]]]]:
    """Yield a seed and new groups of people for every round. No two draws share a round."""
    n_groups = ceil(len(by_person(new)) / MAX_GROUP_SIZE)
    for number in range(trial.n_rounds):
        seed = 1000 * trial.draw + number
        yield seed, split_people(new, n_groups, seed)


def score_rounds(
    new: list[Face], recognisers: Recognisers, trial: Trial
) -> list[Score]:
    """Recognise everyone within their group, and average over the rounds."""
    accuracies = {recogniser: defaultdict(list) for recogniser in recognisers}
    for seed, groups in draw_rounds(new, trial):
        for group in groups:
            for n_enrolled, classifier in recognisers:
                recognitions = classifier.recognise(
                    *draw_enrolment(group, n_enrolled, seed)
                )
                for person, accuracy in accuracy_per_person(recognitions).items():
                    accuracies[n_enrolled, classifier][person].append(accuracy)
    return [
        Score(n_enrolled, classifier, {p: fmean(people[p]) for p in sorted(people)})
        for (n_enrolled, classifier), people in accuracies.items()
    ]


# ---- saved trials ----------------------------------------------------------------------------


def parse_trial(saved: dict) -> TrialResult:
    features = FeatureSettings(**saved["trial"]["features"])
    trial = Trial(**saved["trial"] | {"features": features})
    scores = [parse_score(score) for score in saved["scores"]]
    return TrialResult(**saved | {"trial": trial, "scores": scores})


def load_finished(
    path: Path,
    trials: dict[Trial, Recognisers],
    development: list[Face],
    new: list[Face],
) -> dict[Trial, TrialResult]:
    """Load the results that still have the photos and all the scores we would make today."""

    @cache
    def expected_photos(n_people: int, draw: int) -> str:
        training = draw_training_faces(development, n_people, N_TRAINING_PHOTOS, draw)
        return fingerprint(training, new)

    return {
        result.trial: result
        for result in load(path, parse_trial)
        if result.trial in trials
        and result.photos == expected_photos(result.trial.n_people, result.trial.draw)
        and {(score.n_enrolled, score.classifier) for score in result.scores}
        == set(trials[result.trial])
    }


# ---- results ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class FinalResult:
    """One frozen setting on the new people. The figures use it like a `Selected`."""

    n_enrolled: int
    features: FeatureSettings
    classifier: ClassifierSettings
    accuracy: list[list[float]]  # one row per draw, one column per new person
    known_accuracy: float  # leave-one-out on the training photos, mean over the draws
    unconverged_draws: list[int]
    collapsed_draws: list[int]

    @property
    def mean_accuracy(self) -> float:
        return float(np.mean(self.accuracy))

    def interval(self) -> tuple[float, float]:
        return bootstrap_draws_and_people(np.array(self.accuracy))

    def gain_over(self, other: "FinalResult") -> tuple[float, tuple[float, float]]:
        """Return the mean difference in the same draws and people, and its interval."""
        gains = np.array(self.accuracy) - np.array(other.accuracy)
        return float(gains.mean()), bootstrap_draws_and_people(gains)


def bootstrap_draws_and_people(table: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """Return an approximate 95% interval of the mean of a table of draws x people.

    Picks whole rows and whole columns with repeats: a lucky metric is better for everyone, and an
    easy person is easy for every metric.
    """
    rng = np.random.default_rng(seed)
    rows, columns = (
        rng.multinomial(n, np.full(n, 1 / n), size=N_REDRAWS) for n in table.shape
    )
    means = ((rows @ table) * columns).sum(axis=1) / table.size
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def collect(results: list[TrialResult]) -> list[FinalResult]:
    """Put the draws of every setting together. Needs all draws of all settings."""
    fits = defaultdict(list)
    tables = defaultdict(list)
    for result in sorted(results, key=lambda result: result.trial.draw):
        features = result.trial.features
        fits[features].append(result)
        for score in result.scores:
            row = [round(accuracy, 4) for accuracy in score.accuracy.values()]
            tables[score.n_enrolled, features, score.classifier].append(row)
    return [
        FinalResult(
            n_enrolled,
            features,
            classifier,
            table,
            fmean(fit.known_accuracy for fit in fits[features]),
            [fit.trial.draw for fit in fits[features] if fit.converged is False],
            [fit.trial.draw for fit in fits[features] if fit.collapsed],
        )
        for (n_enrolled, features, classifier), table in tables.items()
    ]


def save_tested(tested: list[FinalResult], path: Path) -> None:
    path.write_text(json.dumps([asdict(t) for t in tested], separators=(",", ":")))


def load_tested(path: Path, frozen: list[Selected]) -> list[FinalResult]:
    """Return the test results of these frozen settings, in the same order."""
    tested = {}
    for saved in json.loads(path.read_text()):
        saved["features"] = FeatureSettings(**saved["features"])
        saved["classifier"] = ClassifierSettings(**saved["classifier"])
        result = FinalResult(**saved)
        tested[result.n_enrolled, result.features, result.classifier] = result
    return [tested[s.n_enrolled, s.features, s.classifier] for s in frozen]
