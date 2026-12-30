"""Learn one model, score it on new people, save the result, and select the best settings.

A `Task` says which model to learn and from whom. The people and photos only depend on its fold,
size and seed, never on the method, so all methods are compared on the same photos.
"""

import json
import os
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from functools import cache
from math import fsum
from pathlib import Path
from statistics import fmean

import numpy as np

from metric_transfer.data import (
    Face,
    draw_enrolment,
    draw_training_faces,
    load_development_faces,
    split_people,
)
from metric_transfer.features import (
    FeatureMap,
    LmnnCollapsed,
    blend,
    fit_lda,
    fit_lmnn,
    fit_pixels,
    fit_whitened,
)
from metric_transfer.recognition import (
    Recognition,
    accuracy_per_person,
    recognise_knn,
    recognise_leave_one_out,
    recognise_svm,
)

N_FOLDS = 5


# ---- settings --------------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSettings:
    method: str  # pixels, whitened, lda, lmnn, blended lda or blended lmnn
    n_components: int | None = None
    n_directions: int | None = None
    push: float | None = None
    trace: float | None = None
    blend: float | None = None  # weight of the learned metric, the rest is whitening

    def fit(self, faces: list[Face]) -> FeatureMap:
        match self.method:
            case "pixels":
                return fit_pixels(faces)
            case "whitened":
                return fit_whitened(faces, self.n_components)
            case "lda":
                return fit_lda(faces, self.n_components, self.n_directions)
            case "lmnn":
                return fit_lmnn(faces, self.n_components, self.push, self.trace)
            case "blended lda" | "blended lmnn":
                method = self.method.removeprefix("blended ")
                learned = replace(self, method=method, blend=None).fit(faces)
                return blend(
                    fit_whitened(faces, self.n_components), learned, self.blend
                )
        raise ValueError(f"Unknown method {self.method}.")


@dataclass(frozen=True)
class ClassifierSettings:
    method: str  # knn or svm
    k: int | None = None
    C: float | None = None
    gamma: float | None = None  # None for a linear SVM

    def recognise(self, enrolled: list[Face], scored: list[Face]) -> list[Recognition]:
        match self.method:
            case "knn":
                return recognise_knn(enrolled, scored, self.k)
            case "svm":
                return recognise_svm(enrolled, scored, self.C, self.gamma)
        raise ValueError(f"Unknown method {self.method}.")


# The classifiers to try for each number of enrolled photos
Classifiers = dict[int, list[ClassifierSettings]]


@dataclass(frozen=True)
class Task:
    features: FeatureSettings
    n_people: int
    n_photos: int
    fold: int
    seed: int
    n_rounds: int


# ---- running one task ------------------------------------------------------------------------


@dataclass(frozen=True)
class Score:
    n_enrolled: int
    classifier: ClassifierSettings
    accuracy: dict[str, float]  # per new person, averaged over the rounds


@dataclass(frozen=True)
class Result:
    task: Task
    training_files: list[str]
    seconds: float
    collapsed: bool = False
    known_accuracy: float | None = None  # leave-one-out on the training photos
    new_accuracy: float | None = None  # leave-one-out on the validation photos
    converged: bool | None = None  # only for LMNN, like losses
    losses: list[float] = field(default_factory=list)
    scores: list[Score] = field(default_factory=list)


@cache
def development_faces() -> list[Face]:
    """Load the photos once per process."""
    return load_development_faces()


def split_fold(faces: list[Face], task: Task) -> tuple[list[Face], list[Face]]:
    """Return the training faces, and all faces of the new people of this fold."""
    folds = split_people(faces, N_FOLDS, task.seed)
    new = folds.pop(task.fold)
    others = [face for fold in folds for face in fold]
    training = draw_training_faces(
        others, task.n_people, task.n_photos, task.seed + task.fold
    )
    return training, new


def file_names(faces: list[Face]) -> list[str]:
    return [face.file.name for face in faces]


def leave_one_out_accuracy(faces: list[Face]) -> float:
    return float(
        np.mean(list(accuracy_per_person(recognise_leave_one_out(faces)).values()))
    )


def run_task(task: Task, faces: list[Face], classifiers: Classifiers) -> Result:
    """Learn the feature map once, then try all classifiers on the new people."""
    start = time.perf_counter()
    training, new = split_fold(faces, task)
    try:
        feature_map = task.features.fit(training)
    except LmnnCollapsed:
        seconds = time.perf_counter() - start
        return Result(task, file_names(training), seconds, collapsed=True)

    new = feature_map.transform(new)
    scores = [
        score
        for n_enrolled, settings in classifiers.items()
        for score in score_classifiers(new, n_enrolled, settings, task)
    ]
    lmnn = feature_map.lmnn
    return Result(
        task,
        file_names(training),
        seconds=time.perf_counter() - start,
        known_accuracy=leave_one_out_accuracy(feature_map.transform(training)),
        new_accuracy=leave_one_out_accuracy(new),
        converged=lmnn.converged if lmnn else None,
        losses=lmnn.losses if lmnn else [],
        scores=scores,
    )


def score_classifiers(
    new: list[Face], n_enrolled: int, settings: list[ClassifierSettings], task: Task
) -> list[Score]:
    """Average every classifier over the same rounds of enrolled photos."""
    rounds = [
        draw_enrolment(new, n_enrolled, task.seed + number)
        for number in range(task.n_rounds)
    ]
    scores = []
    for classifier in settings:
        accuracies = [
            accuracy_per_person(classifier.recognise(enrolled, scored))
            for enrolled, scored in rounds
        ]
        mean = {
            person: float(np.mean([accuracy[person] for accuracy in accuracies]))
            for person in accuracies[0]
        }
        scores.append(Score(n_enrolled, classifier, mean))
    return scores


# ---- saving ----------------------------------------------------------------------------------


def save(result, path: Path) -> None:
    """Append the result, any dataclass, as one line of JSON."""
    with path.open("a") as file:
        file.write(json.dumps(asdict(result)) + "\n")


def parse_score(saved: dict) -> Score:
    return Score(**saved | {"classifier": ClassifierSettings(**saved["classifier"])})


def parse(saved: dict) -> Result:
    features = FeatureSettings(**saved["task"]["features"])
    task = Task(**saved["task"] | {"features": features})
    scores = [parse_score(score) for score in saved["scores"]]
    return Result(**saved | {"task": task, "scores": scores})


def load(path: Path, parse: Callable = parse) -> list:
    """Load all results. A last line cut off by an interruption is removed from the file."""
    if not path.exists():
        return []
    content = path.read_bytes()
    complete = content.rfind(b"\n") + 1
    if complete < len(content):
        os.truncate(path, complete)
    return [parse(json.loads(line)) for line in content[:complete].splitlines()]


# ---- selection -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Selected:
    """The best settings of one method, for one number of enrolled photos."""

    n_enrolled: int
    features: FeatureSettings
    classifier: ClassifierSettings
    accuracy: dict[str, float]  # per validation person, over all folds
    known_accuracy: float  # leave-one-out on the training photos, mean over the folds
    unconverged_folds: list[int]  # only LMNN can have some

    @property
    def mean_accuracy(self) -> float:
        # fsum does not depend on the order, so equal settings tie exactly
        return fsum(self.accuracy.values()) / len(self.accuracy)

    def interval(self) -> tuple[float, float]:
        return bootstrap_interval(list(self.accuracy.values()))

    def gain_over(self, other: "Selected") -> tuple[float, tuple[float, float]]:
        """Return the mean difference per person, and its interval."""
        assert self.accuracy.keys() == other.accuracy.keys()
        gains = [
            self.accuracy[person] - other.accuracy[person] for person in other.accuracy
        ]
        return fmean(gains), bootstrap_interval(gains)


def load_selected(path: Path) -> list[Selected]:
    return [
        Selected(
            **saved
            | {
                "features": FeatureSettings(**saved["features"]),
                "classifier": ClassifierSettings(**saved["classifier"]),
            }
        )
        for saved in json.loads(path.read_text())
    ]


def select(
    results: list[Result], tasks: list[Task], classifiers: Classifiers
) -> list[Selected]:
    """Return the best settings of every method, from the results of exactly these tasks.

    Every validation person counts the same. Settings that collapse in any fold are left out.
    Ties go to the first setting in the order of `tasks` and `classifiers`.
    """
    expected = set(tasks)
    results = [result for result in results if result.task in expected]
    check_complete(results, tasks, classifiers)

    fits = defaultdict(list)  # one per fold
    accuracy = defaultdict(dict)  # one accuracy per person, collected over the folds
    for result in results:
        fits[result.task.features].append(result)
        for score in result.scores:
            key = result.task.features, score.n_enrolled, score.classifier
            accuracy[key] |= score.accuracy

    best = {}
    for n_enrolled, settings in classifiers.items():
        for features in dict.fromkeys(task.features for task in tasks):
            folds = fits[features]
            if any(fit.collapsed for fit in folds):
                continue
            known_accuracy = fmean(fit.known_accuracy for fit in folds)
            unconverged = sorted(f.task.fold for f in folds if f.converged is False)
            for classifier in settings:
                candidate = Selected(
                    n_enrolled,
                    features,
                    classifier,
                    accuracy[features, n_enrolled, classifier],
                    known_accuracy,
                    unconverged,
                )
                method = n_enrolled, features.method, classifier.method
                if (
                    method not in best
                    or candidate.mean_accuracy > best[method].mean_accuracy
                ):
                    best[method] = candidate
    return list(best.values())


def check_complete(
    results: list[Result], tasks: list[Task], classifiers: Classifiers
) -> None:
    if len(results) != len(tasks) or len({r.task for r in results}) != len(tasks):
        raise ValueError(
            f"Expected one result for each of {len(tasks)} tasks, got {len(results)}."
        )
    expected = {(n, classifier) for n in classifiers for classifier in classifiers[n]}
    for result in results:
        tried = {(score.n_enrolled, score.classifier) for score in result.scores}
        if not result.collapsed and not expected <= tried:
            raise ValueError(f"Classifiers are missing in the result of {result.task}.")


# ---- error bars ------------------------------------------------------------------------------

N_REDRAWS = 10_000


def bootstrap_interval(values: list[float], seed: int = 0) -> tuple[float, float]:
    """Return the 95% interval of the mean if we had other people, from one value per person."""
    rng = np.random.default_rng(seed)
    redraws = rng.choice(values, size=(N_REDRAWS, len(values)))
    low, high = np.percentile(redraws.mean(axis=1), [2.5, 97.5])
    return float(low), float(high)
