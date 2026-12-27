"""Recognise the person on a photo by comparing it with enrolled photos.

All functions take faces that were already transformed by a feature map.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.svm import SVC

from metric_transfer.data import Face, to_arrays


@dataclass(frozen=True, eq=False)
class Recognition:
    """A scored photo and the person we think it shows."""

    face: Face
    predicted: str


def recognitions(faces: list[Face], predicted: np.ndarray) -> list[Recognition]:
    return [
        Recognition(face, str(name))
        for face, name in zip(faces, predicted, strict=True)
    ]


def recognise_knn(
    enrolled: list[Face], scored: list[Face], k: int
) -> list[Recognition]:
    """Majority vote of the k closest enrolled photos. Ties go to the closest photo."""
    X, y = to_arrays(enrolled)
    X_scored, _ = to_arrays(scored)
    closest = np.argsort(cdist(X_scored, X, "sqeuclidean"), axis=1)[:, :k]
    names = y[closest]
    votes = (names[:, :, None] == names[:, None, :]).sum(axis=2)
    winner = votes.argmax(axis=1)  # the first maximum, so the closest of tied photos
    return recognitions(scored, names[np.arange(len(scored)), winner])


def recognise_svm(
    enrolled: list[Face], scored: list[Face], C: float, gamma: float | None = None
) -> list[Recognition]:
    """SVM trained on the enrolled photos: linear without gamma, RBF with gamma."""
    X, y = to_arrays(enrolled)
    X_scored, _ = to_arrays(scored)
    svm = SVC(C=C, kernel="linear") if gamma is None else SVC(C=C, gamma=gamma)
    return recognitions(scored, svm.fit(X, y).predict(X_scored))


def recognise_leave_one_out(faces: list[Face]) -> list[Recognition]:
    """Give every photo the person on its closest other photo."""
    X, y = to_arrays(faces)
    distances = cdist(X, X, "sqeuclidean")
    np.fill_diagonal(distances, np.inf)
    return recognitions(faces, y[distances.argmin(axis=1)])


def accuracy_per_person(recognitions: list[Recognition]) -> dict[str, float]:
    """Return the share of recognised photos of every person."""
    correct = defaultdict(list)
    for recognition in recognitions:
        person = recognition.face.person
        correct[person].append(recognition.predicted == person)
    return {person: float(np.mean(values)) for person, values in correct.items()}
