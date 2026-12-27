from pathlib import Path

import numpy as np
import pytest

from metric_transfer.data import Face
from metric_transfer.recognition import (
    Recognition,
    accuracy_per_person,
    recognise_knn,
    recognise_leave_one_out,
    recognise_svm,
)


def face(person, *x):
    return Face(person, Path(f"{person}_{x}.jpg"), np.array(x, dtype=float))


def predicted(recognitions):
    return [recognition.predicted for recognition in recognitions]


@pytest.mark.parametrize(
    ("k", "winner"),
    [
        (1, "A"),
        (2, "A"),  # A and B have one vote each, A is closer
        (3, "B"),  # B has two of three votes
        (4, "B"),  # A, B, B, C
        (5, "B"),  # B and C have two votes each, B is closer
    ],
)
def test_knn_takes_the_majority_and_ties_go_to_the_closest_photo(k, winner):
    enrolled = [face("C", 5), face("B", 3), face("A", 1), face("C", 4), face("B", 2)]
    assert predicted(recognise_knn(enrolled, [face("?", 0)], k)) == [winner]


@pytest.mark.parametrize("gamma", [None, 1.0])
@pytest.mark.parametrize("n_enrolled", [1, 3])
def test_svm_recognises_well_separated_people(gamma, n_enrolled):
    centres = {"A": (0, 0), "B": (3, 0), "C": (0, 3)}
    enrolled = [
        face(person, x + 0.1 * i, y)
        for person, (x, y) in centres.items()
        for i in range(n_enrolled)
    ]
    scored = [face(person, x, y + 0.2) for person, (x, y) in centres.items()]
    result = recognise_svm(enrolled, scored, C=10, gamma=gamma)
    assert predicted(result) == ["A", "B", "C"]
    assert [recognition.face for recognition in result] == scored


def test_leave_one_out_never_matches_a_photo_to_itself():
    faces = [face("A", 0), face("B", 1), face("B", 3)]
    assert predicted(recognise_leave_one_out(faces)) == ["B", "A", "B"]


def test_every_person_counts_the_same():
    many = [Recognition(face("A", i), "A") for i in range(9)]
    accuracies = accuracy_per_person([*many, Recognition(face("B", 0), "A")])
    assert accuracies == {"A": 1.0, "B": 0.0}
    assert np.mean(list(accuracies.values())) == 0.5
