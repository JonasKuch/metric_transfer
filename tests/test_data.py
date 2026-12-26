from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from sklearn.datasets import fetch_lfw_people

from metric_transfer.data import (
    DATA_DIR,
    PHOTO_DIR,
    Face,
    by_person,
    crop_and_shrink,
    draw_enrolment,
    draw_training_faces,
    load_development_faces,
    normalise,
    photo_files,
    split_people,
    to_arrays,
)

needs_photos = pytest.mark.skipif(
    not PHOTO_DIR.exists(), reason="LFW is not downloaded"
)


@pytest.fixture
def faces():
    """12 people with 11 to 22 photos each."""
    return [
        Face(f"person {p}", Path(f"{p}_{i}.jpg"), np.array([p, i]))
        for p in range(12)
        for i in range(11 + p)
    ]


def files(faces):
    return {face.file for face in faces}


def test_split_people_puts_everyone_in_exactly_one_group(faces):
    groups = split_people(faces, 5, seed=0)
    names = [name for group in groups for name in by_person(group)]
    assert sorted(names) == sorted(by_person(faces))
    assert sorted(len(by_person(group)) for group in groups) == [2, 2, 2, 3, 3]
    assert sum(map(len, groups)) == len(faces)


def test_training_set_is_balanced(faces):
    training = draw_training_faces(faces, n_people=6, n_photos=8, seed=0)
    assert [len(photos) for photos in by_person(training).values()] == [8] * 6
    assert len(files(training)) == 48


def test_smaller_training_sets_are_inside_larger_ones(faces):
    small = draw_training_faces(faces, n_people=3, n_photos=4, seed=0)
    large = draw_training_faces(faces, n_people=9, n_photos=11, seed=0)
    assert files(small) < files(large)


@pytest.mark.parametrize(("n_people", "n_photos"), [(13, 5), (5, 12)])
def test_training_set_needs_enough_people_and_photos(faces, n_people, n_photos):
    with pytest.raises(ValueError):
        draw_training_faces(faces, n_people, n_photos, seed=0)


def test_enrolled_and_scored_photos_never_overlap(faces):
    rounds = {m: draw_enrolment(faces, m, seed=0) for m in (1, 2, 5, 10)}
    for m, (enrolled, scored) in rounds.items():
        assert [len(photos) for photos in by_person(enrolled).values()] == [m] * 12
        assert not files(enrolled) & files(scored)
        assert files(scored) == files(rounds[1][1])
    assert (
        files(rounds[1][0])
        < files(rounds[2][0])
        < files(rounds[5][0])
        < files(rounds[10][0])
    )
    assert files(rounds[10][0]) | files(rounds[10][1]) == files(faces)


@pytest.mark.parametrize(
    "draw",
    [
        lambda faces, seed: split_people(faces, 5, seed)[0],
        lambda faces, seed: draw_training_faces(faces, 4, 5, seed),
        lambda faces, seed: draw_enrolment(faces, 5, seed)[0],
    ],
)
def test_draws_depend_only_on_the_seed(faces, draw):
    assert [f.file for f in draw(faces, 0)] == [f.file for f in draw(faces[::-1], 0)]
    assert files(draw(faces, 0)) != files(draw(faces, 1))


def test_to_arrays_keeps_photos_and_names_together(faces):
    X, y = to_arrays(faces)
    assert all(name == f"person {x[0]}" for x, name in zip(X, y, strict=True))


def test_normalise_removes_brightness_and_contrast():
    image = np.random.default_rng(0).random((62, 47))
    normalised = normalise(image)
    assert normalised.mean() == pytest.approx(0)
    assert normalised.std() == pytest.approx(1)
    np.testing.assert_allclose(normalise(0.5 * image + 0.2), normalised)


@needs_photos
def test_development_and_test_people():
    counts = {person: len(files) for person, files in photo_files().items()}
    development = by_person(load_development_faces())
    assert {person: len(photos) for person, photos in development.items()} == {
        person: n for person, n in counts.items() if n >= 20
    }
    assert (len(development), sum(map(len, development.values()))) == (62, 3023)
    assert sum(11 <= n <= 19 for n in counts.values()) == 81


@needs_photos
def test_photos_are_the_same_as_in_scikit_learn():
    paths = [
        file for files in photo_files().values() if len(files) >= 20 for file in files
    ]
    ours = np.stack([crop_and_shrink(Image.open(path)) for path in paths])
    order = np.random.RandomState(42).permutation(
        len(paths)
    )  # scikit-learn shuffles like this
    theirs = fetch_lfw_people(data_home=DATA_DIR, min_faces_per_person=20).images
    np.testing.assert_allclose(ours[order], theirs, atol=1e-6)
