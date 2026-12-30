"""Load the LFW photos and split them by person.

Every photo is one `Face`. All draws take a seed and depend on nothing else.
"""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PHOTO_DIR = DATA_DIR / "lfw_home" / "lfw_funneled"

MIN_DEVELOPMENT_PHOTOS = 20
MAX_ENROLLED = 10
TEST_PHOTOS = range(MAX_ENROLLED + 1, MIN_DEVELOPMENT_PHOTOS)  # at least one to score

FACE_BOX = (78, 70, 172, 195)  # left, top, right, bottom: scikit-learn's LFW crop
IMAGE_SHAPE = (62, 47)  # height, width


@dataclass(frozen=True, eq=False)
class Face:
    """One photo and everything we know about it."""

    person: str
    file: Path
    x: np.ndarray  # normalised pixels, or features after a feature map


def to_arrays(faces: list[Face]) -> tuple[np.ndarray, np.ndarray]:
    """Return X with one photo per row, and y with the person on each photo."""
    return np.stack([face.x for face in faces]), np.array(
        [face.person for face in faces]
    )


# ---- loading ---------------------------------------------------------------------------------


def photo_files() -> dict[str, list[Path]]:
    """Return the files of every person, without opening any photo."""
    if not PHOTO_DIR.exists():
        download()
    folders = sorted(folder for folder in PHOTO_DIR.iterdir() if folder.is_dir())
    return {
        folder.name.replace("_", " "): sorted(folder.glob("*.jpg"))
        for folder in folders
    }


def download() -> None:
    # scikit-learn also opens the photos it returns, so ask for development people only
    fetch_lfw_people(data_home=DATA_DIR, min_faces_per_person=MIN_DEVELOPMENT_PHOTOS)


def crop_and_shrink(photo: Image.Image) -> np.ndarray:
    """Return the grey face, with the same pixels as scikit-learn's `fetch_lfw_people`."""
    height, width = IMAGE_SHAPE
    face = photo.crop(FACE_BOX).resize((width, height))
    return (np.asarray(face, dtype=np.float32) / 255).mean(axis=2)


def normalise(image: np.ndarray) -> np.ndarray:
    """Remove the brightness and contrast of one photo."""
    image = image.astype(np.float64)
    return (image - image.mean()) / image.std()


def load_face(person: str, file: Path) -> Face:
    with Image.open(file) as photo:
        return Face(person, file, normalise(crop_and_shrink(photo)).ravel())


def load_development_faces() -> list[Face]:
    """Load all photos of the people used for tuning and for learning the metric."""
    return [
        load_face(person, file)
        for person, files in photo_files().items()
        if len(files) >= MIN_DEVELOPMENT_PHOTOS
        for file in files
    ]


def load_test_faces() -> list[Face]:
    """Load all photos of the test people. Only for the final test, which runs once."""
    return [
        load_face(person, file)
        for person, files in photo_files().items()
        if len(files) in TEST_PHOTOS
        for file in files
    ]


def count_test_photos() -> list[int]:
    """Return the number of photos of every test person, without opening any."""
    return [len(files) for files in photo_files().values() if len(files) in TEST_PHOTOS]


# ---- splitting and drawing -------------------------------------------------------------------


def by_person(faces: list[Face]) -> dict[str, list[Face]]:
    """Group the faces by person, sorted so that the input order does not matter."""
    people = defaultdict(list)
    for face in sorted(faces, key=lambda face: (face.person, face.file)):
        people[face.person].append(face)
    return people


def shuffled(items: list, rng: np.random.Generator) -> list:
    return [items[i] for i in rng.permutation(len(items))]


def split_people(faces: list[Face], n_groups: int, seed: int) -> list[list[Face]]:
    """Split into groups of almost equally many people. Nobody is in two groups."""
    people = by_person(faces)
    names = shuffled(list(people), np.random.default_rng(seed))
    return [
        [face for name in names[group::n_groups] for face in people[name]]
        for group in range(n_groups)
    ]


def draw_training_faces(
    faces: list[Face], n_people: int, n_photos: int, seed: int
) -> list[Face]:
    """Draw the same number of photos from each of `n_people` random people.

    With the same seed, smaller training sets are contained in larger ones.
    """
    people = by_person(faces)
    if len(people) < n_people or min(map(len, people.values())) < n_photos:
        raise ValueError(f"Cannot draw {n_people} people with {n_photos} photos each.")
    rng = np.random.default_rng(seed)
    names = shuffled(list(people), rng)[:n_people]
    return [face for name in names for face in shuffled(people[name], rng)[:n_photos]]


def draw_enrolment(
    faces: list[Face], n_enrolled: int, seed: int
) -> tuple[list[Face], list[Face]]:
    """Return the enrolled photos of every person, and the photos to recognise.

    `MAX_ENROLLED` photos per person are always set aside, so with the same seed the photos to
    recognise are the same for every `n_enrolled`.
    """
    rng = np.random.default_rng(seed)
    enrolled, scored = [], []
    for photos in by_person(faces).values():
        photos = shuffled(photos, rng)
        enrolled += photos[:n_enrolled]
        scored += photos[MAX_ENROLLED:]
    return enrolled, scored
