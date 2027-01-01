from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from metric_transfer.data import Face, to_arrays
from metric_transfer.features import (
    LmnnCollapsed,
    blend,
    fit_lda,
    fit_lmnn,
    fit_pixels,
    fit_whitened,
    learn_lmnn,
    lmnn_loss,
    target_neighbours,
)

FITS = {
    "pixels": fit_pixels,
    "whitened": lambda faces: fit_whitened(faces, 5),
    "lda": lambda faces: fit_lda(faces, 5, 2),
    "lmnn": lambda faces: fit_lmnn(faces, 5, push=0.1),
    "blended": lambda faces: blend(
        fit_whitened(faces, 5), fit_lda(faces, 5, 2), weight=0.3
    ),
}


def make_faces(people, seed):
    """8 photos per person with 12 numbers each, which overlap between people."""
    rng = np.random.default_rng(seed)
    centres = {person: rng.normal(size=12) for person in people}
    return [
        Face(person, Path(f"{person}_{i}.jpg"), 3 + centre + rng.normal(size=12))
        for person, centre in centres.items()
        for i in range(8)
    ]


@pytest.fixture
def training():
    return make_faces("ABCDE", seed=0)


@pytest.fixture
def new():
    return make_faces("XYZ", seed=1)


@pytest.fixture(params=FITS.values(), ids=FITS.keys())
def fit(request):
    return request.param


def test_target_neighbours_are_the_closest_photos_of_the_same_person():
    X = np.array([[0.0], [1.0], [2.5], [4.5], [9.0], [0.1], [1.1], [2.6], [4.6]])
    y = np.array(["A"] * 5 + ["B"] * 4)
    targets = target_neighbours(X, y)
    assert targets[0].tolist() == [1, 2, 3]
    assert targets[4].tolist() == [3, 2, 1]
    assert targets[5].tolist() == [6, 7, 8]


def test_lmnn_loss_matches_its_definition(training):
    X, y = to_arrays(training)
    L = np.random.default_rng(2).normal(size=(12, 12)) / 5
    targets = target_neighbours(X, y)
    push = 0.3

    def distance(i, j):
        return np.sum((L @ X[i] - L @ X[j]) ** 2)

    pull_loss = push_loss = 0.0
    for i in range(len(X)):
        for j in targets[i]:
            pull_loss += distance(i, j)
            for other in range(len(X)):
                if y[other] != y[i]:
                    push_loss += max(0, 1 + distance(i, j) - distance(i, other))
    assert push_loss > 0

    expected = ((1 - push) * pull_loss + push * push_loss) / (3 * len(X))
    assert lmnn_loss(L, X, y, targets, push)[0] == pytest.approx(expected)


def test_lmnn_gradient_matches_finite_differences(training):
    X, y = to_arrays(training)
    rng = np.random.default_rng(2)
    L = rng.normal(size=(12, 12)) / 5
    targets = target_neighbours(X, y)
    _, gradient = lmnn_loss(L, X, y, targets, 0.3)
    for _ in range(10):
        step = 1e-6 * rng.normal(size=L.shape)
        above = lmnn_loss(L + step, X, y, targets, 0.3)[0]
        below = lmnn_loss(L - step, X, y, targets, 0.3)[0]
        assert above - below == pytest.approx(2 * np.sum(gradient * step), rel=1e-4)


def test_lmnn_lowers_the_loss_and_converges(training):
    X, y = to_arrays(training)
    fit = learn_lmnn(X, y, push=0.1)
    assert fit.converged
    assert fit.losses[-1] < fit.losses[0]
    assert np.all(np.diff(fit.losses) <= 0)
    final_loss, _ = lmnn_loss(fit.L, X, y, target_neighbours(X, y), 0.1)
    assert fit.losses[-1] == pytest.approx(final_loss)


def test_lmnn_reaches_the_same_loss_from_another_start(training):
    X, y = to_arrays(training)
    start = np.random.default_rng(3).normal(size=(X.shape[1], X.shape[1]))
    fit = learn_lmnn(X, y, push=0.1, start=start)
    loss_at_start, _ = lmnn_loss(start, X, y, target_neighbours(X, y), 0.1)
    assert fit.losses[0] == pytest.approx(loss_at_start)
    assert fit.losses[-1] == pytest.approx(learn_lmnn(X, y, 0.1).losses[-1], rel=1e-3)


def test_lmnn_reports_a_collapse(training):
    with pytest.raises(LmnnCollapsed):
        learn_lmnn(*to_arrays(training), push=1e-5)


def test_trace_penalty_is_added_to_the_loss_per_pair(training):
    X, y = to_arrays(training)
    L = np.random.default_rng(2).normal(size=(12, 12)) / 5
    targets = target_neighbours(X, y)
    plain, plain_gradient = lmnn_loss(L, X, y, targets, 0.3)
    loss, gradient = lmnn_loss(L, X, y, targets, 0.3, trace=0.7)
    assert loss == pytest.approx(plain + 0.7 * np.trace(L.T @ L))
    np.testing.assert_allclose(gradient, plain_gradient + 0.7 * 2 * L)


def test_trace_penalty_shrinks_the_metric(training):
    X, y = to_arrays(training)
    plain = learn_lmnn(X, y, push=0.1)
    penalised = learn_lmnn(X, y, push=0.1, trace=0.1)
    assert 0 < np.sum(penalised.L**2) < np.sum(plain.L**2)
    with pytest.raises(LmnnCollapsed):
        learn_lmnn(X, y, push=0.1, trace=1e4)


def test_fit_lmnn_passes_the_trace_weight_on(training):
    default, zero, penalised = (
        fit_lmnn(training, 5, 0.1, *trace).lmnn.L for trace in [(), (0.0,), (0.1,)]
    )
    np.testing.assert_array_equal(default, zero)
    assert np.sum(penalised**2) < np.sum(zero**2)


def test_transform_only_changes_x(fit, training, new):
    before = to_arrays(new)[0]
    features = fit(training).transform(new)
    assert [(f.person, f.file) for f in features] == [(f.person, f.file) for f in new]
    np.testing.assert_array_equal(to_arrays(new)[0], before)


def test_training_features_are_centred_with_total_variance_1(fit, training):
    X, _ = to_arrays(fit(training).transform(training))
    np.testing.assert_allclose(X.mean(axis=0), 0, atol=1e-10)
    assert X.var(axis=0).sum() == pytest.approx(1)


def test_new_faces_use_the_mean_and_scale_of_the_training_faces(fit, training, new):
    feature_map = fit(training)
    together, _ = to_arrays(feature_map.transform(new))
    alone = np.stack([feature_map.transform([face])[0].x for face in new])
    np.testing.assert_allclose(alone, together, atol=1e-12)


@pytest.mark.parametrize("n_directions", [None, 2])
def test_whitening_and_lda_match_scikit_learn(training, new, n_directions):
    X, y = to_arrays(training)
    X_new, _ = to_arrays(new)
    pca = PCA(5, whiten=True, svd_solver="full").fit(X)
    lda = LinearDiscriminantAnalysis(n_components=n_directions)
    lda.fit(pca.transform(X), y)

    def scaled(transform):
        return transform(X_new) / np.sqrt(transform(X).var(axis=0).sum())

    whitened, _ = to_arrays(fit_whitened(training, 5).transform(new))
    np.testing.assert_allclose(whitened, scaled(pca.transform), atol=1e-10)
    directions, _ = to_arrays(fit_lda(training, 5, n_directions).transform(new))
    expected = scaled(lambda photos: lda.transform(pca.transform(photos)))
    np.testing.assert_allclose(directions, expected, atol=1e-10)


def test_too_many_components_raise_an_error(training):
    with pytest.raises(ValueError, match="at most 9 components"):
        fit_whitened(training[:10], 10)


@pytest.mark.parametrize("weight", [0, 0.3, 1])
def test_blend_averages_the_squared_distances(training, new, weight):
    def distances(feature_map):
        return pdist(to_arrays(feature_map.transform(new))[0], "sqeuclidean")

    whitened, learned = fit_whitened(training, 5), fit_lmnn(training, 5, push=0.1)
    blended = blend(whitened, learned, weight)
    expected = (1 - weight) * distances(whitened) + weight * distances(learned)
    np.testing.assert_allclose(distances(blended), expected)
    assert blended.lmnn is learned.lmnn
