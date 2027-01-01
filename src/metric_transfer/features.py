"""Learn feature maps x -> L (x - mean) from training faces.

Pixels, whitened PCA, LDA, LMNN and their blends only differ in how they choose L. The Euclidean distance between
two mapped photos is the Mahalanobis distance with M = L^T L between the original ones.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import OptimizeResult, minimize
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from metric_transfer.data import Face, to_arrays

N_TARGETS = 3  # photos of the same person that LMNN pulls each photo towards
MAX_ITERATIONS = 2000


# ---- LMNN ------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LmnnFit:
    L: np.ndarray
    losses: list[float]  # at the start, then after every iteration
    converged: bool


class LmnnCollapsed(ValueError):
    """The push weight is so small, or the trace weight so large, that LMNN maps all photos to
    one point."""


def target_neighbours(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return for every row of X the rows of its closest photos of the same person."""
    distances = cdist(X, X, "sqeuclidean")
    distances[y[:, None] != y] = np.inf
    np.fill_diagonal(distances, np.inf)
    return np.argsort(distances, axis=1)[:, :N_TARGETS]


def lmnn_loss(
    L: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    targets: np.ndarray,
    push: float,
    trace: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Return the LMNN loss per photo-target pair plus the penalty, and the gradient in L.

    Pull: squared distance to each target. Push: how far each photo of another person is inside
    the margin, which ends 1 beyond the target. Penalty: trace norm of M = L^T L, which is the sum
    of all squared entries of L.
    """
    Z = X @ L.T
    distances = cdist(Z, Z, "sqeuclidean")
    other_person = y[:, None] != y
    rows = np.arange(len(X))

    loss = 0.0
    weights = np.zeros_like(distances)  # derivative of the loss in each distance
    for target in targets.T:
        to_target = distances[rows, target]
        inside = 1 + to_target[:, None] - distances
        impostor = other_person & (inside > 0)
        loss += (1 - push) * to_target.sum() + push * inside[impostor].sum()
        weights[rows, target] += (1 - push) + push * impostor.sum(axis=1)
        weights -= push * impostor

    # sum_ij w_ij (x_i - x_j)(x_i - x_j)^T, without a loop over pairs
    weights = weights + weights.T
    scatter = (X.T * weights.sum(axis=1) - X.T @ weights) @ X
    loss = loss / targets.size + trace * (L**2).sum()
    gradient = 2 * L @ scatter / targets.size + 2 * trace * L
    return loss, gradient


def learn_lmnn(
    X: np.ndarray,
    y: np.ndarray,
    push: float,
    trace: float = 0.0,
    start: np.ndarray | None = None,
) -> LmnnFit:
    """Minimise the LMNN loss. By default L starts at the Euclidean distance."""
    n_features = X.shape[1]
    targets = target_neighbours(X, y)

    def objective(flat_L: np.ndarray) -> tuple[float, np.ndarray]:
        L = flat_L.reshape(n_features, n_features)
        loss, gradient = lmnn_loss(L, X, y, targets, push, trace)
        return loss, gradient.ravel()

    start = (np.eye(n_features) if start is None else start).ravel()
    losses = [objective(start)[0]]

    def save_loss(intermediate_result: OptimizeResult) -> None:
        losses.append(float(intermediate_result.fun))

    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        callback=save_loss,
        options={"maxiter": MAX_ITERATIONS, "maxfun": 2 * MAX_ITERATIONS},
    )
    loss_of_zero = objective(np.zeros_like(start))[0]
    if result.success and result.fun > (1 - 1e-4) * loss_of_zero:
        raise LmnnCollapsed(f"{push=}, {trace=} maps all photos to one point.")
    return LmnnFit(
        result.x.reshape(n_features, n_features), losses, bool(result.success)
    )


# ---- feature maps ----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class FeatureMap:
    mean: np.ndarray
    L: np.ndarray
    lmnn: LmnnFit | None = None

    def transform(self, faces: list[Face]) -> list[Face]:
        X, _ = to_arrays(faces)
        features = (X - self.mean) @ self.L.T
        return [replace(face, x=x) for face, x in zip(faces, features, strict=True)]


def scaled_map(X: np.ndarray, L: np.ndarray, lmnn: LmnnFit | None = None) -> FeatureMap:
    """Scale L so that the features of X have total variance 1.

    The SVM parameters C and gamma then mean the same for all feature maps.
    """
    mean = X.mean(axis=0)
    total_variance = ((X - mean) @ L.T).var(axis=0).sum()
    return FeatureMap(mean, L / np.sqrt(total_variance), lmnn)


def whitening(X: np.ndarray, n_components: int) -> np.ndarray:
    """Return the L that gives the first principal components variance 1 each."""
    if n_components >= len(X):
        raise ValueError(f"{len(X)} photos have at most {len(X) - 1} components.")
    pca = PCA(n_components, svd_solver="full").fit(X)
    return pca.components_ / np.sqrt(pca.explained_variance_)[:, None]


def fit_pixels(faces: list[Face]) -> FeatureMap:
    X, _ = to_arrays(faces)
    return scaled_map(X, np.eye(X.shape[1]))


def fit_whitened(faces: list[Face], n_components: int) -> FeatureMap:
    X, _ = to_arrays(faces)
    return scaled_map(X, whitening(X, n_components))


def fit_lda(
    faces: list[Face], n_components: int, n_directions: int | None = None
) -> FeatureMap:
    """LDA on the principal components. By default with all directions: people - 1."""
    X, y = to_arrays(faces)
    L_pca = whitening(X, n_components)
    lda = LinearDiscriminantAnalysis(n_components=n_directions)
    lda.fit((X - X.mean(axis=0)) @ L_pca.T, y)
    return scaled_map(X, lda.scalings_[:, :n_directions].T @ L_pca)


def fit_lmnn(
    faces: list[Face], n_components: int, push: float, trace: float = 0.0
) -> FeatureMap:
    """LMNN on the whitened principal components."""
    X, y = to_arrays(faces)
    L_pca = whitening(X, n_components)
    lmnn = learn_lmnn((X - X.mean(axis=0)) @ L_pca.T, y, push, trace)
    return scaled_map(X, lmnn.L @ L_pca, lmnn)


def blend(whitened: FeatureMap, learned: FeatureMap, weight: float) -> FeatureMap:
    """Pull a learned metric towards whitening: (1 - weight) * M_whitened + weight * M_learned.

    Stacking the two L adds up their squared distances. Both maps must come from the same photos.
    """
    L = np.vstack([np.sqrt(1 - weight) * whitened.L, np.sqrt(weight) * learned.L])
    return FeatureMap(whitened.mean, L, learned.lmnn)
