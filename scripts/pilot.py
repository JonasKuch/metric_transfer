"""Pilot: tune every method the same way and compare them on new people.

Nested cross-validation over the 62 development people. The 81 test people are never loaded.

- outer split: ~50 people to learn the metric, ~12 new people to score the tuned methods
- inner split: the ~50 people are split again (~40 / ~10) to choose the parameters

Usage: uv run python scripts/pilot.py [--jobs 6] [--smoke | --extension | --rank]
Writes results/pilot/scores.json (all settings) and results/pilot/lmnn_fits.json (convergence).
--extension runs EXTENSION, the values beyond the edges of the first grid. It appends every finished
step to results/pilot/extension.jsonl, and continues from there if it is started again.
--rank does the same for RANK, LMNN with a limited number of directions (results/pilot/rank.jsonl).
"""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import KFold
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
N_PHOTOS = [1, 2, 5, 10]  # enrolled photos per new person
N_DRAWS = 10  # random choices of the enrolled photos

# ---- parameter grids -------------------------------------------------------------------------
FEATURES = (
    [("pixels", {})]
    + [("whitened", {"pcs": p}) for p in (10, 20, 30, 40, 50, 70, 100, 150, 200, 300)]
    + [
        ("lda", {"pcs": p, "directions": r})
        for p, r in product((50, 100, 150, 200, 300), (10, 20, 30, None))
    ]
    + [
        ("lmnn", {"pcs": p, "push": w})
        for p, w in product((50, 100, 150, 200), (0.1, 0.3, 0.5, 0.7))
    ]
)
# LMNN preferred the lowest push weight and few PCs, so go lower; same extra PCs for LDA
EXTENSION = [
    ("lmnn", {"pcs": p, "push": w})
    for p, w in product((20, 30, 50, 70, 100, 150), (0.003, 0.01, 0.03, 0.1))
] + [
    ("lda", {"pcs": p, "directions": r})
    for p, r in product((20, 30, 50, 70, 100, 150), (5, 10, 15, 20, 30, None))
    if r is None or r < p
]
EXTENSION = [f for f in EXTENSION if f not in FEATURES]
# LMNN with r directions: L trained as an r x d matrix, or trained in full and then cut to its r
# strongest directions
RANK = [
    (name, {"pcs": p, "push": w, "directions": r})
    for name in ("lmnn_lowrank", "lmnn_cut")
    for p, w, r in product((50, 70), (0.003, 0.01, 0.03, 0.1), (10, 15, 20, 30))
]
KNN = {1: [1], 2: [1], 5: [1, 3, 5], 10: [1, 3, 5, 7, 10]}
SVM = [("linear", C, None) for C in (0.1, 1, 10, 100)] + [
    ("rbf", C, g) for C, g in product((0.1, 1, 10, 100), (0.3, 1, 3))
]
LMNN_TARGETS = 3


# ---- data ------------------------------------------------------------------------------------
def load_development_people(seed=0):
    """People with at least 20 photos, at most 50 each; every photo standardised on its own."""
    lfw = fetch_lfw_people(
        data_home=str(ROOT / "data"), min_faces_per_person=20, resize=0.5
    )
    rng = np.random.default_rng(seed)
    keep = np.concatenate(
        [
            rng.permutation(np.flatnonzero(lfw.target == p))[:50]
            for p in np.unique(lfw.target)
        ]
    )
    X = lfw.data[keep].astype(np.float64)
    X -= X.mean(1, keepdims=True)
    return X / X.std(1, keepdims=True), lfw.target[keep]


def split_people(y, n_splits, seed):
    people = np.unique(y)
    for _, new in KFold(n_splits, shuffle=True, random_state=seed).split(people):
        is_new = np.isin(y, people[new])
        yield np.flatnonzero(~is_new), np.flatnonzero(is_new)


# ---- metrics: each returns a function photos -> features ---------------------------------------
def squared_distances(A, B):
    return np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1)[None] - 2 * A @ B.T, 0)


def fit_lmnn(X, y, push, rank=None, max_iter=2000):
    """LMNN with an r x d matrix L (square if rank is None), started at the first r PCs."""
    n, d = X.shape
    r = rank or d
    other = y[:, None] != y[None]
    D = squared_distances(X, X)
    D[other] = np.inf
    np.fill_diagonal(D, np.inf)
    targets = np.argsort(D, axis=1)[:, :LMNN_TARGETS]
    rows = np.arange(n)

    def objective(flat):
        L = flat.reshape(r, d)
        Z = X @ L.T
        D = squared_distances(Z, Z)
        loss, W = 0.0, np.zeros((n, n))
        for j in targets.T:
            d_target = D[rows, j]
            margin = 1 + d_target[:, None] - D
            active = other & (margin > 0)
            loss += (1 - push) * d_target.sum() + push * margin[active].sum()
            W[rows, j] += (1 - push) + push * active.sum(1)
            W -= push * active
        W = W + W.T
        S = (X.T * W.sum(1) - X.T @ W) @ X
        scale = 1 / (n * LMNN_TARGETS)
        return loss * scale, (2 * scale * L @ S).ravel()

    start = np.eye(r, d).ravel()
    res = minimize(
        objective, start, jac=True, method="L-BFGS-B",
        options={"maxiter": max_iter, "maxfun": 2 * max_iter},
    )  # fmt: skip
    info = {"iterations": int(res.nit), "converged": bool(res.success)}
    info |= {"loss_start": float(objective(start)[0]), "loss_end": float(res.fun)}
    return res.x.reshape(r, d), info


def nn_accuracy(Z, y):
    """Leave-one-out 1-NN accuracy."""
    D = squared_distances(Z, Z)
    np.fill_diagonal(D, np.inf)
    return float((y[D.argmin(1)] == y).mean())


# ---- recognising new people --------------------------------------------------------------------
def knn_predict(D, labels, k):
    """Majority vote of the k closest; ties go to the tied person with the closest photo."""
    nearest = labels[np.argsort(D, axis=1)[:, :k]]
    votes = (nearest[:, :, None] == nearest[:, None, :]).sum(2)
    return nearest[np.arange(len(D)), votes.argmax(1)]  # argmax returns the closest one


def recognise(Z, y, seed):
    """Accuracy of every classifier setting, averaged over the draws of enrolled photos."""
    rng = np.random.default_rng(seed)
    D = squared_distances(Z, Z)
    kernels = {("linear", None): Z @ Z.T}
    kernels |= {("rbf", g): np.exp(-g * D) for g in (0.3, 1, 3)}
    scores = {}
    for _ in range(N_DRAWS):
        drawn = [rng.permutation(np.flatnonzero(y == p))[:10] for p in np.unique(y)]
        query = np.setdiff1d(np.arange(len(y)), np.concatenate(drawn))
        for m in N_PHOTOS:
            enrolled = np.concatenate([d[:m] for d in drawn])
            for k in KNN[m]:
                pred = knn_predict(D[np.ix_(query, enrolled)], y[enrolled], k)
                scores.setdefault((m, "knn", f"k={k}"), []).append(
                    np.mean(pred == y[query])
                )
            for kernel, C, g in SVM:
                K = kernels[kernel, g]
                svm = SVC(C=C, kernel="precomputed").fit(
                    K[np.ix_(enrolled, enrolled)], y[enrolled]
                )
                pred = svm.predict(K[np.ix_(query, enrolled)])
                name = f"{kernel} C={C}" + (f" gamma={g}" if g else "")
                scores.setdefault((m, "svm", name), []).append(
                    np.mean(pred == y[query])
                )
    return {key: float(np.mean(v)) for key, v in scores.items()}


def run(X, y, metric_idx, new_idx, feature, outer, inner):
    """Learn one feature map on metric_idx, then score all classifiers on new_idx."""
    name, params = feature
    A, ya, T, yt = X[metric_idx], y[metric_idx], X[new_idx], y[new_idx]
    start, info = time.time(), {}
    if name == "pixels":
        ZA, ZT = A - A.mean(0), T - A.mean(0)
    else:
        pca = PCA(params["pcs"], whiten=True, random_state=0).fit(A)
        ZA, ZT = pca.transform(A), pca.transform(T)
        if name == "lda":  # LDA does not depend on the whitening
            lda = LinearDiscriminantAnalysis(n_components=params["directions"]).fit(
                ZA, ya
            )
            ZA, ZT = lda.transform(ZA), lda.transform(ZT)
        if name.startswith("lmnn"):
            rank = params["directions"] if name == "lmnn_lowrank" else None
            L, info = fit_lmnn(ZA, ya, params["push"], rank)
            if name == "lmnn_cut":
                _, s, Vt = np.linalg.svd(L)
                L = (s[:, None] * Vt)[: params["directions"]]
            ZA, ZT = ZA @ L.T, ZT @ L.T
            info |= {
                "acc_known_people": nn_accuracy(ZA, ya),
                "acc_new_people": nn_accuracy(ZT, yt),
            }
    scale = np.sqrt(
        ZA.var(0).sum()
    )  # so that C and gamma mean the same for all features
    info["seconds"] = time.time() - start
    scores = recognise(
        ZT / scale, yt, seed=1000 * outer + (inner if inner is not None else 99)
    )
    common = {"outer": outer, "inner": inner, "feature": name, "params": params}
    rows = [
        common | {"photos": m, "classifier": c, "setting": s, "acc": a}
        for (m, c, s), a in scores.items()
    ]
    return rows, common | info


def run_saving(X, y, splits, jobs, grid, filename):
    path = ROOT / "results" / "pilot" / filename
    step = lambda o, i, name, params: json.dumps([o, i, name, params])
    done = set()
    if path.exists():
        infos = [json.loads(line)["info"] for line in path.read_text().splitlines()]
        done = {step(d["outer"], d["inner"], d["feature"], d["params"]) for d in infos}
    tasks = [
        (s, f) for f in grid[::-1] for s in splits if step(s[2], s[3], *f) not in done
    ]
    print(f"{len(done)} steps done before, {len(tasks)} to run", flush=True)
    start = time.time()
    results = Parallel(n_jobs=jobs, return_as="generator_unordered")(
        delayed(run)(X, y, a, b, f, o, i) for (a, b, o, i), f in tasks
    )
    with path.open("a") as file:
        for n, (rows, info) in enumerate(results, 1):
            file.write(json.dumps({"info": info, "rows": rows}) + "\n")
            file.flush()
            if n % 25 == 0 or n == len(tasks):
                print(
                    f"{n}/{len(tasks)} in {(time.time() - start) / 60:.1f} min",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--smoke", action="store_true", help="time a few settings only")
    parser.add_argument(
        "--extension", action="store_true", help="values beyond the first grid"
    )
    parser.add_argument("--rank", action="store_true", help="LMNN with few directions")
    args = parser.parse_args()

    X, y = load_development_people()
    print(f"{len(y)} photos of {len(np.unique(y))} development people", flush=True)
    splits = []
    for o, (metric_idx, new_idx) in enumerate(split_people(y, 5, seed=0)):
        splits.append((metric_idx, new_idx, o, None))
        for i, (a, b) in enumerate(split_people(y[metric_idx], 5, seed=o + 1)):
            assert not set(y[metric_idx[a]]) & (set(y[metric_idx[b]]) | set(y[new_idx]))
            splits.append((metric_idx[a], metric_idx[b], o, i))

    if args.extension:
        run_saving(X, y, splits, args.jobs, EXTENSION, "extension.jsonl")
        return
    if args.rank:
        run_saving(X, y, splits, args.jobs, RANK, "rank.jsonl")
        return

    features = FEATURES
    if args.smoke:
        splits = splits[:1]
        features = [f for f in FEATURES if f[0] != "lmnn"][::7] + [
            ("lmnn", {"pcs": p, "push": w})
            for p, w in ((50, 0.5), (200, 0.1), (200, 0.7))
        ]
    tasks = [(s, f) for f in features[::-1] for s in splits]  # slow LMNN fits first
    start = time.time()
    results = Parallel(n_jobs=args.jobs, verbose=1)(
        delayed(run)(X, y, a, b, f, o, i) for (a, b, o, i), f in tasks
    )
    fits = [info for _, info in results]
    if args.smoke:
        for f in fits:
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in f.items()})
    else:
        out = ROOT / "results" / "pilot"
        out.mkdir(parents=True, exist_ok=True)
        (out / "scores.json").write_text(
            json.dumps([r for rows, _ in results for r in rows])
        )
        fits = [f for f in fits if f["feature"] == "lmnn"]
        (out / "lmnn_fits.json").write_text(json.dumps(fits, indent=1))
    print(f"{len(tasks)} feature maps in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
