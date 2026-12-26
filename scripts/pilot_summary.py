"""Summarise results/pilot: choose the parameters on the inner splits, score on the outer ones."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PILOT = Path(__file__).resolve().parents[1] / "results" / "pilot"
rows = json.loads((PILOT / "scores.json").read_text())
fits = json.loads((PILOT / "lmnn_fits.json").read_text())
for line in (PILOT / "extension.jsonl").read_text().splitlines():
    step = json.loads(line)
    rows += step["rows"]
    if step["info"]["feature"] == "lmnn":
        fits.append(step["info"])
PHOTOS, OUTER = [1, 2, 5, 10], range(5)
METHODS = [
    (f, c) for c in ("knn", "svm") for f in ("pixels", "whitened", "lda", "lmnn")
]

inner, outer = defaultdict(list), {}
for r in rows:
    setting = (json.dumps(r["params"]), r["setting"])
    key = (r["feature"], r["classifier"], r["photos"], r["outer"], setting)
    if r["inner"] is None:
        outer[key] = r["acc"]
    else:
        inner[key].append(r["acc"])

nested, chosen, final = {}, {}, {}
for f, c in METHODS:
    for m in PHOTOS:
        settings = [k[4] for k in outer if k[:4] == (f, c, m, 0)]
        for o in OUTER:
            best = max(settings, key=lambda s: np.mean(inner[f, c, m, o, s]))
            chosen[f, c, m, o] = best
            nested.setdefault((f, c, m), []).append(outer[f, c, m, o, best])
        # setting a final fit would use: best average over the 5 outer splits (all 62 people)
        final[f, c, m] = max(
            settings, key=lambda s: np.mean([outer[f, c, m, o, s] for o in OUTER])
        )


def mean_se(v):
    return f"{100 * np.mean(v):5.1f} ± {100 * np.std(v, ddof=1) / len(v) ** 0.5:.1f}"


print("NESTED accuracy on new people (%, mean ± SE over 5 outer splits)")
for f, c in METHODS:
    print(f"{f + ' + ' + c:16s}", "  ".join(mean_se(nested[f, c, m]) for m in PHOTOS))

print("\nPAIRED differences (points, mean ± SE, splits won)")
for a, b in [
    (("lmnn", "svm"), ("lda", "svm")), (("lmnn", "svm"), ("whitened", "svm")),
    (("lda", "svm"), ("whitened", "svm")), (("lmnn", "svm"), ("lmnn", "knn")),
    (("lmnn", "knn"), ("whitened", "svm")), (("lmnn", "knn"), ("lda", "knn")),
    (("lmnn", "knn"), ("whitened", "knn")), (("whitened", "svm"), ("pixels", "svm")),
]:  # fmt: skip
    d = [np.subtract(nested[*a, m], nested[*b, m]) for m in PHOTOS]
    print(
        f"{'+'.join(a):13s} - {'+'.join(b):13s}",
        "  ".join(f"{mean_se(x)} ({(x > 0).sum()}/5)" for x in d),
    )

print(
    "\nCHOSEN settings: inner choice per outer split | best on all development people"
)
for f, c in METHODS:
    for m in PHOTOS:
        count = Counter(chosen[f, c, m, o] for o in OUTER)
        text = "; ".join(f"{n}x {p} {s}" for (p, s), n in count.most_common())
        print(f"{f}+{c} m={m}: {text} | {' '.join(final[f, c, m])}")

print("\nPCs CURVE (outer splits, best other settings per point, %)")
for f in ("whitened", "lda", "lmnn"):
    pcs = sorted({json.loads(k[4][0])["pcs"] for k in outer if k[0] == f})
    for c in ("knn", "svm"):
        for m in PHOTOS:
            line = []
            for p in pcs:
                s = {
                    k[4]
                    for k in outer
                    if k[:3] == (f, c, m) and json.loads(k[4][0])["pcs"] == p
                }
                line.append(
                    max(np.mean([outer[f, c, m, o, x] for o in OUTER]) for x in s)
                )
            print(
                f"{f}+{c} m={m}",
                " ".join(f"{p}:{100 * a:.1f}" for p, a in zip(pcs, line)),
            )

print("\nLMNN and LDA GRID (mean over outer splits, best classifier setting, %)")
for f, name in (("lmnn", "push"), ("lda", "directions")):
    grid = [json.loads(p) for p in {k[4][0] for k in outer if k[0] == f}]
    order = lambda v: 999 if v is None else v
    pcs, values = (
        sorted({g["pcs"] for g in grid}),
        sorted({g[name] for g in grid}, key=order),
    )
    for c in ("knn", "svm"):
        for m in PHOTOS:
            print(f"{f}+{c} m={m}, columns {name} = {values}")
            for p in pcs:
                cells = []
                for v in values:
                    s = {
                        k[4]
                        for k in outer
                        if k[:3] == (f, c, m)
                        and k[4][0] == json.dumps({"pcs": p, name: v})
                    }
                    a = [np.mean([outer[f, c, m, o, x] for o in OUTER]) for x in s]
                    cells.append(f"{100 * max(a):5.1f}" if a else "    -")
                print(f"  pcs {p:3d}", " ".join(cells))

print("\nLMNN fits")
groups = defaultdict(list)
for x in fits:
    groups[x["params"]["pcs"], x["params"]["push"]].append(x)
for k, g in sorted(groups.items()):
    out = [x for x in g if x["inner"] is None]
    print(
        f"pcs={k[0]} push={k[1]}: converged {sum(x['converged'] for x in g)}/{len(g)}, "
        f"median iterations {np.median([x['iterations'] for x in g]):.0f}, "
        f"median {np.median([x['seconds'] for x in g]):.0f}s, 1-NN leave-one-out "
        f"known {np.mean([x['acc_known_people'] for x in out]):.3f} new {np.mean([x['acc_new_people'] for x in out]):.3f}"
    )
