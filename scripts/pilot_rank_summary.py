"""Does LMNN with few directions recognise new people better? Nested scores, as in pilot_summary."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PILOT = Path(__file__).resolve().parents[1] / "results" / "pilot"
rows = json.loads((PILOT / "scores.json").read_text())
infos = []
for name in ("extension.jsonl", "rank.jsonl"):
    for line in (PILOT / name).read_text().splitlines():
        step = json.loads(line)
        rows += step["rows"]
        infos.append(step["info"])
PHOTOS, OUTER = [1, 2, 5, 10], range(5)

inner, outer = defaultdict(list), {}
for r in rows:
    setting = (r["feature"], json.dumps(r["params"]), r["setting"])
    if r["inner"] is None:
        outer[r["classifier"], r["photos"], r["outer"], setting] = r["acc"]
    else:
        inner[r["classifier"], r["photos"], r["outer"], setting].append(r["acc"])

# each family is tuned over all its settings; the LMNN variants may also choose the full metric
FAMILIES = {
    "whitened": ["whitened"],
    "LDA": ["lda"],
    "LMNN full": ["lmnn"],
    "LMNN low-rank": ["lmnn", "lmnn_lowrank"],
    "LMNN cut": ["lmnn", "lmnn_cut"],
}
score, chosen = {}, defaultdict(Counter)
for c in ("knn", "svm"):
    for m in PHOTOS:
        for family, features in FAMILIES.items():
            settings = [
                k[3] for k in outer if k[:3] == (c, m, 0) and k[3][0] in features
            ]
            for o in OUTER:
                best = max(settings, key=lambda s: np.mean(inner[c, m, o, s]))
                score.setdefault((c, m, family), []).append(outer[c, m, o, best])
                chosen[c, m, family]["  ".join(best)] += 1

show = lambda v: f"{100 * np.mean(v):5.1f} ± {100 * np.std(v, ddof=1) / 5**0.5:.1f}"
for c in ("knn", "svm"):
    print(f"\n{c}: nested accuracy on new people (%), 1 / 2 / 5 / 10 photos")
    for family in FAMILIES:
        print(f"  {family:14s}", "  ".join(show(score[c, m, family]) for m in PHOTOS))
    for a, b in (
        ("LMNN low-rank", "LMNN full"),
        ("LMNN cut", "LMNN full"),
        ("LMNN low-rank", "LDA"),
        ("LMNN cut", "LDA"),
    ):
        d = [np.subtract(score[c, m, a], score[c, m, b]) for m in PHOTOS]
        print(f"  {a} - {b}:", "  ".join(f"{show(x)} ({(x > 0).sum()}/5)" for x in d))

print("\nBest accuracy per number of directions (outer splits, %)")
for feature in ("lda", "lmnn_lowrank", "lmnn_cut", "lmnn"):
    for c in ("knn", "svm"):
        for m in PHOTOS:
            best = defaultdict(float)
            for k in {k[3] for k in outer if k[:2] == (c, m) and k[3][0] == feature}:
                p = json.loads(k[1])
                if p["pcs"] in (50, 70):
                    a = np.mean([outer[c, m, o, k] for o in OUTER])
                    best[p.get("directions") or 999] = max(
                        best[p.get("directions") or 999], a
                    )
            line = " ".join(
                f"{'all' if r == 999 else r}:{100 * a:.1f}"
                for r, a in sorted(best.items())
            )
            print(f"  {feature} + {c}, {m} photos:", line)

print("\nChosen settings")
for (c, m, family), count in chosen.items():
    if family in ("LMNN low-rank", "LMNN cut"):
        print(
            f"  {family} + {c}, {m} photos:",
            "; ".join(f"{n}x {s}" for s, n in count.items()),
        )
fits = [i for i in infos if i["feature"].startswith("lmnn_")]
print(f"\nconverged: {sum(i['converged'] for i in fits)}/{len(fits)}")
