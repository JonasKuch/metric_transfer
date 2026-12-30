"""The claims of STORYLINE.md and the rules that judge them, fixed before the final test.

See plans/step_5_test.md. Every case is a paired difference with its 95% interval.
"""

from collections.abc import Callable
from dataclasses import dataclass

from metric_transfer.figures import N_ENROLLED, Entries, Entry, find, find_one

MARGIN = 0.03  # differences below 3 points count as small

Interval = tuple[float, float]
Rule = Callable[[Interval], str]


# ---- rules -----------------------------------------------------------------------------------


def ahead(interval: Interval) -> str:
    low, high = interval
    if low > 0:
        return "holds"
    return "contradicted" if high < 0 else "open"


def behind(interval: Interval) -> str:
    low, high = interval
    return ahead((-high, -low))


def level(interval: Interval) -> str:
    """No clear difference is not enough: the whole interval has to be small."""
    low, high = interval
    if low > 0 or high < 0:
        return "contradicted"
    return "holds" if -MARGIN < low and high < MARGIN else "open"


def not_better(interval: Interval) -> str:
    low, high = interval
    if low > 0:
        return "contradicted"
    return "holds" if high < MARGIN else "open"


def overall(verdicts: list[str]) -> str:
    if "contradicted" in verdicts:
        return "contradicted"
    if "open" not in verdicts:
        return "holds"
    return "holds in part" if "holds" in verdicts else "open"


# ---- claims ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Case:
    name: str
    gain: float
    interval: Interval
    verdict: str


@dataclass(frozen=True)
class Claim:
    row: str  # in STORYLINE.md
    text: str
    cases: list[Case]
    better_in_training: bool | None = None  # only claimed for overfitting

    @property
    def verdict(self) -> str:
        if self.better_in_training is False:
            return "contradicted"
        return overall([case.verdict for case in self.cases])


def judge(name: str, entry: Entry, baseline: Entry, rule: Rule) -> Case:
    gain, interval = entry.gain_over(baseline)
    return Case(name, gain, interval, rule(interval))


def check_claims(
    best: Entries, by_components: Entries, by_blend_fixed: Entries
) -> list[Claim]:
    def compare(
        method: str,
        baseline: str,
        sizes: list[int],
        photos: list[int],
        rule: Rule,
        classifier: str = "knn",
    ) -> list[Case]:
        """Judge a method with kNN against a baseline, for all these sizes and photos."""
        return [
            judge(
                f"{method} - {baseline} + {classifier}, {n} people, {m} photos",
                find_one(best[n], method, "knn", m),
                find_one(best[n], baseline, classifier, m),
                rule,
            )
            for n in sizes
            for m in photos
        ]

    def against_svm(n_people: int, photos: list[int], rule: Rule) -> list[Case]:
        return compare("blended lmnn", "whitened", [n_people], photos, rule, "svm")

    lmnn = {
        entry.features.n_components: entry
        for entry in find(by_components[10], "lmnn", "knn", 10)
    }
    control = find_one(by_blend_fixed[10], "lmnn", "knn", 10)
    everywhere = [10, 20, 40], N_ENROLLED

    return [
        Claim(
            "8, main",
            "40 people: blended LMNN is ahead of the SVM with 1 and 2 photos",
            against_svm(40, [1, 2], ahead),
        ),
        Claim("8", "40 people: level with 5 photos", against_svm(40, [5], level)),
        Claim("8", "40 people: behind with 10 photos", against_svm(40, [10], behind)),
        Claim(
            "8",
            "10 people: ahead of the SVM for 1 photo only",
            against_svm(10, [1], ahead) + against_svm(10, [2, 5, 10], not_better),
        ),
        Claim(
            "2",
            "40 people: LMNN and LDA are ahead of whitening",
            compare("lmnn", "whitened", [40], N_ENROLLED, ahead)
            + compare("lda", "whitened", [40], N_ENROLLED, ahead),
        ),
        Claim(
            "3",
            "10 people: LMNN is worse with 150 than with 30 PCs, but better in training",
            [judge("LMNN, 150 - 30 PCs, 10 photos", lmnn[150], lmnn[30], behind)],
            better_in_training=lmnn[150].known_accuracy > lmnn[30].known_accuracy,
        ),
        Claim(
            "3, control",
            "10 people: also with settings that converged in tuning (100 PCs, push 0.1)",
            [judge("LMNN, 100 - 30 PCs, 10 photos", control, lmnn[30], behind)],
        ),
        Claim(
            "3",
            "10 people: LMNN is not better than whitening from 2 photos on",
            compare("lmnn", "whitened", [10], [2, 5, 10], not_better),
        ),
        Claim(
            "3",
            "10 people: LDA is behind whitening with 10 photos",
            compare("lda", "whitened", [10], [10], behind),
        ),
        Claim(
            "7",
            "Blended LMNN is ahead of LMNN and of whitening everywhere",
            compare("blended lmnn", "lmnn", *everywhere, ahead)
            + compare("blended lmnn", "whitened", *everywhere, ahead),
        ),
        Claim(
            "side result",
            "10 people: LMNN is ahead of LDA from 2 photos on",
            compare("lmnn", "lda", [10], [2, 5, 10], ahead),
        ),
        Claim(
            "side result",
            "20 and 40 people: LMNN and LDA are level",
            compare("lmnn", "lda", [20, 40], N_ENROLLED, level),
        ),
        Claim(
            "side result",
            "Blended LMNN and blended LDA are level everywhere",
            compare("blended lmnn", "blended lda", *everywhere, level),
        ),
    ]


def print_claims(claims: list[Claim]) -> None:
    """Print every claim with all its cases, in points."""
    for claim in claims:
        print(f"\nRow {claim.row}: {claim.text}  ->  {claim.verdict.upper()}")
        for case in claim.cases:
            low, high = (100 * end for end in case.interval)
            print(
                f"  {case.name:58}{100 * case.gain:+6.1f}  [{low:+5.1f}, {high:+5.1f}]"
                f"  {case.verdict}"
            )
        if claim.better_in_training is not None:
            print(f"  better on the training people: {claim.better_in_training}")
