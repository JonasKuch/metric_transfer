"""The accuracy figures of the report, for validation and for test results.

`best` and the other arguments hold, for every number of training people, a list of `Selected`
(validation) or `FinalResult` (test). Both have the same fields and methods for what is used here.
"""

from matplotlib.figure import Figure

from metric_transfer.experiment import Selected
from metric_transfer.final_test import FinalResult
from metric_transfer.plots import (
    COLUMN_WIDTH,
    STYLES,
    WIDTH,
    Curve,
    Panel,
    Point,
    Style,
    XAxis,
    plot_panels,
)

Entry = Selected | FinalResult
Entries = dict[int, list[Entry]]  # by number of training people

N_ENROLLED = [1, 2, 5, 10]
CLASSIFIER_NAMES = {"knn": "kNN", "svm": "SVM"}
LEARNED = ("lmnn", "blended lmnn", "lda")
LABELS = {
    "pixels": "pixels",
    "whitened": "whitened",
    "lmnn": "LMNN",
    "blended lmnn": "blended LMNN",
    "lda": "LDA",
    "blended lda": "blended LDA",
}

PHOTOS = XAxis(
    "enrolled photos per new person", {n: str(n) for n in N_ENROLLED}, log=True
)
WEIGHTS = XAxis(
    "blend weight $a$ (0: baseline, 1: learned distance alone)",
    {0: "0", 0.25: "0.25", 0.5: "0.5", 0.75: "0.75", 1: "1"},
)
COMPONENTS = XAxis(
    "number $m$ of whitened PCs", {n: str(n) for n in (10, 50, 100, 150)}
)


# ---- finding results and making points -------------------------------------------------------


def find(
    entries: list[Entry], method: str, classifier: str, n_enrolled: int
) -> list[Entry]:
    """Return all entries of one method, in the order of the file."""
    return [
        entry
        for entry in entries
        if (entry.features.method, entry.classifier.method, entry.n_enrolled)
        == (method, classifier, n_enrolled)
    ]


def find_one(
    entries: list[Entry], method: str, classifier: str, n_enrolled: int
) -> Entry:
    (entry,) = find(entries, method, classifier, n_enrolled)
    return entry


def new_people(x: float, entry: Entry, marked: bool = False) -> Point:
    return Point(x, entry.mean_accuracy, entry.interval(), marked)


def training_people(x: float, entry: Entry) -> Point:
    return Point(x, entry.known_accuracy)


def title(n_people: int) -> str:
    return f"{n_people} training people"


# ---- figures ---------------------------------------------------------------------------------


def curve_label(method: str, classifier: str) -> str:
    """Whitening is preprocessing, so "whitened" is the baseline or the plain SVM."""
    if method == "whitened":
        return {"knn": "baseline", "svm": "SVM"}[classifier]
    if method == "pixels":
        return f"{CLASSIFIER_NAMES[classifier]} on pixels"
    return f"{LABELS[method]} + {CLASSIFIER_NAMES[classifier]}"


def photo_curve(entries: list[Entry], method: str, classifier: str) -> Curve:
    points = [
        new_people(n, find_one(entries, method, classifier, n)) for n in N_ENROLLED
    ]
    return Curve(
        curve_label(method, classifier),
        points,
        STYLES["svm" if (method, classifier) == ("whitened", "svm") else method],
        dashed=classifier == "svm",
    )


def accuracy_by_photos(
    best: Entries,
    learned: tuple[str, ...] = LEARNED,
    svms: tuple[str, ...] = ("pixels", "whitened"),
    row_height: float = 3,
    legend_columns: int = 3,
) -> Figure:
    """The learned distances with kNN, and plain SVMs."""
    panels = [
        Panel(
            title(n),
            "accuracy (%)",
            [photo_curve(entries, m, "knn") for m in ("whitened", *learned)]
            + [photo_curve(entries, m, "svm") for m in svms],
        )
        for n, entries in best.items()
    ]
    return plot_panels([panels], PHOTOS, row_height, legend_columns=legend_columns)


def svm_on_metrics(best: Entries) -> Figure:
    panels = [
        Panel(
            title(n),
            "accuracy (%)",
            [photo_curve(entries, m, "svm") for m in ("whitened", *LEARNED)]
            + [photo_curve(entries, "blended lmnn", "knn")],
        )
        for n, entries in best.items()
    ]
    return plot_panels([panels], PHOTOS, row_height=2.6, legend_columns=3)


def accuracy_by_weight(
    best: Entries,
    by_blend: Entries,
    learned: tuple[str, ...] = ("lmnn", "lda"),
    photos: tuple[int, ...] = (10, 1),
    row_height: float = 2.1,
    width: float = WIDTH,
) -> Figure:
    def curve(n_people: int, method: str, n_enrolled: int) -> Curve:
        whitened = find_one(best[n_people], "whitened", "knn", n_enrolled)
        plain = find_one(best[n_people], method, "knn", n_enrolled)
        blends = find(by_blend[n_people], f"blended {method}", "knn", n_enrolled)
        points = [
            new_people(0, whitened),
            *(new_people(blend.features.blend, blend) for blend in blends),
            new_people(1, plain),
        ]
        return Curve(LABELS[method], points, STYLES[method])

    rows = [
        [
            Panel(
                title(n) if n_enrolled == photos[0] else "",
                "accuracy (%)"
                if len(photos) == 1
                else f"{n_enrolled} enrolled: accuracy (%)",
                [curve(n, method, n_enrolled) for method in learned],
            )
            for n in best
        ]
        for n_enrolled in photos
    ]
    return plot_panels(rows, WEIGHTS, row_height, width)


def accuracy_by_components(
    best: Entries,
    by_components: Entries,
    row_height: float = 2.6,
    width: float = WIDTH,
    legend_columns: int = 4,
) -> Figure:
    """New and training people. A ring marks the settings of `accuracy_by_photos`."""

    def curves(n_people: int, method: str) -> list[Curve]:
        chosen = find_one(best[n_people], method, "knn", 10)
        entries = find(by_components[n_people], method, "knn", 10)
        new = [
            new_people(
                entry.features.n_components, entry, entry.features == chosen.features
            )
            for entry in entries
        ]
        training = [training_people(e.features.n_components, e) for e in entries]
        label = "baseline" if method == "whitened" else LABELS[method]
        style = STYLES[method]
        return [
            Curve(f"{label}, new people", new, style),
            Curve(f"{label}, training people", training, style, dashed=True),
        ]

    panels = [
        Panel(
            title(n),
            "accuracy (%)",
            [curve for method in ("whitened", "lmnn") for curve in curves(n, method)],
        )
        for n in best
    ]
    return plot_panels([panels], COMPONENTS, row_height, width, legend_columns)


def gains(entries: list[Entry], method: str, classifier: str) -> list[Point]:
    """A learned distance with kNN, against a classifier on whitened PCs."""
    return [
        Point(
            n,
            *find_one(entries, method, "knn", n).gain_over(
                find_one(entries, "whitened", classifier, n)
            ),
        )
        for n in N_ENROLLED
    ]


def plot_gains(rows: list[list[Panel]], row_height: float, width: float) -> Figure:
    fig = plot_panels(rows, PHOTOS, row_height, width)
    for ax in fig.axes:
        ax.axhline(0, color="#7a7974", lw=0.8)
    return fig


def gain_over_svm(best: Entries) -> Figure:
    """LMNN and blended LMNN against the SVM: the answer of the report in one column."""
    lines = {  # the last label completes the others, so the legend fits into one row
        10: ("10", Style("#86c5bf", "o")),
        20: ("20", Style("#36918a", "s")),
        40: ("40 training people", Style("#0d4a46", "D")),
    }
    panels = [
        Panel(
            curve_label(method, "knn"),
            "gain over the SVM (points)",
            [
                Curve(label, gains(best[n], method, "svm"), style)
                for n, (label, style) in lines.items()
            ],
        )
        for method in ("lmnn", "blended lmnn")
    ]
    return plot_gains([panels], row_height=2, width=COLUMN_WIDTH)


def paired_gains(best: Entries) -> Figure:
    """Learned distances with kNN, against the baseline (top) and the SVM (bottom)."""

    rows = [
        [
            Panel(
                title(n) if classifier == "knn" else "",
                f"gain over the\n{curve_label('whitened', classifier)} (points)",
                [
                    Curve(
                        curve_label(method, "knn"),
                        gains(entries, method, classifier),
                        STYLES[method],
                    )
                    for method in LEARNED
                ],
            )
            for n, entries in best.items()
        ]
        for classifier in CLASSIFIER_NAMES
    ]
    return plot_gains(rows, row_height=2.1, width=WIDTH)


def accuracy_by_weight_fixed(by_blend_fixed: Entries) -> Figure:
    """Only the blend weight changes, all other settings are the same."""

    def weight(entry: Entry) -> float:
        features = entry.features
        return {"whitened": 0, "lmnn": 1}.get(features.method, features.blend)

    def panel(n_people: int, entries: list[Entry]) -> Panel:
        new = [new_people(weight(entry), entry) for entry in entries]
        training = [training_people(weight(entry), entry) for entry in entries]
        return Panel(
            title(n_people),
            "accuracy (%)",
            [
                Curve("new people", new, STYLES["lmnn"]),
                Curve("training people", training, STYLES["lmnn"], dashed=True),
            ],
        )

    panels = [panel(n, entries) for n, entries in by_blend_fixed.items()]
    return plot_panels([panels], WEIGHTS, row_height=2.4)


# ---- table -----------------------------------------------------------------------------------


def print_table(best: Entries) -> None:
    """Print the accuracy of every method on new people in %."""
    for n_people, entries in best.items():
        photos = "".join(f"{n:>8}" for n in N_ENROLLED)
        print(f"\n{title(n_people):28}{photos}  photos")
        for classifier, name in CLASSIFIER_NAMES.items():
            for method, label in LABELS.items():
                accuracies = "".join(
                    f"{100 * find_one(entries, method, classifier, n).mean_accuracy:8.1f}"
                    for n in N_ENROLLED
                )
                print(f"  {f'{name}, {label}':26}{accuracies}")
