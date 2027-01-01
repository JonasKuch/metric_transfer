import matplotlib
import matplotlib.pyplot as plt
import pytest

from metric_transfer.plots import (
    COLUMN_WIDTH,
    STYLES,
    Curve,
    Panel,
    Point,
    XAxis,
    plot_convergence,
    plot_panels,
)

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_panels_show_accuracies_in_percent_with_and_without_intervals():
    new = Curve(
        "new",
        [Point(1, 0.2, (0.1, 0.3)), Point(10, 0.5, (0.4, 0.6), marked=True)],
        STYLES["lda"],
    )
    training = Curve("training", [Point(1, 0.7), Point(10, 1.0)], STYLES["lda"], True)
    panels = [Panel(f"{n} people", "accuracy (%)", [new, training]) for n in (10, 20)]
    fig = plot_panels([panels], XAxis("photos", {1: "1", 10: "10"}, log=True), 2)

    assert [ax.get_title() for ax in fig.axes] == ["10 people", "20 people"]
    lines = {line.get_label(): line for line in fig.axes[0].lines}
    assert list(lines["new"].get_ydata()) == [20, 50]
    assert list(lines["training"].get_ydata()) == [70, 100]
    assert len(fig.axes[0].collections) == 2  # one bar per interval
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "new",
        "training",
    ]


def test_legend_of_four_curves_fits_into_one_column():
    labels = [
        f"{m}, {who} people"
        for m in ("baseline", "LMNN")
        for who in ("new", "training")
    ]
    curves = [Curve(label, [Point(1, 0.5)], STYLES["lmnn"]) for label in labels]
    axis = XAxis("photos", {1: "1"})
    fig = plot_panels(
        [[Panel("", "", curves)]], axis, 2, COLUMN_WIDTH, legend_columns=2
    )
    fig.canvas.draw()

    legend = fig.legends[0].get_window_extent()
    assert fig.bbox.x0 <= legend.x0 and legend.x1 <= fig.bbox.x1


def test_convergence_is_relative_to_the_start():
    curves = {"lmnn": [[8, 4, 2], [5, 5]], "blended lmnn": [[4, 1]]}
    fig = plot_convergence({"10 people": curves, "20 people": curves})
    assert list(fig.axes[0].lines[0].get_ydata()) == [1, 0.5, 0.25]
    assert len(fig.axes[1].lines) == 3
    assert [text.get_text() for text in fig.legends[0].get_texts()] == [
        "LMNN",
        "blended LMNN",
    ]
