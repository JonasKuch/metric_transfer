"""Draw the figures of the report.

The functions only get finished numbers, so validation and test results are drawn the same way.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

WIDTH = 6.5  # inches, the text width of an A4 page
COLUMN_WIDTH = 3.27  # inches, one of the two columns of the report
plt.rcParams.update(
    {
        "font.size": 8,  # readable at these widths
        "axes.titlesize": "medium",
        # a legend with two columns has to fit into one column of the report
        "legend.handlelength": 1.7,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 0.8,
        "legend.borderpad": 0,
    }
)


@dataclass(frozen=True)
class Style:
    """The look of one method, the same in every figure."""

    colour: str
    marker: str


STYLES = {
    "pixels": Style("#7a7974", "x"),
    "whitened": Style("#2a78d6", "o"),
    "svm": Style("#1f1f1d", "o"),
    "lda": Style("#1baf7a", "^"),
    "lmnn": Style("#eb6834", "s"),
    "blended lmnn": Style("#4a3aa7", "D"),
}


@dataclass(frozen=True)
class Point:
    x: float
    accuracy: float
    interval: tuple[float, float] | None = None
    marked: bool = False


@dataclass(frozen=True)
class Curve:
    label: str
    points: list[Point]
    style: Style
    dashed: bool = False


@dataclass(frozen=True)
class Panel:
    title: str
    y_label: str
    curves: list[Curve]


@dataclass(frozen=True)
class XAxis:
    label: str
    ticks: dict[float, str]
    log: bool = False


def plot_panels(
    rows: list[list[Panel]],
    x_axis: XAxis,
    row_height: float,
    width: float = WIDTH,
    legend_columns: int = 4,
) -> Figure:
    """Draw a grid of panels with shared axes and one legend."""
    fig, axes = plt.subplots(
        len(rows),
        len(rows[0]),
        figsize=(width, row_height * len(rows)),
        sharex=True,
        sharey="row",
        squeeze=False,
        layout="constrained",
    )
    for row, panels in zip(axes, rows, strict=True):
        row[0].set_ylabel(panels[0].y_label)
        for ax, panel in zip(row, panels, strict=True):
            plot_accuracy(ax, panel.curves)
            ax.set_title(panel.title)
    if x_axis.log:
        axes[0, 0].set_xscale("log")
    axes[0, 0].set_xticks(list(x_axis.ticks), list(x_axis.ticks.values()))
    axes[0, 0].minorticks_off()
    fig.supxlabel(x_axis.label, fontsize="medium")
    add_legend(fig, axes[0, 0], legend_columns)
    return fig


def plot_accuracy(ax: Axes, curves: list[Curve]) -> None:
    """Draw accuracies in percent. Bars are the intervals, a ring is a marked point."""
    for curve in curves:
        x = [point.x for point in curve.points]
        y = [100 * point.accuracy for point in curve.points]
        colour = curve.style.colour
        ax.plot(
            x,
            y,
            color=colour,
            marker=curve.style.marker,
            markersize=4,
            mfc="white" if curve.dashed else colour,
            lw=1.5,
            ls="--" if curve.dashed else "-",
            label=curve.label,
        )
        for point in curve.points:
            if point.interval:
                low, high = (100 * end for end in point.interval)
                ax.vlines(point.x, low, high, color=colour, lw=1.2, alpha=0.6)
            if point.marked:
                ax.plot(
                    point.x, 100 * point.accuracy, "o", ms=8, mfc="none", mec="black"
                )
    tidy(ax)


def plot_convergence(panels: dict[str, dict[str, list[list[float]]]]) -> Figure:
    """Draw every loss curve relative to its start: one panel per training set size, which
    holds the curves of every method."""
    fig, axes = plt.subplots(
        1, len(panels), figsize=(WIDTH, 2.3), sharey=True, layout="constrained"
    )
    for ax, (title, methods) in zip(axes, panels.items(), strict=True):
        for method, curves in methods.items():
            for number, losses in enumerate(curves):
                ax.plot(
                    [loss / losses[0] for loss in losses],
                    color=STYLES[method].colour,
                    lw=1.2,
                    # one entry in the legend for all curves of a method
                    label="_" if number else method.replace("lmnn", "LMNN"),
                )
        ax.set(title=title, xscale="symlog", xlim=(0, None), yscale="log")
        tidy(ax)
    axes[0].set_ylabel("loss / loss at the start")
    fig.supxlabel("iteration", fontsize="medium")
    add_legend(fig, axes[0], n_columns=2)
    return fig


def tidy(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e3de", lw=0.6)
    ax.set_axisbelow(True)


def add_legend(fig: Figure, ax: Axes, n_columns: int) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside upper center", ncols=n_columns, frameon=False
    )
