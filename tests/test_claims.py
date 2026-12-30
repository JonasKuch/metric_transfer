from pathlib import Path

import pytest

from metric_transfer.claims import (
    Case,
    Claim,
    ahead,
    behind,
    check_claims,
    level,
    not_better,
    overall,
)
from metric_transfer.experiment import load_selected

ABOVE, BELOW = (0.01, 0.02), (-0.02, -0.01)
SMALL, WIDE = (-0.01, 0.02), (-0.01, 0.04)


@pytest.mark.parametrize(
    ("rule", "verdicts"),
    [
        (ahead, ["holds", "contradicted", "open", "open"]),
        (behind, ["contradicted", "holds", "open", "open"]),
        (level, ["contradicted", "contradicted", "holds", "open"]),
        (not_better, ["contradicted", "holds", "holds", "open"]),
    ],
)
def test_rules(rule, verdicts):
    assert [rule(interval) for interval in (ABOVE, BELOW, SMALL, WIDE)] == verdicts


def test_overall():
    assert overall(["holds", "holds"]) == "holds"
    assert overall(["holds", "open"]) == "holds in part"
    assert overall(["open"]) == "open"
    assert overall(["holds", "open", "contradicted"]) == "contradicted"


def test_overfitting_also_needs_better_training_accuracy():
    cases = [Case("", -0.1, BELOW, "holds")]
    assert Claim("3", "", cases, better_in_training=True).verdict == "holds"
    assert Claim("3", "", cases, better_in_training=False).verdict == "contradicted"


def test_the_validation_results_do_not_contradict_the_main_claims():
    summary = Path(__file__).parents[1] / "results" / "summary"
    best, by_components, by_blend_fixed = (
        {n: load_selected(summary / f"{n}x20_{name}.json") for n in (10, 20, 40)}
        for name in ("selected", "by_components", "by_blend_fixed")
    )
    claims = check_claims(best, by_components, by_blend_fixed)
    assert claims[0].verdict == "holds"
    assert [case.gain for case in claims[0].cases] == pytest.approx(
        [0.082, 0.051], abs=0.001
    )
    assert "contradicted" not in {claim.verdict for claim in claims}
