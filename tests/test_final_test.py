import importlib.util
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from metric_transfer import final_test
from metric_transfer.data import Face, by_person, draw_enrolment
from metric_transfer.experiment import ClassifierSettings, FeatureSettings, save
from metric_transfer.features import LmnnCollapsed
from metric_transfer.final_test import (
    FinalResult,
    Trial,
    bootstrap_draws_and_people,
    collect,
    draw_rounds,
    load_finished,
    load_tested,
    run_trial,
    save_tested,
    split_for_dry_run,
)

KNN = ClassifierSettings("knn", k=1)
KNN5 = ClassifierSettings("knn", k=5)
SVM = ClassifierSettings("svm", C=10, gamma=1)
WHITENED = FeatureSettings("whitened", 5)
LMNN = FeatureSettings("lmnn", 5, push=0.1, trace=0)
BLENDED = FeatureSettings("blended lmnn", 5, push=0.1, trace=0, blend=0.3)
RECOGNISERS = [(2, KNN), (10, KNN5), (10, SVM)]


def make_faces(names, n_photos, seed):
    rng = np.random.default_rng(seed)
    return [
        Face(name, Path(f"{name}_{i}.jpg"), centre + rng.normal(size=12))
        for name, centre in ((name, rng.normal(size=12)) for name in names)
        for i in range(n_photos)
    ]


@pytest.fixture(scope="module")
def development():
    return make_faces([f"known {i}" for i in range(8)], 22, seed=0)


@pytest.fixture(scope="module")
def new():
    """24 people, so 2 groups of 12."""
    return make_faces([f"new {i:02}" for i in range(24)], 13, seed=1)


def trial(features=WHITENED, draw=0, n_rounds=3, n_people=5):
    return Trial(features, n_people, draw, n_rounds)


def collapse(*_):
    raise LmnnCollapsed


# ---- people ----------------------------------------------------------------------------------


def test_a_dry_run_never_loads_the_test_people(monkeypatch):
    def forbidden():
        raise AssertionError("The test photos were loaded.")

    people = make_faces([f"p{i:02}" for i in range(62)], 25, seed=0)
    monkeypatch.setattr(final_test, "load_test_faces", forbidden)
    monkeypatch.setattr(final_test, "development_faces", lambda: people)
    monkeypatch.setattr(final_test, "count_test_photos", lambda: [11, 19])
    final_test.load_faces.cache_clear()
    training, new = final_test.load_faces("development")
    assert {f.person for f in training}.isdisjoint({f.person for f in new})
    final_test.load_faces.cache_clear()


def test_people_of_the_dry_run_have_as_few_photos_as_test_people():
    people = make_faces([f"p{i:02}" for i in range(62)], 25, seed=0)
    training, new = split_for_dry_run(people, [11, 19])
    assert len(by_person(training)) == 42
    assert {len(photos) for photos in by_person(new).values()} == {11, 19}
    assert len(by_person(new)) == 20


# ---- one trial -------------------------------------------------------------------------------


def test_the_same_trial_gives_the_same_result(development, new):
    first, second = (
        run_trial(trial(BLENDED), development, new, RECOGNISERS) for _ in range(2)
    )
    assert replace(first, seconds=0) == replace(second, seconds=0)


def test_groups_change_between_rounds_and_draws_and_contain_everyone_once(new):
    groupings = []
    for draw in (0, 1):
        for seed, groups in draw_rounds(new, trial(draw=draw)):
            names = [set(by_person(group)) for group in groups]
            assert [len(group) for group in names] == [12, 12]
            assert set.union(*names) == set(by_person(new))
            for group in groups:
                enrolled, scored = draw_enrolment(group, 10, seed)
                assert not {f.file for f in enrolled} & {f.file for f in scored}
            groupings.append(frozenset(map(frozenset, names)))
    assert len(set(groupings)) == 6


def test_all_methods_get_the_same_photos(development, new, monkeypatch):
    seen = []

    def spy(faces, n_enrolled, seed):
        enrolled, scored = draw_enrolment(faces, n_enrolled, seed)
        seen.append(tuple(f.file for f in (*enrolled, *scored)))
        return enrolled, scored

    monkeypatch.setattr(final_test, "draw_enrolment", spy)
    fits = [
        run_trial(trial(features), development, new, RECOGNISERS)
        for features in (WHITENED, LMNN, BLENDED)
    ]
    assert len({fit.photos for fit in fits}) == 1
    third = len(seen) // 3
    assert seen[:third] == seen[third : 2 * third] == seen[2 * third :]


def test_a_collapsed_lmnn_guesses(development, new, monkeypatch):
    monkeypatch.setattr(FeatureSettings, "fit", collapse)
    result = run_trial(trial(LMNN), development, new, RECOGNISERS)
    assert result.collapsed and result.converged is None
    for score in result.scores:
        assert np.mean(list(score.accuracy.values())) == pytest.approx(1 / 12)
    assert result.known_accuracy == pytest.approx(1 / 5)


def test_a_collapsed_blend_is_whitening_with_knn(development, new, monkeypatch):
    knn = RECOGNISERS[:2]
    whitened = run_trial(trial(WHITENED), development, new, knn)
    monkeypatch.setattr(FeatureSettings, "fit", collapse)
    blended = run_trial(trial(BLENDED), development, new, knn)
    assert blended.collapsed
    assert blended.scores == whitened.scores


# ---- continuing and collecting ---------------------------------------------------------------


@pytest.fixture
def finished(development, new, tmp_path):
    trials = {
        trial(features, draw): RECOGNISERS
        for features in (WHITENED, BLENDED)
        for draw in (0, 1)
    }
    results = [run_trial(t, development, new, r) for t, r in trials.items()]
    path = tmp_path / "fits.jsonl"
    for result in results:
        save(result, path)
    return trials, results, path


def test_finished_trials_are_found_again(finished, development, new):
    trials, results, path = finished
    loaded = load_finished(path, trials, development, new)
    assert loaded == {result.trial: result for result in results}


def test_an_interrupted_trial_is_run_again(finished, development, new):
    trials, results, path = finished
    path.write_bytes(path.read_bytes()[:-20])
    assert len(load_finished(path, trials, development, new)) == len(results) - 1


def test_trials_with_other_photos_rounds_or_classifiers_do_not_count(
    finished, development, new
):
    trials, _, path = finished
    assert not load_finished(path, trials, development, new[:-1])
    more_rounds = {replace(t, n_rounds=4): r for t, r in trials.items()}
    assert not load_finished(path, more_rounds, development, new)
    more_classifiers = {t: [*r, (5, KNN)] for t, r in trials.items()}
    assert not load_finished(path, more_classifiers, development, new)


def test_collect_makes_tables_of_draws_and_people(finished, tmp_path):
    _, results, _ = finished
    tested = collect(results[::-1])
    assert Counter(t.features for t in tested) == {WHITENED: 3, BLENDED: 3}
    first = next(t for t in tested if t.features == WHITENED)
    for row, result in zip(first.accuracy, results[:2], strict=True):
        assert row == pytest.approx(list(result.scores[0].accuracy.values()), abs=1e-4)

    path = tmp_path / "tested.json"
    save_tested(tested, path)
    assert load_tested(path, tested[::-1]) == tested[::-1]


def test_draws_are_matched_by_classifier_not_by_position(finished):
    _, results, _ = finished
    turned = [replace(results[0], scores=results[0].scores[::-1]), *results[1:]]
    key = lambda t: (repr(t.features), t.n_enrolled, repr(t.classifier))
    assert sorted(collect(turned), key=key) == sorted(collect(results), key=key)


def test_counts_draws_that_collapsed_or_did_not_converge(finished):
    _, results, _ = finished
    blended = [r for r in results if r.trial.features == BLENDED]
    changed = [
        replace(blended[0], converged=False),
        replace(blended[1], converged=None, collapsed=True),
    ]
    (tested, *_) = collect(changed)
    assert (tested.unconverged_draws, tested.collapsed_draws) == ([0], [1])


def test_nothing_is_summarised_while_fits_are_missing(
    development, new, tmp_path, monkeypatch
):
    path = Path(__file__).parents[1] / "scripts" / "test.py"
    spec = importlib.util.spec_from_file_location("final_script", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    folders = {"development": (tmp_path / "fits", tmp_path / "summary")}
    monkeypatch.setattr(script, "FOLDERS", folders)
    monkeypatch.setattr(script, "load_faces", lambda _: (development, new))
    monkeypatch.setattr(
        script, "list_trials", lambda n, *_: {trial(n_people=n): RECOGNISERS}
    )
    monkeypatch.setattr(script, "run_missing", lambda *_: None)
    monkeypatch.setattr("sys.argv", ["test.py", "--sizes", "5"])
    with pytest.raises(RuntimeError, match="1 fits are missing"):
        script.main()
    assert not list((tmp_path / "summary").iterdir())


# ---- error bars ------------------------------------------------------------------------------


def test_bootstrap_agrees_with_the_known_standard_error():
    rng = np.random.default_rng(0)
    n_draws, n_people = 200, 400
    rows, columns = rng.normal(0, 1, (n_draws, 1)), rng.normal(0, 2, n_people)
    table = rows + columns + rng.normal(0, 1, (n_draws, n_people))
    error = 1.96 * np.sqrt(rows.var() / n_draws + columns.var() / n_people)
    low, high = bootstrap_draws_and_people(table)
    assert (high - low) / 2 == pytest.approx(error, rel=0.1)
    assert (high + low) / 2 == pytest.approx(table.mean(), abs=0.1 * error)
    assert bootstrap_draws_and_people(table) == (low, high)
    assert bootstrap_draws_and_people(np.full((3, 4), 0.5)) == (0.5, 0.5)


def test_gains_are_paired():
    rng = np.random.default_rng(0)
    base = rng.uniform(size=(5, 30))
    worse, better = (
        FinalResult(2, WHITENED, KNN, (base + shift).tolist(), 0.5, [], [])
        for shift in (0, 0.1)
    )
    gain, interval = better.gain_over(worse)
    assert gain == pytest.approx(0.1)
    assert interval == pytest.approx((0.1, 0.1))
    low, high = better.interval()
    assert high - low > 0.05
