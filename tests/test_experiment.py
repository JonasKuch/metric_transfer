import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from metric_transfer.data import Face, draw_enrolment
from metric_transfer.experiment import (
    ClassifierSettings,
    FeatureSettings,
    Result,
    Score,
    Task,
    bootstrap_interval,
    file_names,
    load,
    load_selected,
    run_task,
    save,
    select,
    split_fold,
)
from metric_transfer.features import blend, fit_lda, fit_lmnn, fit_whitened
from metric_transfer.recognition import accuracy_per_person, recognise_svm

KNN = ClassifierSettings("knn", k=1)
SVM = ClassifierSettings("svm", C=10, gamma=1)
WHITENED = FeatureSettings("whitened", 5)
LMNN = FeatureSettings("lmnn", 5, push=0.1, trace=0.1)
ALL_FEATURES = [
    FeatureSettings("pixels"),
    WHITENED,
    FeatureSettings("lda", 5, 2),
    LMNN,
    FeatureSettings("blended lda", 5, 2, blend=0.3),
    FeatureSettings("blended lmnn", 5, push=0.1, trace=0.1, blend=0.3),
]


def task(features=WHITENED, fold=0, n_people=4, seed=0):
    return Task(features, n_people, n_photos=6, fold=fold, seed=seed, n_rounds=3)


@pytest.fixture(scope="module")
def faces():
    """11 people with 13 overlapping photos each."""
    rng = np.random.default_rng(0)
    centres = {person: rng.normal(size=12) for person in "ABCDEFGHIJK"}
    return [
        Face(person, Path(f"{person}_{i}.jpg"), centre + rng.normal(size=12))
        for person, centre in centres.items()
        for i in range(13)
    ]


# ---- running a task --------------------------------------------------------------------------


def test_every_person_is_new_in_one_fold_and_never_in_training_there(faces):
    validated = []
    for fold in range(5):
        training, new = split_fold(faces, task(fold=fold))
        new_people = {face.person for face in new}
        assert not new_people & {face.person for face in training}
        validated += new_people
    assert sorted(validated) == list("ABCDEFGHIJK")


def test_smaller_training_sets_are_inside_larger_ones(faces):
    small, _ = split_fold(faces, task(n_people=4))
    large, _ = split_fold(faces, task(n_people=8))
    assert set(file_names(small)) < set(file_names(large))


def test_all_methods_get_the_same_photos(faces):
    results = [run_task(task(f), faces, {2: [KNN]}) for f in ALL_FEATURES]
    assert len({tuple(result.training_files) for result in results}) == 1
    assert len({tuple(result.scores[0].accuracy) for result in results}) == 1


def test_blended_methods_blend_the_plain_ones_with_whitening(faces):
    whitened = fit_whitened(faces, 5)
    *_, lda, lmnn = (settings.fit(faces) for settings in ALL_FEATURES)
    expected_lda = blend(whitened, fit_lda(faces, 5, 2), 0.3)
    expected_lmnn = blend(whitened, fit_lmnn(faces, 5, 0.1, 0.1), 0.3)
    np.testing.assert_allclose(lda.L, expected_lda.L)
    np.testing.assert_allclose(lmnn.L, expected_lmnn.L)


def test_scores_are_averaged_over_the_rounds(faces):
    training, new = split_fold(faces, task())
    new = WHITENED.fit(training).transform(new)
    rounds = [
        accuracy_per_person(recognise_svm(*draw_enrolment(new, 2, seed), 10, 1))
        for seed in range(3)
    ]
    (score,) = run_task(task(), faces, {2: [SVM]}).scores
    assert (score.n_enrolled, score.classifier) == (2, SVM)
    for person, accuracy in score.accuracy.items():
        assert accuracy == pytest.approx(np.mean([r[person] for r in rounds]))


def test_a_collapse_gives_a_result_without_scores(faces):
    result = run_task(task(replace(LMNN, trace=1e4)), faces, {2: [KNN]})
    assert result.collapsed
    assert result.scores == []


@pytest.mark.parametrize("gamma", [None, 1])
def test_with_one_photo_per_person_svm_and_knn_agree(faces, gamma):
    svm = ClassifierSettings("svm", C=1, gamma=gamma)
    knn_score, svm_score = run_task(task(), faces, {1: [KNN, svm]}).scores
    assert knn_score.accuracy == svm_score.accuracy


# ---- saving ----------------------------------------------------------------------------------


def test_results_survive_saving(faces, tmp_path):
    path = tmp_path / "results.jsonl"
    assert load(path) == []
    results = [run_task(task(f), faces, {2: [KNN, SVM]}) for f in ALL_FEATURES]
    for result in results:
        save(result, path)
    assert load(path) == results


def test_results_from_before_the_blend_still_count(tmp_path):
    path = tmp_path / "results.jsonl"
    old = asdict(Result(task(LMNN), ["A.jpg"], 1.0))
    del old["task"]["features"]["blend"]
    path.write_text(json.dumps(old) + "\n")
    assert load(path)[0].task == task(LMNN)


def test_only_an_unfinished_last_line_is_removed(tmp_path):
    path = tmp_path / "results.jsonl"
    first, second = (Result(task(fold=fold), ["A.jpg"], 1.0) for fold in (0, 1))
    save(first, path)
    with path.open("a") as file:
        file.write('{"task": {"feat')
    assert load(path) == [first]
    save(second, path)
    assert load(path) == [first, second]

    path.write_text("broken\n" + path.read_text())
    with pytest.raises(ValueError):
        load(path)


# ---- selection -------------------------------------------------------------------------------


def result(features, fold, accuracy, seed=0, classifiers=(KNN,)):
    scores = [Score(2, classifier, accuracy) for classifier in classifiers]
    return Result(
        task(features, fold, seed=seed), [], 1.0, known_accuracy=0.5, scores=scores
    )


def tasks_of(results):
    return [result.task for result in results]


SMALL, LARGE = FeatureSettings("whitened", 5), FeatureSettings("whitened", 9)


def test_select_counts_every_person_the_same():
    results = [
        result(SMALL, 0, {"A": 1.0}),
        result(SMALL, 1, {"B": 0.0, "C": 0.0, "D": 0.0}),  # 25%, mean over folds 50%
        result(LARGE, 0, {"A": 0.0}),
        result(LARGE, 1, {"B": 0.5, "C": 0.5, "D": 0.5}),  # 37.5%, over folds 25%
    ]
    (best,) = select(results, tasks_of(results), {2: [KNN]})
    assert best.features == LARGE
    assert best.mean_accuracy == pytest.approx(0.375)


def test_select_breaks_ties_by_the_order_of_the_tasks():
    values = [0.1, 0.2, 0.3]
    results = [
        result(features, fold, {str(fold): value})
        for features in (SMALL, LARGE)
        for fold, value in enumerate(values)
    ]
    (best,) = select(results[::-1], tasks_of(results), {2: [KNN]})
    assert best.features == SMALL


def test_select_keeps_the_methods_apart():
    results = [
        result(features, 0, {"A": 0.5}, classifiers=(KNN, SVM))
        for features in ALL_FEATURES
    ]
    assert len(select(results, tasks_of(results), {2: [KNN, SVM]})) == 12


def test_select_leaves_out_settings_that_collapse_in_one_fold():
    other = replace(LMNN, trace=0)
    collapsed = Result(task(LMNN, 1), [], 1.0, collapsed=True)
    results = [
        result(LMNN, 0, {"A": 1.0}),
        collapsed,
        result(other, 0, {"A": 0.1}),
        result(other, 1, {"B": 0.1}),
    ]
    (best,) = select(results, tasks_of(results), {2: [KNN]})
    assert best.features == other


def test_select_ignores_results_of_another_seed():
    current = result(SMALL, 0, {"A": 0.5})
    old = result(SMALL, 0, {"A": 1.0}, seed=1)
    (best,) = select([old, current], [current.task], {2: [KNN]})
    assert best.mean_accuracy == 0.5


def test_select_needs_every_result_exactly_once():
    results = [result(SMALL, fold, {str(fold): 0.5}) for fold in range(2)]
    tasks = tasks_of(results)
    with pytest.raises(ValueError, match="2 tasks"):
        select(results[:1], tasks, {2: [KNN]})
    with pytest.raises(ValueError, match="2 tasks"):
        select([*results, results[0]], tasks, {2: [KNN]})
    with pytest.raises(ValueError, match="Classifiers are missing"):
        select(results, tasks, {2: [KNN, SVM]})


def test_select_only_considers_the_given_tasks_and_classifiers():
    small = result(SMALL, 0, {"A": 0.1}, classifiers=(KNN, SVM))
    large = result(LARGE, 0, {"A": 0.9}, classifiers=(KNN, SVM))
    (best,) = select([small, large], [small.task], {2: [SVM]})
    assert (best.features, best.classifier) == (SMALL, SVM)


def test_selected_settings_describe_their_fits_and_survive_saving(tmp_path):
    fits = [
        replace(result(LMNN, 0, {"A": 0.5}), known_accuracy=0.6, converged=True),
        replace(result(LMNN, 1, {"B": 0.5}), known_accuracy=0.8, converged=False),
    ]
    selected = select(fits, tasks_of(fits), {2: [KNN]})
    assert selected[0].known_accuracy == pytest.approx(0.7)
    assert selected[0].unconverged_folds == [1]

    path = tmp_path / "selected.json"
    path.write_text(json.dumps([asdict(chosen) for chosen in selected]))
    assert load_selected(path) == selected


# ---- error bars ------------------------------------------------------------------------------


def test_bootstrap_interval_agrees_with_the_standard_error():
    values = np.random.default_rng(0).normal(size=2000)
    error = 1.96 * values.std() / len(values) ** 0.5
    expected = values.mean() - error, values.mean() + error
    assert bootstrap_interval(values) == pytest.approx(expected, abs=0.1 * error)
    assert bootstrap_interval(values) == bootstrap_interval(values)
    assert bootstrap_interval([0.5] * 10) == (0.5, 0.5)
