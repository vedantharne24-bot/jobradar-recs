import numpy as np
import pytest

from recs.evaluate import ndcg_at_k, recall_at_k
from recs.features import FEATURES, POSITION, UserState, build
from recs.model import Ranker
from recs.simulate import Impression
from recs.training import Counts, build_examples

F = {name: i for i, name in enumerate(FEATURES)}


def test_build_without_history(jobs, resumes):
    state = UserState(resumes["a"], {"level": "intern", "location": "pune"})
    rows = np.arange(8)
    X = build(state, jobs, rows, np.arange(1, 9), np.full(8, 0.1))
    assert np.allclose(X[:, F["sim_resume"]], jobs.emb[rows] @ resumes["a"])
    assert (X[:, F["has_history"]] == 0).all() and (X[:, F["sim_pos_max"]] == 0).all()
    assert list(X[:4, F["level_match"]]) == [1, 0, 0, 0]  # levels cycle intern, entry, senior, unspecified
    assert list(X[:4, F["location_match"]]) == [1, 0, 0, 0]
    assert list(X[:4, F["is_senior"]]) == [0, 0, 1, 0]
    assert list(X[:, POSITION]) == list(range(1, 9))


def test_history_features_and_inferred_level(jobs, resumes):
    state = UserState(resumes["a"])
    state.update(0, "save")
    state.update(4, "applied")   # both intern -> level inferred as intern
    state.update(2, "skip")
    state.update(5, "none")       # no signal
    X = build(state, jobs, np.array([0, 2, 8]), np.ones(3), np.zeros(3))
    assert X[0, F["sim_pos_max"]] == pytest.approx(1.0, abs=1e-5)  # job 0 itself was saved
    assert X[1, F["sim_neg_max"]] == pytest.approx(1.0, abs=1e-5)
    assert (X[:, F["has_history"]] == 1).all()
    assert list(X[:, F["level_match"]]) == [1, 0, 1]
    assert state.pos_rows == [0, 4] and state.neg_rows == [2]


def imp(user, session, job_row, pos, action):
    return Impression(user, session, 1000 + job_row, pos, action)


def test_training_rows_only_use_earlier_sessions(jobs, resumes):
    imps = [imp(1, 0, 10, 1, "save"), imp(1, 0, 11, 2, "none"),
            imp(1, 1, 10, 1, "none"), imp(1, 1, 12, 2, "skip")]
    counts = Counts(imps, jobs)
    X, y = build_examples(imps, lambda uid: UserState(resumes["a"]), jobs, counts)
    assert list(y) == [1, 0, 0, 0]
    # session 0 rows: no history yet, even though job 10 gets saved in this very session
    assert (X[:2, F["has_history"]] == 0).all()
    # session 1 rows: the save from session 0 is now history
    assert (X[2:, F["has_history"]] == 1).all()
    assert X[2, F["sim_pos_max"]] == pytest.approx(1.0, abs=1e-5)


def test_popularity_leave_one_out(jobs, resumes):
    imps = [imp(1, 0, 10, 1, "save"), imp(2, 0, 10, 1, "save"), imp(3, 0, 10, 1, "none")]
    counts = Counts(imps, jobs)
    X, y = build_examples(imps, lambda uid: UserState(resumes["a"]), jobs, counts)
    pop = X[:, F["popularity"]]
    # a saved row sees 1 save out of 2 other shows, the unsaved row sees 2 out of 2
    assert pop[0] == pop[1] < pop[2]
    assert counts.values(np.array([10]))[0] == pytest.approx((2 + 5 * counts.prior) / (3 + 5))


def test_emit_filter(jobs, resumes):
    imps = [imp(1, s, 20 + s, 1, "none") for s in range(4)]
    X, y = build_examples(imps, lambda uid: UserState(resumes["a"]), jobs, Counts(imps, jobs),
                          emit=lambda s: s >= 2)
    assert len(y) == 2


@pytest.mark.parametrize("kind", ["logreg", "gbdt"])
def test_ranker_ignores_position_when_scoring(kind):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(FEATURES)))
    X[:, POSITION] = rng.integers(1, 6, size=400)
    y = (X[:, 0] - 0.3 * X[:, POSITION] + rng.normal(scale=0.5, size=400) > -1).astype(int)
    model = Ranker(kind).fit(X, y)
    X2 = X.copy()
    X2[:, POSITION] = 5
    assert np.allclose(model.score(X), model.score(X2))
    assert not np.allclose(model.predict(X), model.predict(X2))


def test_metrics():
    grades = np.array([2, 1, 0, 0])
    assert ndcg_at_k(grades, grades, 3) == pytest.approx(1.0)
    assert ndcg_at_k(np.array([0, 0, 1, 2]), grades, 2) == 0.0
    assert recall_at_k(np.array([0, 1, 2, 0]), grades, 2) == 0.5
    assert recall_at_k(np.array([0, 0]), np.array([0, 0]), 2) == 0.0
