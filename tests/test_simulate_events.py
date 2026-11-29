import json
import sqlite3
from collections import Counter

import numpy as np

from recs.events import load_bot_events
from recs.experiment import report, run_experiment
from recs.simulate import make_users, oracle_grades, run_sessions


def test_simulation_is_seeded_and_never_repeats_a_job(jobs, resumes):
    def go(seed):
        rng = np.random.default_rng(seed)
        users = make_users(jobs, resumes, 5, rng)
        return users, run_sessions(users, jobs, 6, 0.2, rng)

    users, imps = go(3)
    _, again = go(3)
    assert [(i.job_id, i.action) for i in imps] == [(i.job_id, i.action) for i in again]
    for u in users:
        shown = [i.job_id for i in imps if i.user == u.uid]
        assert len(shown) == len(set(shown)) == 30
    assert any(i.explore for i in imps) and all(i.position == 5 for i in imps if i.explore)


def test_position_bias(jobs, resumes):
    rng = np.random.default_rng(0)
    users = make_users(jobs, resumes, 40, rng)
    imps = run_sessions(users, jobs, 5, 0.0, rng)
    looked = Counter(i.position for i in imps if i.action != "none")
    assert looked[1] > looked[5]


def test_oracle_grades_in_range(jobs, resumes):
    rng = np.random.default_rng(0)
    user = make_users(jobs, resumes, 1, rng)[0]
    grades = oracle_grades(user, jobs, np.arange(len(jobs)))
    assert set(np.unique(grades)) <= {0, 1, 2}


def test_experiment_end_to_end_small(jobs, resumes):
    result = run_experiment(jobs, resumes, per_profile=15, cold_per_profile=5, n_sessions=6, train_sessions=4, seed=1)
    assert set(result["returning_users"]) == {"resume similarity (today)", "popularity", "logreg", "gbdt",
                                              "oracle (upper bound)"}
    assert result["returning_users"]["oracle (upper bound)"]["ndcg@5"] == 1.0
    assert 0 <= result["logged_auc"]["logreg"] <= 1
    assert "| logreg |" in report([result])


def make_bot_db(path):
    conn = sqlite3.connect(path)
    conn.executescript("""
        create table users (chat_id integer primary key, name text, resume text, preferences text,
                            last_results text, created_at text);
        create table events (id integer primary key, chat_id integer, type text, job_id integer,
                             position integer, context text, created_at text);
    """)
    conn.execute("insert into users (chat_id, resume, preferences) values (7, 'python dev', ?)",
                 (json.dumps({"level": "intern", "locations": ["Pune"], "remote_only": False}),))
    conn.execute("insert into users (chat_id, resume, preferences) values (8, null, ?)",
                 (json.dumps({"remote_only": True, "locations": ["Pune", "Mumbai"]}),))
    rows = [
        (7, "shown", 1001, 1, "2026-12-01 09:00:05"), (7, "shown", 1002, 2, "2026-12-01 09:00:05"),
        (7, "save", 1001, None, "2026-12-01 09:01:00"), (7, "applied", 1001, None, "2026-12-01 09:05:00"),
        (7, "skip", 1002, None, "2026-12-01 09:02:00"),
        (7, "shown", 1003, 1, "2026-12-02 09:00:00"),
        (7, "save", 1003, None, "2026-12-01 08:00:00"),  # tap from before it was shown: ignored
    ]
    conn.executemany("insert into events (chat_id, type, job_id, position, created_at) values (?, ?, ?, ?, ?)",
                     rows)
    conn.commit()
    conn.close()


def test_load_bot_events(tmp_path):
    db = tmp_path / "bot.db"
    make_bot_db(db)
    imps, users = load_bot_events(str(db))
    assert [(i.session, i.job_id, i.position, i.action) for i in imps] == [
        (0, 1001, 1, "applied"),  # strongest tap wins
        (0, 1002, 2, "skip"),
        (1, 1003, 1, "none"),
    ]
    assert users[7]["prefs"] == {"level": "intern", "location": "Pune"}
    assert users[8]["prefs"] == {"location": "remote"} and users[8]["resume"] is None
