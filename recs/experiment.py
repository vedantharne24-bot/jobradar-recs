"""Simulated users -> logged feedback -> trained rankers -> evaluation, in one function."""

import numpy as np
from sklearn.metrics import roc_auc_score

from .data import Jobs
from .evaluate import oracle_eval
from .features import POPULARITY, SIM_RESUME, UserState
from .model import Ranker
from .simulate import make_users, run_sessions, utility
from .training import Counts, build_examples


def run_experiment(jobs: Jobs, resume_vecs: dict[str, np.ndarray], *, per_profile: int = 60,
                   cold_per_profile: int = 20, n_sessions: int = 10, train_sessions: int = 8,
                   epsilon: float = 0.2, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    users = make_users(jobs, resume_vecs, per_profile, rng)
    cold_users = make_users(jobs, resume_vecs, cold_per_profile, rng, start_uid=100_000)
    by_id = {u.uid: u for u in users}
    imps = run_sessions(users, jobs, n_sessions, epsilon, rng)
    train = [i for i in imps if i.session < train_sessions]

    def make_state(uid):
        return UserState(by_id[uid].resume_vec, dict(by_id[uid].prefs))

    counts = Counts(train, jobs)
    X, y = build_examples(train, make_state, jobs, counts)
    models = {kind: Ranker(kind).fit(X, y) for kind in ("logreg", "gbdt")}

    # logged data from the held-out sessions (what you could measure with real users too)
    X_test, y_test = build_examples(imps, make_state, jobs, counts, emit=lambda s: s >= train_sessions, loo=False)
    logged_auc = {"resume similarity": round(roc_auc_score(y_test, X_test[:, SIM_RESUME]), 3)}
    for kind, m in models.items():
        logged_auc[kind] = round(roc_auc_score(y_test, m.predict(X_test)), 3)

    rankers = {
        "resume similarity (today)": lambda X, u, c: X[:, SIM_RESUME],
        "popularity": lambda X, u, c: X[:, POPULARITY],
        "logreg": lambda X, u, c: models["logreg"].score(X),
        "gbdt": lambda X, u, c: models["gbdt"].score(X),
        "oracle (upper bound)": lambda X, u, c: utility(u, jobs, c),
    }
    return {
        "settings": {"per_profile": per_profile, "cold_per_profile": cold_per_profile, "n_sessions": n_sessions,
                     "train_sessions": train_sessions, "epsilon": epsilon, "seed": seed},
        "data": {"users": len(users), "impressions": len(imps), "train_rows": int(len(y)),
                 "positive_rate": round(float(y.mean()), 3),
                 "explored_share": round(sum(i.explore for i in imps) / len(imps), 3)},
        "logged_auc": logged_auc,
        "returning_users": oracle_eval(users, jobs, train, counts, rankers),
        "new_users": oracle_eval(cold_users, jobs, [], counts, rankers),
        "logreg_coefficients": models["logreg"].coefficients(),
    }


def _ms(values: list[float]) -> str:
    """mean ± sd across seeds"""
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}" if len(values) > 1 else f"{values[0]:.3f}"


def report(mains: list[dict], ablations: list[dict] | None = None) -> str:
    first, s = mains[0], mains[0]["settings"]
    seeds = [m["settings"]["seed"] for m in mains]
    lines = [
        "# Recommender experiment (simulated users)",
        "",
        f"{first['data']['users']} simulated users x {s['n_sessions']} sessions of 5 jobs "
        f"({first['data']['impressions']} impressions, about {first['data']['positive_rate']:.0%} saved or applied), "
        f"trained on the first {s['train_sessions']} sessions, exploration {s['epsilon']}. "
        f"Mean ± sd over seeds {seeds}.",
        "",
        "## Next recommendation, scored against the users' hidden preferences",
        "",
        "| ranker | returning users nDCG@5 | recall@5 | new users nDCG@5 | recall@5 |",
        "|---|---|---|---|---|",
    ]
    for name in first["returning_users"]:
        cells = [_ms([m[group][name][metric] for m in mains])
                 for group in ("returning_users", "new_users") for metric in ("ndcg@5", "recall@5")]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Held-out logged feedback (AUC of predicting save / apply)", "", "| model | AUC |", "|---|---|"]
    lines += [f"| {k} | {_ms([m['logged_auc'][k] for m in mains])} |" for k in first["logged_auc"]]
    if ablations:
        lines += ["", f"## Exploration: logging with epsilon {s['epsilon']} vs {ablations[0]['settings']['epsilon']}",
                  "", "| ranker, returning users nDCG@5 | with exploration | without |", "|---|---|---|"]
        for name in ("logreg", "gbdt"):
            lines.append(f"| {name} | {_ms([m['returning_users'][name]['ndcg@5'] for m in mains])} | "
                         f"{_ms([a['returning_users'][name]['ndcg@5'] for a in ablations])} |")
    lines += ["", f"## Logistic regression weights (standardised features, seed {seeds[0]})", "",
              "| feature | weight |", "|---|---|"]
    coefs = first["logreg_coefficients"]
    lines += [f"| {k} | {v} |" for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1]))]
    return "\n".join(lines) + "\n"
