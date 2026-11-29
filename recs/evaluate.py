import math
from collections import defaultdict
from collections.abc import Callable

import numpy as np

from .data import Jobs
from .features import UserState, build
from .simulate import Impression, SimUser, candidates, oracle_grades
from .training import Counts, replay_state

# a ranker gets the feature matrix for the candidate pool (plus the user and rows, for the oracle)
RankFn = Callable[[np.ndarray, SimUser, np.ndarray], np.ndarray]


def ndcg_at_k(ranked: np.ndarray, grades: np.ndarray, k: int) -> float:
    def dcg(g):
        return sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(g[:k]))
    ideal = dcg(np.sort(grades)[::-1])
    return dcg(ranked) / ideal if ideal > 0 else 0.0


def recall_at_k(ranked: np.ndarray, grades: np.ndarray, k: int) -> float:
    relevant = (grades > 0).sum()
    return float((ranked[:k] > 0).sum() / min(relevant, k)) if relevant else 0.0


def oracle_eval(users: list[SimUser], jobs: Jobs, history: list[Impression], counts: Counts,
                rankers: dict[str, RankFn], k: int = 5, pool: int = 50) -> dict:
    """Rank each user's next candidate pool and score it against their hidden preferences.

    Only possible in simulation (real users' preferences aren't known), but it scores the whole
    pool, not just the 5 jobs the old policy happened to show.
    """
    hist = defaultdict(list)
    for i in history:
        hist[i.user].append(i)
    scores = {name: {"ndcg": [], "recall": []} for name in rankers}
    orders: dict[str, np.ndarray] = {}
    for user in users:
        state, seen = replay_state(hist[user.uid], UserState(user.resume_vec, dict(user.prefs)), jobs)
        order = orders.setdefault(user.profile, np.argsort(-(jobs.emb @ user.resume_vec)))
        cand = candidates(order, seen, pool)
        grades = oracle_grades(user, jobs, cand)
        if grades.sum() == 0:
            continue  # nothing good in the pool, no ranking can do anything
        X = build(state, jobs, cand, np.ones(len(cand)), counts.values(cand))
        for name, fn in rankers.items():
            ranked = grades[np.argsort(-fn(X, user, cand), kind="stable")]
            scores[name]["ndcg"].append(ndcg_at_k(ranked, grades, k))
            scores[name]["recall"].append(recall_at_k(ranked, grades, k))
    return {name: {f"ndcg@{k}": round(float(np.mean(s["ndcg"])), 3),
                   f"recall@{k}": round(float(np.mean(s["recall"])), 3),
                   "users": len(s["ndcg"])}
            for name, s in scores.items()}
