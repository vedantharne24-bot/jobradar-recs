from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .data import Jobs, normalize

POSITIVE = {"save", "applied"}

FEATURES = [
    "sim_resume",        # cosine(job, resume) - what jobradar ranks by today
    "sim_pos_max",       # closest job the user saved / applied to
    "sim_pos_mean",      # cosine to the average of everything they saved
    "sim_neg_max",       # closest job they marked "not for me"
    "has_history",
    "is_senior",
    "is_student_level",  # intern or entry
    "level_match",       # vs stated (or, failing that, inferred) level, 0.5 if unknown
    "location_match",    # vs stated location, 0.5 if unknown
    "company_pos",       # how many of their saves are at this company (capped)
    "popularity",        # smoothed save rate of the job across users
    "position",          # slot it was shown in - only meaningful in training, see Ranker.score
]
POSITION = FEATURES.index("position")
SIM_RESUME = FEATURES.index("sim_resume")
POPULARITY = FEATURES.index("popularity")


@dataclass
class UserState:
    """Everything known about a user at one point in time. Built only from events *before* the
    session being scored, so training never sees the future."""

    resume_vec: np.ndarray
    prefs: dict = field(default_factory=dict)
    pos_rows: list[int] = field(default_factory=list)
    neg_rows: list[int] = field(default_factory=list)

    def update(self, row: int, action: str) -> None:
        if action in POSITIVE:
            self.pos_rows.append(row)
        elif action == "skip":
            self.neg_rows.append(row)


def _level_pref(state: UserState, jobs: Jobs) -> str | None:
    if state.prefs.get("level"):
        return state.prefs["level"]
    if len(state.pos_rows) >= 2:  # infer from what they've saved
        return Counter(jobs.level[state.pos_rows]).most_common(1)[0][0]
    return None


def _location_match(pref: str | None, jobs: Jobs, rows: np.ndarray) -> np.ndarray:
    if not pref:
        return np.full(len(rows), 0.5)
    if pref == "remote":
        return jobs.remote[rows].astype(float)
    return (np.char.find(jobs.location[rows].astype(str), pref.lower()) >= 0).astype(float)


def build(state: UserState, jobs: Jobs, rows: np.ndarray, positions: np.ndarray,
          pop: np.ndarray) -> np.ndarray:
    """pop: popularity value per row (training passes leave-one-out values)."""
    rows = np.asarray(rows)
    e = jobs.emb[rows]
    X = np.zeros((len(rows), len(FEATURES)), dtype=np.float32)
    X[:, 0] = e @ state.resume_vec
    if state.pos_rows:
        pos = jobs.emb[state.pos_rows]
        X[:, 1] = (e @ pos.T).max(axis=1)
        X[:, 2] = e @ normalize(pos.mean(axis=0))
        X[:, 4] = 1.0
        liked = Counter(jobs.company[state.pos_rows])
        X[:, 9] = [min(liked.get(c, 0), 3) / 3 for c in jobs.company[rows]]
    if state.neg_rows:
        X[:, 3] = (e @ jobs.emb[state.neg_rows].T).max(axis=1)
    level = jobs.level[rows]
    X[:, 5] = level == "senior"
    X[:, 6] = np.isin(level, ["intern", "entry"])
    pref = _level_pref(state, jobs)
    X[:, 7] = 0.5 if pref is None else (level == pref)
    X[:, 8] = _location_match(state.prefs.get("location"), jobs, rows)
    X[:, 10] = pop
    X[:, 11] = positions
    return X


STRENGTH = 5.0


def popularity(pos: np.ndarray, shows: np.ndarray, prior: float) -> np.ndarray:
    """Save rate, pulled towards the global rate when a job has only been shown a few times."""
    return ((pos + STRENGTH * prior) / (shows + STRENGTH)).astype(np.float32)
