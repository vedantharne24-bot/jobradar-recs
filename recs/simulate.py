"""Simulated users and feedback, until the bot has enough real users.

Each simulated user starts from one of the sample resumes, plus things the system can't see:
a hidden taste (a cluster of jobs they like more than their resume suggests), two companies they
like, the level and location they actually want, and only some of that told to the bot as
preferences. They react to what the bot shows them with position bias (lower slots are seen
less often).

The question this answers: can a ranker trained on save / skip / applied feedback recover
preferences that resume similarity misses? It does NOT show how real students behave. The utility
function below is my assumption, and a model can only learn what the simulation put in.
"""

from dataclasses import dataclass, field

import numpy as np

from .data import Jobs, normalize

EXAMINE = np.array([1.0, 0.75, 0.55, 0.42, 0.32])  # chance a user even looks at slot 1..5
CITIES = ["bengaluru", "pune", "mumbai", "hyderabad", "delhi", "gurugram"]
LOCATION_CHOICES = CITIES + ["remote", "anywhere"]
LOCATION_P = [0.05] * 6 + [0.2, 0.5]
SAVE_AT, APPLY_AT = 2.0, 3.0  # utility thresholds (feedback probabilities are sigmoids around them)


@dataclass
class Impression:
    user: int
    session: int
    job_id: int
    position: int          # 1-based slot it was shown in
    action: str            # none / skip / save / applied
    explore: bool = False  # shown by the exploration slot, not by the ranker


@dataclass
class SimUser:
    uid: int
    profile: str
    resume_vec: np.ndarray
    prefs: dict                      # what the user told the bot (visible to the ranker)
    # hidden, only used to generate feedback and to score the oracle
    taste: np.ndarray = field(repr=False)
    loved_companies: frozenset = frozenset()
    wants_level: str = "intern"
    wants_location: str = "anywhere"
    _stats: tuple = field(default=(0.0, 1.0, 0.0, 1.0), repr=False)


def make_users(jobs: Jobs, resume_vecs: dict[str, np.ndarray], per_profile: int,
               rng: np.random.Generator, start_uid: int = 0) -> list[SimUser]:
    users, uid = [], start_uid
    for profile, rvec in sorted(resume_vecs.items()):
        fit = jobs.emb @ rvec
        near = np.argsort(-fit)[:300]
        for _ in range(per_profile):
            seed = rng.choice(near)
            neighbours = np.argsort(-(jobs.emb @ jobs.emb[seed]))[:15]
            taste = normalize(jobs.emb[neighbours].mean(axis=0))
            taste_sims = jobs.emb @ taste
            companies = frozenset(rng.choice(np.unique(jobs.company[near]), size=2, replace=False).tolist())
            level = str(rng.choice(["intern", "entry"], p=[0.6, 0.4]))
            location = str(rng.choice(LOCATION_CHOICES, p=LOCATION_P))
            prefs = {}
            if rng.random() < 0.6:
                prefs["level"] = level
            if location != "anywhere" and rng.random() < 0.5:
                prefs["location"] = location
            users.append(SimUser(uid, profile, rvec, prefs, taste, companies, level, location,
                                 (fit.mean(), fit.std(), taste_sims.mean(), taste_sims.std())))
            uid += 1
    return users


def location_ok(want: str, jobs: Jobs, rows: np.ndarray) -> np.ndarray:
    if want == "anywhere":
        return np.ones(len(rows), dtype=bool)
    if want == "remote":
        return jobs.remote[rows]
    return np.char.find(jobs.location[rows].astype(str), want) >= 0


def utility(user: SimUser, jobs: Jobs, rows: np.ndarray) -> np.ndarray:
    e = jobs.emb[rows]
    fit_mu, fit_sd, taste_mu, taste_sd = user._stats
    fit = (e @ user.resume_vec - fit_mu) / fit_sd
    taste = (e @ user.taste - taste_mu) / taste_sd
    level = jobs.level[rows]
    level_term = np.select([level == user.wants_level, np.isin(level, ["intern", "entry"]), level == "unspecified"],
                           [1.0, 0.6, 0.0], default=-1.5)  # senior roles are a bad fit for students
    loc_term = np.where(location_ok(user.wants_location, jobs, rows), 0.0, -1.0)
    company = np.isin(jobs.company[rows], list(user.loved_companies)).astype(float)
    return 0.4 * fit + 0.6 * taste + level_term + loc_term + 1.0 * company


def oracle_grades(user: SimUser, jobs: Jobs, rows: np.ndarray) -> np.ndarray:
    u = utility(user, jobs, rows)
    return np.select([u > APPLY_AT, u > SAVE_AT], [2, 1], default=0)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def feedback(u: float, position: int, rng: np.random.Generator) -> str:
    if rng.random() > EXAMINE[position - 1]:
        return "none"  # never looked at it
    r = rng.random()
    if r < _sigmoid(2 * (u - APPLY_AT)):
        return "applied"
    if r < _sigmoid(2 * (u - SAVE_AT)):
        return "save"
    return "skip" if rng.random() < 0.5 else "none"


def candidates(order: np.ndarray, seen: set[int], pool: int) -> np.ndarray:
    """Top `pool` jobs by resume similarity that this user hasn't been shown yet."""
    out = []
    for row in order:
        if row not in seen:
            out.append(row)
            if len(out) == pool:
                break
    return np.array(out)


def run_sessions(users: list[SimUser], jobs: Jobs, n_sessions: int, epsilon: float,
                 rng: np.random.Generator, k: int = 5, pool: int = 50) -> list[Impression]:
    """The logging policy: show the top k by resume similarity (what jobradar does now). With
    probability epsilon a session's last slot shows a random job from the rest of the pool instead."""
    orders: dict[str, np.ndarray] = {}
    out = []
    for user in users:
        order = orders.setdefault(user.profile, np.argsort(-(jobs.emb @ user.resume_vec)))
        seen: set[int] = set()
        for s in range(n_sessions):
            cand = candidates(order, seen, pool)
            shown, explore = list(cand[:k]), [False] * k
            if epsilon and rng.random() < epsilon:
                shown[-1], explore[-1] = rng.choice(cand[k:]), True
            u = utility(user, jobs, np.array(shown))
            for pos, (row, uu, ex) in enumerate(zip(shown, u, explore, strict=True), start=1):
                out.append(Impression(user.uid, s, int(jobs.ids[row]), pos, feedback(uu, pos, rng), ex))
            seen.update(int(r) for r in shown)
    return out
