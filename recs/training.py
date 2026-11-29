from collections import defaultdict
from collections.abc import Callable

import numpy as np

from .data import Jobs
from .features import POSITIVE, UserState, build, popularity
from .simulate import Impression


class Counts:
    """Shows and positives per job, from the training impressions only."""

    def __init__(self, imps: list[Impression], jobs: Jobs):
        self.pos = np.zeros(len(jobs))
        self.shows = np.zeros(len(jobs))
        for i in imps:
            row = jobs.row[i.job_id]
            self.shows[row] += 1
            self.pos[row] += i.action in POSITIVE
        self.prior = self.pos.sum() / max(self.shows.sum(), 1)

    def values(self, rows: np.ndarray) -> np.ndarray:
        return popularity(self.pos[rows], self.shows[rows], self.prior)

    def leave_one_out(self, rows: np.ndarray, y: np.ndarray) -> np.ndarray:
        # a row's own label must not be inside its popularity feature, or training leaks the answer
        return popularity(self.pos[rows] - y, self.shows[rows] - 1, self.prior)


def build_examples(imps: list[Impression], make_state: Callable[[int], UserState], jobs: Jobs, counts: Counts,
                   emit: Callable[[int], bool] = lambda s: True,
                   loo: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Replay each user's sessions in order. Each session's rows use the state from before that
    session, then the session's feedback is added to the state."""
    by_user: dict[int, dict[int, list[Impression]]] = defaultdict(lambda: defaultdict(list))
    for i in imps:
        by_user[i.user][i.session].append(i)

    Xs, ys = [], []
    for uid in sorted(by_user):
        state = make_state(uid)
        for session in sorted(by_user[uid]):
            batch = by_user[uid][session]
            rows = np.array([jobs.row[i.job_id] for i in batch])
            y = np.array([i.action in POSITIVE for i in batch], dtype=float)
            if emit(session):
                pop = counts.leave_one_out(rows, y) if loo else counts.values(rows)
                Xs.append(build(state, jobs, rows, np.array([i.position for i in batch]), pop))
                ys.append(y)
            for i, row in zip(batch, rows, strict=True):
                state.update(int(row), i.action)
    if not Xs:
        return np.zeros((0, 0)), np.zeros(0)
    return np.vstack(Xs), np.concatenate(ys)


def replay_state(imps: list[Impression], state: UserState, jobs: Jobs) -> tuple[UserState, set[int]]:
    """State and already-shown rows after a user's history."""
    seen = set()
    for i in sorted(imps, key=lambda i: (i.session, i.position)):
        row = jobs.row[i.job_id]
        state.update(row, i.action)
        seen.add(row)
    return state, seen
