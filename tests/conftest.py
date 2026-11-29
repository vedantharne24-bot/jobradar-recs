import numpy as np
import pytest

from recs.data import Jobs, normalize

LEVELS = ["intern", "entry", "senior", "unspecified"]
CITIES = ["Pune, India", "Bengaluru", "Remote - India", "New York, NY"]


def make_jobs(n=200, d=8, seed=0) -> Jobs:
    rng = np.random.default_rng(seed)
    emb = normalize(rng.normal(size=(n, d)))
    meta = [{"title": f"job {i}", "company": f"co{i % 7}", "location": CITIES[i % 4], "remote": i % 4 == 2,
             "level": LEVELS[i % 4], "skills": []} for i in range(n)]
    return Jobs(np.arange(1000, 1000 + n), emb, meta)


@pytest.fixture
def jobs():
    return make_jobs()


@pytest.fixture
def resumes(jobs):
    rng = np.random.default_rng(1)
    return {"a": normalize(rng.normal(size=8)), "b": normalize(rng.normal(size=8))}
