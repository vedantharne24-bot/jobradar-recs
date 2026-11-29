"""Job snapshot (ids, embeddings, metadata) taken from the jobradar database.

Kept as local files (data/ is gitignored) so experiments are repeatable and don't need the
database running.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass
class Jobs:
    ids: np.ndarray            # (n,) jobradar job ids
    emb: np.ndarray            # (n, d) float32, unit length
    meta: list[dict]           # title, company, location, remote, level, skills
    row: dict[int, int] = field(init=False)  # job id -> row
    level: np.ndarray = field(init=False)
    remote: np.ndarray = field(init=False)
    company: np.ndarray = field(init=False)
    location: np.ndarray = field(init=False)

    def __post_init__(self):
        self.row = {int(j): i for i, j in enumerate(self.ids)}
        self.level = np.array([m["level"] for m in self.meta])
        self.remote = np.array([bool(m["remote"]) for m in self.meta])
        self.company = np.array([m["company"] for m in self.meta])
        self.location = np.array([(m["location"] or "").lower() for m in self.meta])

    def __len__(self):
        return len(self.ids)


def normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.where(norms == 0, 1, norms)).astype(np.float32)


def snapshot(database_url: str, out: Path = DATA) -> int:
    import psycopg
    from pgvector.psycopg import register_vector

    with psycopg.connect(database_url) as conn:
        register_vector(conn)
        rows = conn.execute(
            """select id, title, company, location, remote, level, skills, embedding
               from jobs where closed_at is null and embedding is not null order by id"""
        ).fetchall()
    out.mkdir(exist_ok=True)
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    # newer pgvector versions return a Vector object instead of a numpy array
    emb = normalize(np.stack([np.asarray(getattr(r[7], "to_numpy", lambda v=r[7]: v)(), dtype=np.float32)
                              for r in rows]))
    meta = [{"title": r[1], "company": r[2], "location": r[3], "remote": r[4], "level": r[5], "skills": r[6]}
            for r in rows]
    np.savez_compressed(out / "jobs.npz", ids=ids, emb=emb)
    (out / "jobs_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return len(rows)


def load(path: Path = DATA) -> Jobs:
    arrays = np.load(path / "jobs.npz")
    meta = json.loads((path / "jobs_meta.json").read_text(encoding="utf-8"))
    return Jobs(arrays["ids"], arrays["emb"], meta)


def load_resume_vectors(path: Path = DATA) -> dict[str, np.ndarray]:
    arrays = np.load(path / "resumes.npz")
    return {k: arrays[k] for k in arrays.files}
