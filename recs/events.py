"""Real feedback from jobradar-bot's SQLite database, in the same Impression format as the simulation.

The bot logs a 'shown' event for every job it lists, and 'save' / 'skip' / 'applied' when a button
is tapped. A batch of 'shown' events in the same minute is one session; the first tap on a job
after it was shown is that impression's action.
"""

import json
import sqlite3
from collections import defaultdict

from .simulate import Impression

RANK = {"none": 0, "skip": 1, "save": 2, "applied": 3}  # if several taps, the strongest one counts


def load_bot_events(path: str) -> tuple[list[Impression], dict[int, dict]]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    shown = conn.execute(
        "select chat_id, job_id, position, created_at from events where type = 'shown' order by id").fetchall()
    taps = conn.execute(
        "select chat_id, job_id, type, created_at from events where type in ('save', 'skip', 'applied') "
        "order by id").fetchall()
    users = {r["chat_id"]: {"resume": r["resume"], "prefs": _prefs(r["preferences"])}
             for r in conn.execute("select chat_id, resume, preferences from users")}
    conn.close()

    tap_by_key = defaultdict(list)
    for t in taps:
        tap_by_key[(t["chat_id"], t["job_id"])].append(t)

    sessions: dict[int, dict[str, int]] = defaultdict(dict)
    out = []
    for s in shown:
        minute = s["created_at"][:16]
        session = sessions[s["chat_id"]].setdefault(minute, len(sessions[s["chat_id"]]))
        action = "none"
        for t in tap_by_key[(s["chat_id"], s["job_id"])]:
            if t["created_at"] >= s["created_at"] and RANK[t["type"]] > RANK[action]:
                action = t["type"]
        out.append(Impression(s["chat_id"], session, s["job_id"], s["position"] or 1, action))
    return out, users


def _prefs(raw: str | None) -> dict:
    """Bot Preferences JSON -> the two preferences the ranker uses."""
    p = json.loads(raw or "{}")
    prefs = {}
    if p.get("level"):
        prefs["level"] = p["level"]
    if p.get("remote_only"):
        prefs["location"] = "remote"
    elif len(p.get("locations") or []) == 1:
        prefs["location"] = p["locations"][0]
    return prefs
