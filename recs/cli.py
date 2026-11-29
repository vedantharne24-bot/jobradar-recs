import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .data import DATA, load, load_resume_vectors, snapshot
from .embed import embed_queries
from .events import load_bot_events
from .experiment import report, run_experiment
from .features import UserState, build
from .model import Ranker
from .simulate import candidates
from .training import Counts, build_examples, replay_state

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "ranker.joblib"
MIN_IMPRESSIONS = 200


def cmd_snapshot(args):
    n = snapshot(args.db)
    print(f"saved {n} jobs to {DATA}")


def cmd_embed_profiles(args):
    profiles = sorted((ROOT / "profiles").glob("*.txt"))
    vecs = embed_queries([p.read_text(encoding="utf-8") for p in profiles])
    np.savez(DATA / "resumes.npz", **{p.stem: v for p, v in zip(profiles, vecs, strict=True)})
    print(f"embedded {len(profiles)} profiles")


def cmd_experiment(args):
    jobs, resumes = load(), load_resume_vectors()
    seeds = range(args.seed, args.seed + args.seeds)
    common = {"per_profile": args.per_profile, "n_sessions": args.sessions, "train_sessions": args.sessions - 2}
    mains = [run_experiment(jobs, resumes, epsilon=args.epsilon, seed=s, **common) for s in seeds]
    ablations = [run_experiment(jobs, resumes, epsilon=0.0, seed=s, **common) for s in seeds] if args.epsilon else None
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "experiment.json").write_text(json.dumps({"runs": mains, "no_exploration": ablations}, indent=1),
                                         encoding="utf-8")
    (out / "report.md").write_text(report(mains, ablations), encoding="utf-8")
    print(report(mains, ablations))


def _bot_states(users: dict[int, dict]) -> dict[int, UserState]:
    ids = [cid for cid, u in users.items() if u["resume"]]
    vecs = embed_queries([users[c]["resume"] for c in ids]) if ids else []
    return {cid: UserState(v, users[cid]["prefs"]) for cid, v in zip(ids, vecs, strict=True)}


def cmd_train_bot(args):
    """Train on real feedback from jobradar-bot's database."""
    jobs = load()
    imps, users = load_bot_events(args.bot_db)
    states = _bot_states(users)
    imps = [i for i in imps if i.user in states and i.job_id in jobs.row]  # resume needed, job in snapshot
    if len(imps) < MIN_IMPRESSIONS and not args.force:
        sys.exit(f"only {len(imps)} usable impressions, need {MIN_IMPRESSIONS} (use --force to train anyway)")
    counts = Counts(imps, jobs)
    X, y = build_examples(imps, lambda uid: UserState(states[uid].resume_vec, dict(states[uid].prefs)), jobs, counts)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    Ranker("logreg").fit(X, y).save(MODEL_PATH)
    print(f"trained on {len(y)} impressions from {len({i.user for i in imps})} users, positive rate {y.mean():.2f}")


def cmd_recommend(args):
    jobs, model = load(), Ranker.load(MODEL_PATH)
    imps, users = load_bot_events(args.bot_db)
    states = _bot_states({args.chat_id: users[args.chat_id]})
    if args.chat_id not in states:
        sys.exit("that user has no resume saved in the bot")
    history = [i for i in imps if i.user == args.chat_id and i.job_id in jobs.row]
    state, seen = replay_state(history, states[args.chat_id], jobs)
    cand = candidates(np.argsort(-(jobs.emb @ state.resume_vec)), seen, 50)
    counts = Counts([i for i in imps if i.job_id in jobs.row], jobs)
    scores = model.score(build(state, jobs, cand, np.ones(len(cand)), counts.values(cand)))
    top = list(np.argsort(-scores)[: args.k])
    # exploration slot: sometimes show something the model wouldn't pick, so future training data
    # isn't only the model's own choices (see the exploration table in results/report.md)
    rng = np.random.default_rng()
    if rng.random() < args.epsilon:
        top[-1] = rng.choice([i for i in range(len(cand)) if i not in top])
    for idx in top:
        m = jobs.meta[cand[idx]]
        print(f"{scores[idx]:.2f}  {m['title']} - {m['company']} ({m['level']}, {m['location']})")


def main():
    parser = argparse.ArgumentParser(prog="recs")
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("snapshot", help="copy open jobs + embeddings from the jobradar database")
    p.add_argument("--db", default="postgresql://jobradar:jobradar@127.0.0.1:5442/jobradar")
    p.set_defaults(func=cmd_snapshot)
    sub.add_parser("embed-profiles", help="embed profiles/*.txt with the same model as jobradar").set_defaults(
        func=cmd_embed_profiles)
    p = sub.add_parser("experiment", help="simulated users -> train -> evaluate")
    p.add_argument("--per-profile", type=int, default=60)
    p.add_argument("--sessions", type=int, default=10)
    p.add_argument("--epsilon", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--seeds", type=int, default=3)
    p.set_defaults(func=cmd_experiment)
    p = sub.add_parser("train-bot", help="train on real feedback from jobradar-bot's database")
    p.add_argument("bot_db")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_train_bot)
    p = sub.add_parser("recommend", help="top jobs for one bot user")
    p.add_argument("bot_db")
    p.add_argument("chat_id", type=int)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--epsilon", type=float, default=0.2)
    p.set_defaults(func=cmd_recommend)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
