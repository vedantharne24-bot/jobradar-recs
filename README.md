# jobradar-recs

Personalised job ranking for [jobradar](https://github.com/vedantharne24-bot/jobradar) /
[jobradar-bot](https://github.com/vedantharne24-bot/jobradar-bot). Today jobradar ranks jobs by how
similar they are to your resume. This learns from what you actually do with the jobs you're shown
(**Save**, **Not for me**, **Applied** in the bot) and re-ranks with that.

> **Read this first: the results below are from simulated users.** The bot doesn't have enough real
> users yet, so the experiment simulates them. The pipeline also reads the bot's real feedback log
> (`recs train-bot`), and that's what it's meant to run on once there's data. The simulation shows the
> method works when preferences exist that the resume doesn't reveal. It says nothing about how real
> students behave.

## How it works

```
jobradar index ──snapshot──> 9.7k jobs + embeddings
                                    │
user's resume ──embed──> top 50 by similarity ──> features ──> ranker ──> top 5 (+1 exploration slot)
                                                    ▲
             history: saved / applied / "not for me" jobs, stated level + location, popularity
```

**Features** ([`features.py`](recs/features.py)): similarity to the resume (today's ranking),
similarity to jobs the user saved or applied to, and to jobs they rejected; whether the job is senior or
entry level; match with the stated (or inferred) level and location; how often they've saved jobs at
that company; the job's popularity across users; and the slot it was shown in.

**Model** ([`model.py`](recs/model.py)): a pointwise classifier for P(save or apply), either logistic
regression or gradient-boosted trees.

Three details that matter more than the model:

- **No peeking at the future.** Training replays each user's sessions in order, and a session's rows only
  see feedback from earlier sessions ([`training.py`](recs/training.py)). There's a test for it.
- **Leave-one-out popularity.** A job's popularity in a training row leaves out that row's own label,
  otherwise the model learns "popular = the answer".
- **Position bias.** Slot 1 gets tapped more just for being first (in the simulation, 23% of slot-1
  impressions get a Save or Apply vs 7% in slot 5). The slot is a training feature, and every job is
  scored as if shown in slot 1, so jobs are compared as equals.

**Exploration.** The logging policy sometimes puts a random job from the rest of the pool in slot 5.
Without that, the training data only ever contains jobs the current ranker already liked.

## The simulation ([`simulate.py`](recs/simulate.py))

300 users built from 5 sample student resumes. Each one also gets things the system can't see: a hidden
taste (a cluster of jobs they like more than their resume suggests), two favourite companies, the level
and location they really want, and only some of that stated as preferences. Each session shows 5 jobs
using today's ranking. The user looks at each slot with decreasing probability, then saves, applies or
rejects based on a utility that combines resume fit, hidden taste, level, location and company. That
utility is my assumption, and the ranker can only discover what the simulation put in. That's why
the real-data path matters.

## Results (simulated, mean ± sd over 3 seeds)

10 sessions per user, trained on the first 8. "Next recommendation" ranks each user's next 50 candidates
and scores them against their hidden preferences, which is only possible in a simulation. Full output
in [`results/report.md`](results/report.md).

| ranker | returning users nDCG@5 | new users nDCG@5 |
|---|---|---|
| resume similarity (what jobradar does now) | 0.121 ± 0.006 | 0.277 ± 0.003 |
| popularity | 0.299 ± 0.020 | 0.493 ± 0.016 |
| **logistic regression** | **0.572 ± 0.013** | **0.555 ± 0.025** |
| gradient-boosted trees | 0.440 ± 0.042 | 0.430 ± 0.018 |
| oracle (true hidden utility) | 1.0 | 1.0 |

On held-out logged feedback, which is the metric available with real data too, logistic regression
reaches AUC 0.818 vs 0.534 for resume similarity.

What I take from it:

- **Feedback carries information the resume doesn't.** For returning users the biggest weight is
  similarity to what they've saved before.
- **New users gain too**, without any history: the model learned that students skip senior roles
  (`is_senior` has a negative weight), which is the seniority problem jobradar has.
- **Popularity is a strong, cheap baseline.** It would be the first thing to ship with only a little data.
- **The gradient-boosted model loses to logistic regression** with these 12k training rows and wasn't
  tuned. More data or regularisation might change that.
- **Exploration helped only a little** (0.572 vs 0.553 without it, about one standard deviation).
  That isn't conclusive with 3 seeds.
- Individual weights shouldn't be read one by one: `sim_pos_max` and `sim_pos_mean` overlap heavily,
  which is why one comes out negative.

## Running it

Needs the jobradar database (for the snapshot) and Ollama with `nomic-embed-text`, the same embedding
model jobradar uses.

```bash
uv sync
uv run python -m recs.cli snapshot          # jobs + embeddings from jobradar's postgres -> data/
uv run python -m recs.cli embed-profiles    # profiles/*.txt -> data/resumes.npz
uv run python -m recs.cli experiment        # simulate, train, evaluate -> results/
uv run python -m recs.cli train-bot ../jobradar-bot/jobbot.db       # real feedback (needs >= 200 impressions)
uv run python -m recs.cli recommend ../jobradar-bot/jobbot.db 123456 # top 5 for one bot user
```

Tests (`uv run pytest`) use a small synthetic job set, so they need neither the database nor a model.

## Not done yet

- Not wired into the bot. `match_my_profile` still uses jobradar's ranking; the next step is calling
  this ranker there once there's enough real feedback to train on.
- No off-policy correction (inverse propensity weighting) for the logged AUC. The exploration slot
  logs its picks (`explore=True`), so it could be added.
- The 5 resumes behind the 300 simulated users are too few to say much about diversity.
