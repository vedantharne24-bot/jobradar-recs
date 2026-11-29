# Recommender experiment (simulated users)

300 simulated users x 10 sessions of 5 jobs (15000 impressions, about 16% saved or applied), trained on the first 8 sessions, exploration 0.2. Mean ± sd over seeds [1, 2, 3].

## Next recommendation, scored against the users' hidden preferences

| ranker | returning users nDCG@5 | recall@5 | new users nDCG@5 | recall@5 |
|---|---|---|---|---|
| resume similarity (today) | 0.121 ± 0.006 | 0.156 ± 0.003 | 0.277 ± 0.003 | 0.383 ± 0.002 |
| popularity | 0.299 ± 0.020 | 0.360 ± 0.025 | 0.493 ± 0.016 | 0.647 ± 0.016 |
| logreg | 0.572 ± 0.013 | 0.649 ± 0.014 | 0.555 ± 0.025 | 0.707 ± 0.034 |
| gbdt | 0.440 ± 0.042 | 0.522 ± 0.050 | 0.430 ± 0.018 | 0.535 ± 0.007 |
| oracle (upper bound) | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |

## Held-out logged feedback (AUC of predicting save / apply)

| model | AUC |
|---|---|
| resume similarity | 0.534 ± 0.004 |
| logreg | 0.818 ± 0.007 |
| gbdt | 0.761 ± 0.002 |

## Exploration: logging with epsilon 0.2 vs 0.0

| ranker, returning users nDCG@5 | with exploration | without |
|---|---|---|
| logreg | 0.572 ± 0.013 | 0.553 ± 0.015 |
| gbdt | 0.440 ± 0.042 | 0.413 ± 0.067 |

## Logistic regression weights (standardised features, seed 1)

| feature | weight |
|---|---|
| sim_pos_mean | 1.98 |
| has_history | -1.007 |
| sim_pos_max | -0.834 |
| is_senior | -0.673 |
| position | -0.505 |
| location_match | 0.339 |
| popularity | 0.214 |
| sim_neg_max | -0.209 |
| company_pos | 0.197 |
| is_student_level | 0.182 |
| sim_resume | 0.09 |
| level_match | 0.071 |
