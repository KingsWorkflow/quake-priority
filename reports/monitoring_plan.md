# Quake Priority Monitoring Plan

## Baseline

The initial LightGBM validation baseline was measured on districts held out by
`GroupShuffleSplit` with seed 42. PR-AUC was 0.5401, severe recall was 0.8219,
severe precision was 0.5097, and precision at the top 20% was 0.5516.

## Checks

| Check | Metric | Frequency | Alert |
|---|---|---|---|
| Input drift | PSI per feature | Weekly | PSI > 0.2 |
| Prediction drift | Share predicted severe | Daily | More than 10 percentage points from baseline |
| Data quality | Missing/null rate and unseen categories | Daily | Missing or unseen rate > 5% |
| Performance | Recall and PR-AUC on labelled surveys | Per event | Recall drop > 10 percentage points or PR-AUC regression |
| Service health | Request latency and error rate | Continuous | p95 latency > 500 ms or error rate above baseline |

## Retraining

Retrain when new labelled survey data is available, input or prediction drift
remains sustained across two checks, or severe recall drops by more than 10
percentage points. Re-run the fixed district split and compare against the
baseline before promoting a model.

## Operations

The API and model version should be logged for every prediction. Batch summaries
should record feature null rates, unseen categories, predicted severe share,
latency, and model version. Human inspection teams retain authority; predictions
must not replace professional structural assessment.
