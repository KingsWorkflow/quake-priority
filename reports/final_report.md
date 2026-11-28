# Quake Priority: Final Report

## Objective

Quake Priority estimates whether a building is likely to receive earthquake damage
grade 4 or 5 from pre-earthquake structural attributes. It provides decision
support for inspection prioritisation.

## Data and validation

The project uses the 2015 Nepal earthquake building survey. A district-grouped
test split ensures that test districts are unseen during training. Post-earthquake
floor counts and height, the building identifier, and damage grade (after target
creation) are excluded from model features.

## Model

Numeric features use median imputation and scaling. Categorical features use
most-frequent imputation and one-hot encoding. The candidate set includes majority
class, logistic regression, and balanced LightGBM models. The final saved artifact
is a scikit-learn pipeline containing preprocessing and the LightGBM classifier.

## Held-out results

| Model | PR-AUC | Severe recall | Severe precision |
|---|---:|---:|---:|
| Majority class | 0.3731 | 1.0000 | 0.3731 |
| Logistic regression | 0.5174 | 0.8824 | 0.4870 |
| LightGBM | 0.5401 | 0.8219 | 0.5097 |

LightGBM achieved the highest PR-AUC and precision at top-k (0.5516), while
remaining above the requested severe recall target of 0.80.

## Deployment

FastAPI exposes single and CSV batch prediction, health, and model metadata
endpoints. The Docker image runs the API on port 8000. MLflow stores experiment
parameters and metrics locally under `mlruns`.

## Limitations and safeguards

The model is trained on one 2015 survey and may not generalise to other regions
or future construction practices. District-level performance should be reviewed
before operational use. Predictions are triage support and must not replace
licensed structural inspection.
