# Quake Priority — Final Project Report

**Decision-support prototype | Report date: 28 November 2026**

**Live dashboard:** [quake-priority.streamlit.app](https://quake-priority.streamlit.app/)

**Project owner:** Prashanna Dhami

## 1. Recommendation

**Do not use Quake Priority as an operational safety decision-maker yet.** The dashboard is online and the model meets the project’s initial held-out recall target, so it is suitable for demonstrations and a supervised, non-binding pilot in which qualified inspectors retain control. Before using its ranks to dispatch teams, the department should validate it on current local building data and a genuinely independent event or region, resolve the label and licensing issues below, and approve a capacity-based operating threshold. The district holdout shows substantial variation: severe recall ranges from 66.5% to 89.3% across its three test districts, and is only 47.8% for buildings aged 10 years or less. A missed high-risk building can have severe consequences; these results do not yet justify relying on the model to determine who is inspected or evacuated.

## 2. Problem and charter

After an earthquake, inspection teams have limited time and cannot assess every building at once. The system estimates the probability of severe damage—survey damage grades 4 or 5—from reported pre-earthquake structural characteristics, then ranks a supplied building register so teams can decide where to inspect first. It does **not** forecast earthquakes, assess observed damage from imagery, or establish that a building is safe.

The project charter names Prashanna Dhami as project owner. Municipal engineers, emergency-response coordinators, and local government are the intended users; the responsible department or incident lead must own deployment and retain the final inspection and evacuation decisions. The project’s stated success targets are severe-class recall of at least 0.80, precision above the majority baseline, useful ranking at constrained capacity, valid API predictions, and reproducible training.

On the current fixed test split, the LightGBM model reaches 0.8219 severe recall and 0.5097 precision, above the majority-class precision of 0.3731. That is a successful prototype result, not an operational acceptance test. **Proposed release gates:** require evaluation on recent, representative local data; agree on an inspection-capacity-based threshold; set minimum acceptable recall and slice-level performance with the department; verify data rights and input quality; and confirm that the on-call team can monitor the service. Pause model-directed prioritisation if these gates fail, if severe recall falls by more than 10 percentage points from the approved baseline, or if material data drift or a new subgroup failure is found. Use an ordinary professional inspection process while the system is paused.

## 3. Data

The training source is the 2015 Nepal earthquake building-damage survey attributed to Nepal’s National Planning Commission and distributed in a 17-column Kaggle mirror ([official survey portal](https://eq2015.npc.gov.np/#/download); [Kaggle dataset](https://www.kaggle.com/datasets/domingosnhamussusa/earthquake-damage-in-nepal)). The local source file has **762,106 rows**, **17 columns**, and is **122,597,042 bytes** (about 117 MiB). It contains 11 districts and one row per building. All 762,106 building IDs are unique. The raw survey is excluded from Git; only the synthetic upload template is distributed with the application.

`damage_grade` is transformed into `severe = 1` for grades 4–5 and `0` for grades 1–3. The known-label distribution is 459,610 severe and 302,484 non-severe buildings; 12 records have no damage grade. The data also has one missing value each in `position` and `plan_configuration`. The preprocessing pipeline imputes missing feature values, but the training target builder currently retains missing damage grades and effectively labels those records non-severe. The exploratory notebook drops these 12 rows, so the notebook and training path are inconsistent. This is a small fraction of the data but a real label-quality defect: correct it and retrain before any operational evaluation.

There are no date or survey-time fields in the source, so a point-in-time audit cannot establish when each characteristic was observed or whether a record would have been available at a real dispatch decision. The model input is explicitly allow-listed to pre-event features. Post-earthquake floor count and height are excluded, as are the post-event condition field, damage grade after target construction, and building ID. `district_id` is used to form groups and is present in the API schema, but is not a model feature. This reduces obvious target leakage; it does not replace a timestamped data lineage audit.

The split is a single `GroupShuffleSplit`: 80% training / 20% test by district, seed 42. The held-out districts are 12, 24, and 31; 228,365 rows are in test. This is more informative than a random building split for geographic transfer, but it is not temporal validation and tests only three districts from the same historical survey. The severe rate is 70.15% in train and 37.31% in test, compared with about 60.31% overall. That large difference signals meaningful district-level distribution shift. The source README asks users to check and cite the original data source before redistribution; a clear reuse license for the dataset was not established in this project. The code’s MIT license should not be read as licensing the survey data.

## 4. Preparation and features

The prediction unit is a building. The 11 permitted model inputs comprise four numeric fields—pre-event floor count, building age, plinth area, and pre-event height—and seven categorical fields—land surface condition, foundation type, roof type, ground-floor type, other-floor type, position, and plan configuration.

Numeric values are median-imputed and standardized. Categorical values are imputed with the most frequent category and one-hot encoded; unknown categories are ignored at inference rather than causing the pipeline to fail. The transformations are inside a scikit-learn `ColumnTransformer` and pipeline, so training and inference use the same fitted preprocessing. Scaling is particularly useful for the logistic-regression comparator; it is not expected to be a key advantage for tree-based LightGBM. No optional ratios or age buckets from the project brief were added, keeping the feature set interpretable and tied to fields present in the upload template.

An available global SHAP summary ranks encoded foundation type, ground-floor type, building age, and pre-event floor count among the most influential features in its displayed model. This is an exploratory attribution view, not evidence that these characteristics cause damage or that the plot is guaranteed to describe the exact deployed artifact. It should be regenerated and versioned alongside a future model release. See [the SHAP summary figure](figures/shap_summary.png).

## 5. Modelling

Three models are recorded in the MLflow training run:

| Model | PR-AUC | Severe recall | Severe precision | Precision in top 20% |
|---|---:|---:|---:|---:|
| Majority-class baseline | 0.3731 | 1.0000 | 0.3731 | 0.3731 |
| Balanced logistic regression | 0.5174 | 0.8824 | 0.4870 | 0.5447 |
| Class-balanced LightGBM | **0.5401** | 0.8219 | **0.5097** | **0.5516** |

The majority baseline predicts every building as severe. It provides perfect recall by definition but is not a useful inspection ranking. An exploratory rule based on mud foundations or unattached position reached approximately 0.99 recall and 0.39 precision on the notebook test split; it is not part of the logged final model comparison and is not the selected model.

The selected estimator is LightGBM with binary objective, GBDT boosting, 31 leaves, learning rate 0.05, feature fraction 0.8, bagging fraction 0.8, bagging frequency 5, and balanced class weights. Parameters are fixed in `src/config.py`; the repository does not show a hyperparameter search. The same seed-42 district split is used for evaluation. **No k-fold cross-validation or repeated splits were run, so there is no fold spread or confidence interval to report.** The metrics are one held-out estimate, not a stability guarantee. Logistic regression has higher recall, while LightGBM has the best recorded PR-AUC, precision, and top-20% precision. The final choice favors ranking quality while meeting the initial 0.80 recall target, but threshold and capacity preferences require department approval.

## 6. Evaluation and error analysis

At the model’s 0.5 classification cutoff, held-out **PR-AUC is 0.5401, severe recall is 0.8219, and severe precision is 0.5097**. The baseline PR-AUC equals the 0.3731 test prevalence. A top-20% review list contains 45,673 of 228,365 test buildings; 55.16% of that list is severe, and it captures about 29.6% of all severe buildings in the test set. This offers a capacity-oriented view: roughly 25,200 severe buildings appear in that top fifth, while many severe buildings remain outside it. The department must determine whether reviewing one fifth is realistic and what miss rate is acceptable; the project has not established a monetary or life-safety cost ratio.

Subgroup metrics below were calculated from the saved model on the same held-out split using the 0.5 cutoff. They expose important failures, but should be treated as diagnostic, not as stable estimates for future districts.

| Held-out slice | Buildings | Severe prevalence | Severe recall | Severe precision |
|---|---:|---:|---:|---:|
| District 24 | 98,019 | 53.9% | 89.3% | 62.7% |
| District 31 | 90,994 | 20.7% | 66.5% | 37.4% |
| District 12 | 39,352 | 34.5% | 76.4% | 36.0% |
| Age 0–10 years | 77,044 | 22.1% | 47.8% | 42.2% |
| Age 11–30 years | 109,005 | 41.1% | 87.4% | 49.8% |
| Age 31–60 years | 32,569 | 54.8% | 96.7% | 57.2% |
| Age 61+ years | 9,747 | 56.8% | 99.0% | 58.7% |

At the same cutoff, the model has zero severe recall for the held-out Bamboo/Timber foundation slice (21,354 buildings; 15.7% severe) and the RC foundation slice (13,464 buildings; 0.9% severe): it does not classify any of those buildings as severe. This may partly reflect the chosen threshold and class prevalence, but it is still an operational concern. Revisit calibration, thresholding, and per-group error costs before deployment, and avoid using these results to infer safety from a low score. A false negative can delay inspection of a dangerous building; a false positive consumes scarce inspection capacity. Human inspection remains mandatory.

## 7. Experiment tracking

Training is organized under the MLflow experiment `quake-priority`, with a run named `baseline-and-lightgbm`. The run logs the seed, split type and size, LightGBM parameters, metrics for majority and logistic baselines, LightGBM metrics, the scikit-learn model, and a copy of the saved joblib pipeline. The run ID in the available local tracking store is `69e0478fbfd24718b0da2916d413a8de`. The tracking store is local under `mlruns/` and ignored by Git; it is not part of the public app or a durable remote tracking service. No experiment screenshots are saved in the repository. The SHAP figure is available, but its artifact linkage to the deployed version is not recorded.

For recovery, the repository’s tracked [model artifact](../models/model.joblib) is the complete preprocessing-and-classifier pipeline (about 372 KB), not just a classifier. It is the artifact expected by the app. Retraining uses `make train` or `python -m src.train` and requires the original CSV at `data/raw/NepalEarthquakeDamage2015.csv`; obtain and verify that data under its source terms first. A future release should record a durable MLflow artifact, dataset fingerprint, code revision, split membership, threshold, and verified model checksum.

## 8. Deployment

The public [Streamlit dashboard](https://quake-priority.streamlit.app/) is the end-user interface for a single-building assessment and CSV batch triage. The overview summarizes the latest scan and offers a paginated priority list; a 100-row synthetic building-register template is available in the app and repository. It requires a prepared building register and does not create actual inspections or contact rescue teams. When reviewed for this report, the live dashboard loaded and showed that no scan was available in the current session; users need to upload and scan a register to see results.

The repository also contains a separate FastAPI service, which is **not the public Streamlit URL**. Its `/predict` endpoint accepts one building, `/predict/batch` accepts CSV, `/health` reports service health, and `/model-info` reports model metadata. The Dockerfile packages the API and model and serves Uvicorn on port 8000. To run locally, install `requirements.txt`, then use `streamlit run app/streamlit_app.py` for the dashboard or `uvicorn app.main:app --host 0.0.0.0 --port 8000` for the API. `docker build -t quake-priority .` and `docker run -p 8000:8000 quake-priority` run the containerized API.

Illustrative request to the local API:

```json
{
  "district_id": 23,
  "count_floors_pre_eq": 2,
  "age_building": 15,
  "plinth_area_sq_ft": 400,
  "height_ft_pre_eq": 18,
  "land_surface_condition": "Flat",
  "foundation_type": "Mud mortar-Stone/Brick",
  "roof_type": "Bamboo/Timber-Light roof",
  "ground_floor_type": "Mud",
  "other_floor_type": "Timber/Bamboo-Mud",
  "position": "Not attached",
  "plan_configuration": "Rectangular"
}
```

The saved model returned this example response:

```json
{
  "severe_probability": 0.6127488493,
  "prediction": 1,
  "priority": "Medium",
  "model_version": "1.0.0"
}
```

The response is an example, not a structural assessment. The API class prediction uses a 0.5 cutoff; the display priority tier uses separate configured probability cutoffs. The public Streamlit dashboard and the local/containerized API have different deployment surfaces and should be monitored separately.

## 9. Monitoring

The repository’s [monitoring plan](monitoring_plan.md) describes the operational checks below. These are runbook targets; the project does not currently demonstrate an automated production alerting pipeline.

| Check | Cadence | Trigger / action |
|---|---|---|
| Feature drift (PSI) | Weekly | PSI > 0.2: investigate input shift and data collection |
| Predicted severe share | Daily | More than 10 percentage points from baseline: investigate |
| Missing or unseen input values | Daily | Rate > 5%: check register preparation and schema |
| Performance on newly labelled surveys | Per event | Recall drop > 10 points or PR-AUC regression: pause promotion and review |
| API health | Continuous | p95 latency > 500 ms or increased errors: investigate service |

For each batch, retain model version, row count, missing/unseen-category rates, predicted severe share, and latency. Compare outcomes with professional inspection labels when available, including recall and precision by district, age, and foundation type. Retrain only after new labelled data or sustained drift/performance decline, then compare the candidate against the fixed baseline before promotion. Preserve a documented rollback path to the previous model and an inspection process that does not depend on the service.

## 10. Limitations, ethics, and next steps

This model learns from a single historical earthquake survey in 11 districts. It has not been validated on another earthquake, a later construction cohort, or current municipal registers. Geographic grouping is an improvement over random splitting, but one split with three held-out districts cannot establish broad generalization. Its severe rate differs sharply between training and test; younger buildings and some foundation slices have poor recall. The model can produce a ranking from incomplete or misclassified input, and categorical imputation or ignoring unseen categories may conceal data-quality problems.

Priorities before any operational use are: fix missing-target handling and rerun the analysis; confirm data-use rights; secure timestamped, current survey records; conduct event- or region-held-out and temporal validation; report calibration and uncertainty; agree on capacity-based thresholds with local inspectors; and independently review error and access disparities. The CSV sample is synthetic and must not be mistaken for real household or building records. Avoid publishing identifiable building-level results unnecessarily. Ensure inspection teams can override ranks and can still inspect buildings absent from or scored low by the tool.

Errors could divert scarce teams, delay assessment of unsafe structures, or create false reassurance among residents and officials. A high score is not a declaration that a building is damaged, and a low score is not a declaration that it is safe. The tool should not be used by itself for evacuation, occupancy, insurance, or aid eligibility decisions.

AI assistants were used to support software development, test validation, and drafting this report. They did not generate the survey labels, perform engineering inspections, or make deployment decisions. Model results and operational recommendations require review by the responsible department and qualified structural professionals.
