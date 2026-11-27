# PRD: Quake Priority

**Version:** 1.0 | **Owner:** Prashanna Dhami | **Status:** Draft | **Course:** Applied Machine Learning, End-to-End ML System

## 1. Overview
A machine learning system that predicts whether a building is likely to suffer **severe earthquake damage** from its pre-earthquake structural attributes. A deployed API returns a probability and a priority tier so that inspection teams can decide which buildings to assess first.

## 2. Problem Statement
After a major earthquake, thousands of buildings need inspection, but engineers and relief teams are few. Without a prioritisation method, dangerous buildings may be inspected late. The same predictions, run before an earthquake, can flag vulnerable building types for retrofit programmes.

## 3. Users and Personas
| Persona | Need | Action taken on prediction |
|---|---|---|
| Municipal engineer | Rank buildings for inspection | Schedule inspection visits by priority |
| Red Cross / NGO assessor | Decide where to deploy limited teams | Allocate teams to high-risk wards |
| Local government planner | Identify vulnerable building types | Target retrofit and awareness programmes |

## 4. Decision Supported
"Which buildings should be inspected first, and which may need evacuation or retrofit?"

## 5. Goals and Non-Goals
**Goals**
- G1. Predict binary severe damage (grades 4-5) from pre-earthquake features.
- G2. Achieve high recall on severe buildings at acceptable precision.
- G3. Serve predictions through a documented, containerised API.
- G4. Track experiments, ensure reproducibility, and provide a monitoring plan.

**Non-Goals**
- Real-time seismic prediction or earthquake forecasting.
- Replacing professional structural engineering assessment.
- Image-based damage detection.
- A production-grade GIS platform.

## 6. Data
- **Source:** 2015 Nepal earthquake building damage survey, National Planning Commission (https://eq2015.npc.gov.np/#/download). Used dataset: www.kaggle.com/datasets/domingosnhamussusa/earthquake-damage-in-nepal (single file, 17 columns).
- **Unit of analysis:** one building.
- **Target:** `damage_grade` converted to `severe` = 1 if grade 4 or 5, else 0.
- **Group column (split only):** `district_id`.

| Type | Columns |
|---|---|
| Numeric | count_floors_pre_eq, age_building, plinth_area_sq_ft, height_ft_pre_eq |
| Categorical | land_surface_condition, foundation_type, roof_type, ground_floor_type, other_floor_type, position, plan_configuration |
| Excluded (leakage) | count_floors_post_eq, height_ft_post_eq |
| Excluded (identifier) | building_id |

**Engineered features (optional):** height per floor, plinth area per floor, age bucket.

## 7. Functional Requirements
| ID | Requirement | Priority |
|---|---|---|
| FR1 | Ingest and validate raw data, with schema and null checks | Must |
| FR2 | Build binary target and drop leaky columns | Must |
| FR3 | Train/validation/test split grouped by district | Must |
| FR4 | scikit-learn pipeline: imputation, encoding, model | Must |
| FR5 | Baselines: majority class, rule-based, logistic regression | Must |
| FR6 | Gradient boosting model (LightGBM/XGBoost) with class weights | Must |
| FR7 | Experiment tracking (MLflow or W&B): params, metrics, artifacts | Must |
| FR8 | `POST /predict` returns probability, label, priority tier | Must |
| FR9 | `POST /predict/batch` accepts CSV, returns ranked list | Should |
| FR10 | `GET /health` and `GET /model-info` | Should |
| FR11 | Threshold selectable by top-k inspection capacity | Should |
| FR12 | SHAP explanations for global feature importance | Should |
| FR13 | Dockerfile and public deployment | Must |
| FR14 | Monitoring plan document | Must |

## 8. Non-Functional Requirements
- **Reproducibility:** fixed seeds, pinned `requirements.txt`, single-command run.
- **Latency:** single prediction under 200 ms.
- **Portability:** runs in Docker on any machine.
- **Documentation:** README, model card, and 4-6 page report.
- **Testing:** unit tests for preprocessing and API.

## 9. Modelling Approach
1. Baseline A: predict majority class.
2. Baseline B: rule-based (e.g. mud-mortar or older buildings flagged severe).
3. Baseline C: logistic regression.
4. Main: LightGBM with class weights and small random/Optuna search.
5. Optional: five-class extension and MLP comparison.

## 10. Evaluation
| Metric | Why |
|---|---|
| Recall (severe) | Missing a dangerous building is the costliest error |
| Precision (severe) | Controls wasted inspections |
| PR-AUC | Robust to class imbalance |
| Precision@top-k | Matches limited inspection capacity |
| Macro-F1 (if 5-class) | Balanced multi-class view |

**Cost of errors:** a false negative risks lives; a false positive wastes an inspector's visit. The decision threshold is set by inspection capacity (e.g. top 20% of buildings).

**Error analysis:** by district, building age, foundation type, and floors.

## 11. Success Criteria
- Beats all baselines on PR-AUC and severe recall on the held-out test districts.
- Public API returns valid predictions.
- All deliverables reproducible from the README.
- Target (indicative): recall on severe class >= 0.80 with precision above baseline. Final targets set after baseline results.

## 12. API Specification
**POST /predict** request:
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
Response:
```json
{"severe_probability": 0.78, "prediction": 1, "priority": "High", "model_version": "1.0.0"}
```
Priority tiers: High (above threshold), Medium, Low, set from probability cut-offs.

## 13. Monitoring Plan
| Check | Metric | Frequency | Alert |
|---|---|---|---|
| Input drift | PSI per feature | Weekly | PSI > 0.2 |
| Prediction drift | Share predicted severe | Daily | +/- 10 pts from baseline |
| Data quality | Null rate, unseen categories | Daily | > 5% |
| Performance | Recall, PR-AUC on new labelled surveys | Per event | Recall drop > 10% |
| Service health | Latency, error rate | Continuous | p95 > 500 ms |

**Retraining trigger:** new survey data, sustained drift, or performance drop.

## 14. Risks and Mitigations
| Risk | Mitigation |
|---|---|
| Leakage from post-earthquake columns | Drop them; document |
| Class imbalance | Class weights, PR-AUC, threshold tuning |
| Limited feature set | Feature engineering; note as limitation; optional join with richer table |
| Data from 2015 only | Position as decision aid; plan retraining |
| Geographic generalisation | District-grouped split |
| Fairness across districts | Per-district error report |
| Misuse as sole safety decision | Disclaimer; human inspection required |

## 15. Ethics and Limitations
Predictions are probabilistic and must not replace professional inspection. Data is aggregated survey data without personal information. Performance may differ for regions and construction practices outside the surveyed districts.

## 16. Deliverables
Repo, notebooks, source code, experiment tracking evidence, saved pipeline, FastAPI app, Dockerfile, monitoring plan, README, final report (4-6 pages), demo video or live URL.

## 17. Timeline (24-hour plan)
| Hours | Task |
|---|---|
| 0-1 | Setup, charter |
| 1-3 | EDA, target, leakage check |
| 3-5 | Split, pipeline, baselines |
| 5-8 | LightGBM and tracking |
| 8-10 | Error analysis, SHAP, threshold |
| 10-13 | API and tests |
| 13-15 | Docker and deployment |
| 15-17 | Monitoring plan |
| 17-21 | Report |
| 21-24 | Final check and submit |
