# Project Plan: Quake Priority Building Damage Triage

**Repo:** `/home/prashanna-server/dev/quake-priority`  
**Owner:** Prashanna Dhami  
**Status:** Draft | **Course:** Applied Machine Learning, End-to-End ML System  

---

## 1. Purpose

Predict whether a building is likely to suffer **severe earthquake damage** (grades 4–5) from pre‑earthquake structural attributes, served via a documented, containerised FastAPI endpoint so inspection teams can prioritise visits before an earthquake. The system also flags vulnerable building types for retrofit programmes.

---

## 2. Goals & Success Criteria  *(PRD §5, §11)*

| Goal | Target |
|---|---|
| **G1** Predict binary severe damage (grades 4–5) from pre‑earthquake features. | Majority class baseline vs. LightGBM recall ≥ 0.80 on held‑out test districts. |
| **G2** Achieve high recall on severe buildings at acceptable precision. | Recall ≥ 0.80, precision above the majority‑class baseline. |
| **G3** Serve predictions through a documented, containerised API. | `POST /predict`, `POST /predict/batch`, `GET /health`, `GET /model-info` return probability, label, priority tier. |
| **G4** Track experiments, ensure reproducibility, and provide a monitoring plan. | MLflow logs params/metrics/artifacts; single‑command training (`make train`); unit tests. |

**Success criteria**
- Beats all baselines on PR‑AUC and severe recall on held‑out test districts.
- Public API returns valid predictions.
- All deliverables reproducible from the README.
- Indicative target: recall(severe) ≥ 0.80, precision above baseline.

---

## 3. Functional Requirements → Tasks  *(PRD §7, FR1–FR14)*

| ID | Requirement | Owner / Artifact |
|---|---|---|
| FR1 | Ingest and validate raw data, with schema and null checks | `src/data.py::load_raw`, `notebooks/01_eda.ipynb c3`, `tests/test_features.py` |
| FR2 | Build binary target and drop leaky columns | `build_target`, `drop_leaky`, `notebooks/01_eda.ipynb c5` |
| FR3 | Train/validation/test split grouped by district | `grouped_split` (fixed), `train.py`, `notebooks/01_eda.ipynb c9` |
| FR4 | scikit-learn pipeline: imputation, encoding, model | `preprocessor` in `src/data.py`, `notebooks/01_eda.ipynb c12` |
| FR5 | Baselines: majority class, rule‑based, logistic regression | `c5`, `c15`, `c19` cells |
| FR6 | Gradient boosting model (LightGBM/XGBoost) with class weights | `LGBMClassifier(class_weight='balanced')` in `train.py`, `c22` |
| FR7 | Experiment tracking (MLflow or W&B): params, metrics, artifacts | `mlflow.set_tracking_uri("./mlruns")` in `train.py` |
| FR8 | `POST /predict` returns probability, label, priority tier | `app/main.py`, `schemas.py` |
| FR9 | `POST /predict/batch` accepts CSV, returns ranked list | `notebooks/02_baselines.ipynb` (TBD) |
| FR10 | `GET /health` and `GET /model-info` | `app/main.py` endpoints |
| FR11 | Threshold selectable by top‑k inspection capacity | `PRIORITY_CUTOFFS` / threshold tuning step |
| FR12 | SHAP explanations for global feature importance | `evaluate.py` / `notebooks/03_modeling.ipynb` |
| FR13 | Dockerfile and public deployment | `Dockerfile`, `docker build`, `serve` make target |
| FR14 | Monitoring plan document | `reports/monitoring_plan.md` |

---

## 4. Data & Pre‑processing  *(README §10, §19)*

- **Source:** 2015 Nepal Earthquake building survey, National Planning Commission — https://eq2015.npc.gov.np/#/download. Used dataset: **www.kaggle.com/datasets/domingosnhamussusa/earthquake-damage-in-nepal** (single file, 17 columns).
- **CSV location:** `data/raw/NepalEarthquakeDamage2015.csv` (not yet committed; place once downloaded).
- **Columns:** Numeric `count_floors_pre_eq, age_building, plinth_area_sq_ft, height_ft_pre_eq`; Categorical `land_surface_condition, foundation_type, roof_type, ground_floor_type, other_floor_type, position, plan_configuration`; Excluded (leakage) `count_floors_post_eq, height_ft_post_eq`; Identifier `building_id`.
- **Target:** `damage_grade >= 4` → `severe = 1`, else `0`; drop `damage_grade`.
- **Split:** GroupShuffleSplit on `district_id` (test_size=0.2, seed=42) so test districts are unseen.
- **Features:** Numeric + categorical pipelines (median imputer + StandardScaler; most_frequent imputer + OneHotEncoder `handle_unknown="ignore"`).

---

## 5. Modeling  *(PRD §9, §23)*

| Step | Detail |
|---|---|
| Baseline A | Majority class predictor. |
| Baseline B | Rule‑based heuristic: flag severe when `foundation_type` contains "Mud" or `position == "Not attached"`. |
| Baseline C | Logistic regression (`LogisticRegression(class_weight='balanced', max_iter=1000)`). |
| Main model | LightGBM `LGBMClassifier(objective='binary', metric='binary_logloss', boosting_type='gbdt', num_leaves=31, learning_rate=0.05, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5, verbose=-1, class_weight='balanced')`. |
| Tuning | Small random/Optuna search (light); threshold set by inspection capacity (e.g., top 20% of buildings). |
| Output | `joblib.dump(model, MODEL_PATH)` → `models/model.joblib`. |

---

## 6. Evaluation  *(PRD §10, §81)*

- **Metrics:** Recall (severe), Precision (severe), PR‑AUC, Precision@top‑k, Macro‑F1 (if five‑class extension later).
- **Threshold:** Selectable by top‑k inspection capacity (default ≈ 20% of buildings).
- **Error analysis:** By district, building age, foundation type, floors; SHAP global feature importance.

---

## 7. API  *(README §108–130, PRD §12)*

- `POST /predict` – JSON of request fields → `{severe_probability, prediction, priority, model_version}`.
- `POST /predict/batch` – CSV upload → ranked output.
- `GET /health`, `GET /model-info`.
- FastAPI app at `app/main.py`; Pydantic schemas at `app/schemas.py`.

---

## 8. Experiment Tracking  *(FR7)*

- MLflow tracking URI `./mlruns`; log parameters, metrics, model artifact, plots.
- Screenshots in `reports/figures/`.

---

## 9. Docker & Deployment  *(FR13, README §102–106, Makefile `docker-build`)*

```bash
docker build -t quake-priority .
docker run -p 8000:8000 quake-priority
```

Makefile targets: `train`, `test`, `serve`, `docker-build`, `clean`.

---

## 10. Monitoring  *(PRD §13, §135)*

| Check | Metric | Frequency | Alert |
|---|---|---|---|
| Input drift | PSI per feature | Weekly | PSI > 0.2 |
| Prediction drift | Share predicted severe | Daily | ±10 pts from baseline |
| Data quality | Null rate, unseen categories | Daily | > 5% |
| Performance | Recall, PR‑AUC on new labelled surveys | Per event | Recall drop > 10% |
| Service health | Latency, error rate | Continuous | p95 > 500 ms |

**Retraining trigger:** new survey data, sustained drift, or performance drop.

---

## 11. Timeline  *(PRD §17, expanded)*

| Hours | Task |
|---|---|
| 0–1 | Setup, charter (repo clone, venv, `pip install -r requirements.txt`, Dockerfile, README update) |
| 1–3 | EDA, target, leakage check (notebook 01, `load_raw`, `build_target`) |
| 3–5 | Split, pipeline, baselines (fixed `grouped_split`, `train.py`, notebook 01 continued) |
| 5–8 | LightGBM and tracking (train, MLflow logging, `model.joblib`) |
| 8–10 | Error analysis, SHAP, threshold selection (notebook 02/03) |
| 10–13 | API and tests (FastAPI app, `schemas.py`, `pytest`) |
| 13–15 | Docker and deployment (docker build, serve) |
| 15–17 | Monitoring plan (update `reports/monitoring_plan.md`) |
| 17–21 | Report (final report 4–6 pages, figures) |
| 21–24 | Final check and submit |

---

## 12. Deliverables

- ✅ Repo source code: `src/{config,data,features,train,evaluate,predict,monitor}.py`
- ✅ Notebooks: `01_eda.ipynb`, `02_baselines.ipynb`, `03_modeling.ipynb`
- ✅ Training script: `python -m src.train` (with MLflow logging)
- ✅ FastAPI app: `app/main.py`, `app/schemas.py`
- ✅ Saved pipeline: `models/model.joblib`
- ✅ Docker image: `docker build -t quake-priority .`
- ✅ Monitoring plan: `reports/monitoring_plan.md`
- ✅ Final report (4–6 pages): `reports/final_report.pdf`
- ✅ Unit tests: `tests/test_features.py`, `tests/test_api.py`
- ✅ Figures screenshots: `reports/figures/`

---

## 13. Risks & Mitigations  *(PRD §14)*

| Risk | Mitigation |
|---|---|
| Leakage from post‑earthquake columns (`count_floors_post_eq`, `height_ft_post_eq`) | Drop them in `drop_leaky()`; document removal. |
| Class imbalance | `class_weight='balanced'`, PR‑AUC, threshold tuning. |
| Limited feature set | Feature engineering (per-cell engineered features); note as limitation; optional join with richer table. |
| Data from 2015 only | Position as decision aid; plan retraining after new survey data. |
| Geographic generalisation | District-grouped split; per-district error report. |
| Fairness across districts | Review per-district error rates; human oversight. |
| Misuse as sole safety decision | Disclaimer; non-substitute for professional structural inspection. |

---

## 14. Dependencies & Environment

- Python 3.11 slim (`python:3.11-slim`).
- Packages (pinned in `requirements.txt`):
  ```
  pandas==2.2.2, numpy==1.26.4, scikit-learn==1.5.2,
  lightgbm==4.5.0, mlflow==2.16.2, fastapi==0.110.0,
  uvicorn==0.29.0, pydantic==2.10.1, joblib==1.4.2,
  pytest==7.4.2, httpx==0.27.2, shap==0.46.0,
  matplotlib==3.9.2, seaborn==0.13.2, jupyter==1.1.1
  ```
- Fixed random seed (42) in `src/config.py`, `src/utils.py`, `train.py`.

---

## 15. Next Steps

1. Place `data/raw/NepalEarthquakeDamage2015.csv` into `data/raw/` and run `python -m src.train`.
2. Verify `models/model.joblib` exists; run `uvicorn app.main:app --reload` to confirm `POST /predict` returns probabilities/priorities.
3. Execute `pytest`; fix any failures.
4. Run notebooks `01_eda.ipynb` and `02_baselines.ipynb`; fill **Key Findings** in `01_eda.ipynb` cell 25.
5. Generate SHAP explanations (`evaluate.py` / `03_modeling.ipynb`).
6. Update `reports/monitoring_plan.md` with actual PSI/performance numbers.
7. Produce final report `reports/final_report.pdf` (4–6 pages).
8. Build Docker image and verify `GET /health` and `GET /model-info`.

---

*Last updated 2026-11-28. All files consistent with project title "Quake Priority".*
