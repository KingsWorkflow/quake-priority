# Quake Priority

An end-to-end machine learning system that predicts whether a building is likely to suffer **severe earthquake damage** (grades 4-5) from its pre-earthquake attributes, served via a FastAPI endpoint to help prioritise inspections.

> **Disclaimer:** This is a decision-support tool. It does not replace professional structural inspection.

## Problem
After a major earthquake, inspectors cannot visit every building at once. This project ranks buildings by risk so teams know where to go first. Run before an earthquake, it can also flag vulnerable building types for retrofit.

## Dataset
- **Source:** 2015 Nepal Earthquake building survey, National Planning Commission - https://eq2015.npc.gov.np/#/download. Dataset: www.kaggle.com/datasets/domingosnhamussusa/earthquake-damage-in-nepal
- **Used version:** Kaggle dataset "earthquake-damage-in-nepal" (www.kaggle.com/datasets/domingosnhamussusa/earthquake-damage-in-nepal, single file, 17 columns)
- **Target:** `damage_grade` -> `severe` (1 if grade 4 or 5, else 0)
- **Leakage removed:** `count_floors_post_eq`, `height_ft_post_eq`
- **Dropped identifier:** `building_id`
- **Split:** grouped by `district_id` so test districts are unseen
- **License:** check and cite the original source before redistribution. Raw data is not committed to this repo.

## Approach
1. EDA and data validation
2. Leak-free preprocessing in a scikit-learn pipeline
3. Baselines: majority class, rule-based, logistic regression
4. Main model: LightGBM with class weights and light tuning
5. Evaluation: recall (severe), precision, PR-AUC, precision@top-k
6. Error analysis by district, age, foundation type; SHAP explanations
7. Serving with FastAPI in Docker
8. Monitoring plan for drift and performance

## Results
| Model | PR-AUC | Recall (severe) | Precision (severe) |
|---|---|---|---|
| Majority class | 0.3731 | 1.0000 | 0.3731 |
| Rule-based | TBD | TBD | TBD |
| Logistic regression | 0.5174 | 0.8824 | 0.4870 |
| LightGBM | 0.5401 | 0.8219 | 0.5097 |

Metrics come from a fixed district-grouped held-out test set (20% of districts).

## Project Structure
```
.
├── README.md
├── PRD.md
├── requirements.txt
├── Dockerfile
├── Makefile
├── data/
│   ├── raw/                # not committed
│   ├── sample_building_register.csv # 100-house synthetic upload example
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baselines.ipynb
│   └── 03_modeling.ipynb
├── src/
│   ├── config.py
│   ├── data.py             # load, validate, target creation
│   ├── features.py         # pipeline and engineered features
│   ├── train.py            # training and MLflow logging
│   ├── evaluate.py         # metrics, top-k, error analysis
│   └── monitor.py          # drift checks (PSI)
├── app/
│   ├── main.py             # FastAPI app
│   ├── schemas.py          # pydantic models
│   └── streamlit_app.py    # interactive operations dashboard
├── models/
│   └── model.joblib
├── tests/
│   ├── test_features.py
│   └── test_api.py
├── reports/
│   ├── figures/
│   ├── monitoring_plan.md
│   └── final_report.pdf
└── mlruns/
```

## Setup
```bash
git clone <your-repo-url>
cd building-quake-priority
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Place the downloaded CSV at `data/raw/NepalEarthquakeDamage2015.csv`.
Use [`data/sample_building_register.csv`](./data/sample_building_register.csv) as a
100-house synthetic example of the building-register upload format. Replace its
fictional building and location details with verified records before creating an
operational priority list. Upload and scan the register from **Batch triage**;
**Overview** summarizes the latest scan and provides a paginated risk-ranked list.
The older `data/sample_buildings.csv` filename is retained as a compatibility copy
for dashboard processes that already imported the previous path.

## Usage
```bash
# Train and log experiments
python -m src.train

# View experiment tracking
mlflow ui

# Run tests
pytest

# Start API locally
uvicorn app.main:app --reload

# Start the interactive dashboard
streamlit run app/streamlit_app.py
```
Docs at http://127.0.0.1:8000/docs
The dashboard opens at http://localhost:8501. Overview summarizes the latest scan and
provides a paginated priority list; use Batch triage to upload and scan a building register.
The dashboard also includes single-building assessment.

## Docker

The Docker image contains the API, Streamlit dashboard, trained model, and synthetic
building-register examples. The raw training dataset is not needed to run the services.
From the repository root, start both services with Docker Compose:

```bash
docker compose up --build
```

Open the dashboard at http://localhost:8501 and the API documentation at
http://localhost:8000/docs. Stop both containers with `Ctrl+C`, or run
`docker compose down` from another terminal.

To run only the API without Compose:

```bash
docker build -t quake-priority .
docker run --rm -p 8000:8000 quake-priority
```

## API
`POST /predict`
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
Other endpoints: `POST /predict/batch` (CSV upload, ranked output), `GET /health`, `GET /model-info`.

## Experiment Tracking
MLflow logs parameters, metrics, the model artifact and plots. Screenshots are in `reports/figures/`.

## Monitoring
See `reports/monitoring_plan.md`. Key checks: feature PSI, prediction drift, null/unseen-category rate, performance on newly labelled data, and API latency.

## Reproducibility
- Fixed random seed (42)
- Pinned dependencies in `requirements.txt`
- Grouped split defined in `src/data.py`
- One-command training: `make train`

## Limitations
- Data is from the 2015 Gorkha earthquake in specific districts; generalisation elsewhere is untested.
- Only pre-earthquake structural features are used, so predictions are limited by this feature set.
- Survey labels are surveyor-assigned and may contain noise.
- Not a substitute for engineering inspection.

## Ethics
The data contains no personal information. Results should be reviewed per district for uneven error rates, and the tool must be used with human oversight.

## Acknowledgements
National Planning Commission, Government of Nepal (2015 Nepal Earthquake Open Data) and contributors from www.kaggle.com/datasets/domingosnhamussusa/earthquake-damage-in-nepal.

## License
Code: MIT. Data: see original source terms.
