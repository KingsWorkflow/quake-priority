import pandas as pd
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, HTTPException

from app.schemas import BuildingInput, PredictionOut

from src.predict import predict_single, predict_batch as rank_batch
from src.config import MODEL_PATH


app = FastAPI(title="Damage Triage API")


@app.post("/predict", response_model=PredictionOut)
async def predict(input_data: BuildingInput):
    record = {
        "district_id": input_data.district_id,
        "count_floors_pre_eq": input_data.count_floors_pre_eq,
        "age_building": input_data.age_building,
        "plinth_area_sq_ft": input_data.plinth_area_sq_ft,
        "height_ft_pre_eq": input_data.height_ft_pre_eq,
        "land_surface_condition": input_data.land_surface_condition,
        "foundation_type": input_data.foundation_type,
        "roof_type": input_data.roof_type,
        "ground_floor_type": input_data.ground_floor_type,
        "other_floor_type": input_data.other_floor_type,
        "position": input_data.position,
        "plan_configuration": input_data.plan_configuration,
    }
    single = predict_single(record)
    return PredictionOut(**single)


@app.post("/predict/batch", response_model=list[dict])
async def predict_batch(file: UploadFile = File(upload="body")):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file")
    content = await file.read()
    try:
        df = pd.read_csv(BytesIO(content))
        ranked = rank_batch(df)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ranked.to_dict(orient="records")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/model-info")
async def model_info():
    from src.config import MODEL_PATH
    return {"model_path": MODEL_PATH, "version": "1.0.0"}
