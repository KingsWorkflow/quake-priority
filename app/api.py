import pandas as pd
from io import BytesIO

from fastapi import APIRouter, FastAPI, UploadFile, File, HTTPException

from app.schemas import BuildingInput, PredictionOut

from src.predict import load_model, priority_tier, predict_single, predict_batch
from src.config import MODEL_PATH


app = FastAPI(title="Damage Triage API")
router = APIRouter()


@router.post("/predict", response_model=PredictionOut)
async def post_predict(input_json: dict):
    record = {
        "district_id": input_json["district_id"],
        "count_floors_pre_eq": input_json["count_floors_pre_eq"],
        "age_building": input_json["age_building"],
        "plinth_area_sq_ft": input_json["plinth_area_sq_ft"],
        "height_ft_pre_eq": input_json["height_ft_pre_eq"],
        "land_surface_condition": input_json["land_surface_condition"],
        "foundation_type": input_json["foundation_type"],
        "roof_type": input_json["roof_type"],
        "ground_floor_type": input_json["ground_floor_type"],
        "other_floor_type": input_json["other_floor_type"],
        "position": input_json["position"],
        "plan_configuration": input_json["plan_configuration"],
    }
    single = predict_single(record)
    return PredictionOut(**single)


@router.post("/predict/batch", response_model=list[dict])
async def post_predict_batch(file: UploadFile = File(upload="body")):
    content = await file.read()
    try:
        df = pd.read_csv(BytesIO(content))
        ranked = predict_batch(df)
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ranked.to_dict(orient="records")


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/model-info")
async def model_info():
    from src.config import MODEL_PATH
    return {"model_path": MODEL_PATH, "version": "1.0.0"}


app.include_router(router)
