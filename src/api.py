
from fastapi import APIRouter

from src.predict import load_model, priority_tier, predict_single, predict_batch

router = APIRouter()


@router.post("/predict")
async def post_predict(input_json: dict):
    pass


@router.post("/predict/batch")
async def post_predict_batch(data: dict):
    pass


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/model-info")
async def model_info():
    from src.config import MODEL_PATH
    return {"model_path": MODEL_PATH}
