
from app.schemas import BuildingInput, PredictionOut
from src.api import APIRouter
from src.predict import load_model, priority_tier, predict_single

app = FastAPI(title="Damage Triage API")
router = APIRouter()

@app.post("/predict", response_model=PredictionOut)
async def predict(input_data: BuildingInput):
    record = dict(input_data)
    single = predict_single(record)
    return PredictionOut(**single)

@app.post("/predict/batch")
async def predict_batch(data: dict):
    pass  # placeholder for CSV upload ranked output


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/model-info")
async def model_info():
    from src.config import MODEL_PATH
    return {"model_path": MODEL_PATH}
