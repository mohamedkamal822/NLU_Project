from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from models.arabic_medical_qa_classifier import ArabicMedicalClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "models" / "arabic_medical_qa_classifier"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MAX_TEXT_LENGTH = 2_000
MAX_BATCH_SIZE = 32
NUM_CATEGORIES = 5


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.classifier = ArabicMedicalClassifier(ARTIFACTS_DIR)
    try:
        yield
    finally:
        app.state.classifier = None


app = FastAPI(
    title="Arabic Medical Question Classifier API",
    description=(
        "Classifies Arabic medical questions into broad topic categories. "
        "Predictions are for topic routing only and are not medical advice."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LENGTH)]
    top_k: Annotated[int, Field(ge=1, le=NUM_CATEGORIES)] = 3


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texts: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LENGTH)]],
        Field(min_length=1, max_length=MAX_BATCH_SIZE),
    ]
    top_k: Annotated[int, Field(ge=1, le=NUM_CATEGORIES)] = 3


class CategoryProbability(BaseModel):
    category_ar: str
    category_en: str
    probability: float


class PredictionResponse(BaseModel):
    category_id: int | None
    category_ar: str | None
    category_en: str | None
    confidence: float
    accepted: bool
    known_token_ratio: float
    top_k: list[CategoryProbability]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


def get_classifier(request: Request) -> ArabicMedicalClassifier:
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(status_code=503, detail="Classifier is not loaded")
    return classifier


@app.get("/health")
def health(request: Request) -> dict[str, str | bool]:
    classifier = getattr(request.app.state, "classifier", None)
    return {
        "status": "ok" if classifier is not None else "starting",
        "model_loaded": classifier is not None,
        "model_name": classifier.config["model_name"] if classifier is not None else "",
    }


@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict(payload: PredictRequest, request: Request) -> dict:
    classifier = get_classifier(request)
    return classifier.predict(payload.text, top_k=payload.top_k)


@app.post("/api/v1/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictRequest, request: Request) -> dict:
    classifier = get_classifier(request)
    predictions = classifier.predict(payload.texts, top_k=payload.top_k)
    return {"predictions": predictions}


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")



