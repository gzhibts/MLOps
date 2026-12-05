import pickle
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from airbnb_common import FEATURES, MODEL_PATH, MODEL_VERSION, frame


@asynccontextmanager
async def lifespan(app):
    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title="Airbnb API", lifespan=lifespan)

class DataInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    neighbourhood_cleansed: str | None = None
    property_type: str | None = None
    room_type: str | None = None

    bathrooms: FiniteFloat | None = Field(default=None, ge=0)
    bedrooms: FiniteFloat | None = Field(default=None, ge=0)
    beds: FiniteFloat | None = Field(default=None, ge=0)
    accommodates: FiniteFloat | None = Field(default=None, gt=0)

    minimum_nights: int | None = Field(default=None, ge=1)

    latitude: FiniteFloat | None = Field(default=None, ge=-90, le=90)
    longitude: FiniteFloat | None = Field(default=None, ge=-180, le=180)


class BatchInput(BaseModel):
    rows: list[DataInput] = Field(min_length=1, max_length=100)


class PredictionOutput(BaseModel):
    price: float
    model_version: str


class BatchOutput(BaseModel):
    predictions: list[float]
    count: int
    model_version: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "model")
    }


@app.get("/model")
def model_info():
    return {
        "version": MODEL_VERSION,
        "features": FEATURES,
        "task": "regression",
        "target": "price"
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(data: DataInput):
    result = app.state.model.predict(
        frame([data.model_dump()])
    )

    return {
        "price": float(result[0]),
        "model_version": MODEL_VERSION
    }


@app.post("/predict-batch", response_model=BatchOutput)
def predict_batch(data: BatchInput):
    rows = frame([row.model_dump() for row in data.rows])

    predictions = app.state.model.predict(rows).tolist()

    return {
        "predictions": predictions,
        "count": len(rows),
        "model_version": MODEL_VERSION
    }