"""FastAPI service for the ChargeHex forecast.

Run locally: uv run uvicorn predict:app --port 9696
Map: http://localhost:9696/      API documentation: http://localhost:9696/docs
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from chargehex import config
from chargehex.forecast import Forecast, OutsideGridError

STATIC_DIR = config.ROOT / "static"
forecast = Forecast(
    Path(os.getenv("MODEL_PATH", config.MODEL_PATH)),
    Path(os.getenv("FEATURES_PATH", config.LATEST_PATH)),
)


class Location(BaseModel):
    """A point in Germany, in WGS84 degrees."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"example": {"lat": 53.5511, "lon": 9.9937}}
    )

    lat: float = Field(ge=-90, le=90, description="Latitude")
    lon: float = Field(ge=-180, le=180, description="Longitude")


class Factor(BaseModel):
    """One feature that influenced the forecast."""

    feature: str
    label: str
    value: float | None = Field(description="Feature value, or null if unknown")
    effect: float = Field(
        description="Push on the LightGBM half of the forecast, in log-odds; positive raises it"
    )


class Prediction(BaseModel):
    """Forecast for the hexagon that contains the location."""

    h3_index: str
    state: str
    probability: float = Field(description="Chance of at least one new public charging device")
    new_charger_expected: bool = Field(description="True if the probability reaches the threshold")
    threshold: float
    rank: int = Field(description="1 is the hexagon with the highest probability")
    hexagons: int = Field(description="Number of ranked hexagons")
    existing_devices: int
    existing_fast_devices: int
    population: int
    forecast_start: dt.date
    forecast_end: dt.date
    top_factors: list[Factor]
    boundary: list[tuple[float, float]] = Field(description="Hexagon corners as (lat, lon)")


class Health(BaseModel):
    """Service status and model details."""

    status: str
    model_created_at: str
    forecast_start: dt.date
    forecast_end: dt.date
    test_pr_auc: float


app = FastAPI(
    title="ChargeHex",
    version="1.0.0",
    description="Probability that a new public EV charging device starts operating nearby "
    "within 12 months, for any location in Germany.",
)
app.add_middleware(GZipMiddleware, minimum_size=2000)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.exception_handler(RequestValidationError)
def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    """Explain what is wrong without repeating the input: NaN and infinity are not valid JSON."""
    details = [{k: v for k, v in item.items() if k != "input"} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(details)})


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """The interactive map."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> Health:
    """Confirm that the model is loaded."""
    return Health(
        status="ok",
        model_created_at=forecast.created_at,
        forecast_start=forecast.window_start,
        forecast_end=forecast.window_end,
        test_pr_auc=round(forecast.metrics["test_2025"]["pr_auc"], 4),
    )


@app.post("/predict", responses={404: {"description": "Location outside Germany"}})
def predict(location: Location) -> Prediction:
    """Forecast for one location."""
    try:
        return Prediction(**forecast.predict(location.lat, location.lon))
    except OutsideGridError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@app.get("/hexagons")
def hexagons(
    west: Annotated[float, Query(ge=-180, le=180)],
    south: Annotated[float, Query(ge=-90, le=90)],
    east: Annotated[float, Query(ge=-180, le=180)],
    north: Annotated[float, Query(ge=-90, le=90)],
    zoom: Annotated[int, Query(ge=0, le=22)] = 6,
) -> dict:
    """GeoJSON for the map: hexagons in view, averaged into larger ones when zoomed out."""
    # Rounding outwards makes small map movements reuse cached answers.
    view = (round(west - 0.05, 1), round(south - 0.05, 1), round(east + 0.05, 1))
    return forecast.hexagons(*view, round(north + 0.05, 1), zoom)
