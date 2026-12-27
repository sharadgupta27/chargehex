"""The API answers valid requests and rejects bad ones with a clear status code."""

import tracemalloc

import h3
import pytest
import shapely
from fastapi.testclient import TestClient

from chargehex import config
from chargehex.forecast import LABELS

HAMBURG = {"lat": 53.5511, "lon": 9.9937}
GERMANY = {"west": 5.8, "south": 47.2, "east": 15.1, "north": 55.1}

if not (config.MODEL_PATH.exists() and config.LATEST_PATH.exists()):
    pytest.skip("model or features not available", allow_module_level=True)

from predict import app, forecast  # noqa: E402

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_a_probability():
    body = client.post("/predict", json=HAMBURG).json()
    assert 0 <= body["probability"] <= 1
    assert body["new_charger_expected"] == (body["probability"] >= body["threshold"])
    assert body["state"] == "Hamburg"
    assert len(body["top_factors"]) == 5


def test_city_ranks_above_forest():
    city = client.post("/predict", json=HAMBURG).json()
    forest = client.post("/predict", json={"lat": 48.95, "lon": 13.40}).json()  # Bavarian Forest
    assert city["probability"] > forest["probability"]


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"lat": 48.8566, "lon": 2.3522}, 404),  # Paris
        ({"lat": 95, "lon": 9.9}, 422),
        ({"lat": "north", "lon": 9.9}, 422),
        ({"lat": 53.5}, 422),
        ({**HAMBURG, "population": 5}, 422),
    ],
)
def test_bad_requests(payload, status):
    assert client.post("/predict", json=payload).status_code == status


@pytest.mark.parametrize("value", ["NaN", "Infinity", "1e999"])
def test_numbers_that_json_cannot_repeat_are_rejected(value):
    response = client.post(
        "/predict",
        content=f'{{"lat": {value}, "lon": 9.9}}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "lat"]


@pytest.mark.parametrize(
    ("zoom", "width", "height"), [(5, 4.0, 3.0), (8, 2.0, 1.0), (9, 1.0, 0.6), (11, 0.4, 0.2)]
)
@pytest.mark.parametrize("shift", [0.0, 0.04, 0.049])
def test_hexagons_fill_the_view_up_to_its_edges(zoom, width, height, shift):
    west, south = 9.0 + shift, 51.0 + shift  # far from the border, so nothing may be blank
    view = {"west": west, "south": south, "east": west + width, "north": south + height}
    answer = client.get("/hexagons", params={**view, "zoom": zoom}).json()
    shapes = [
        shapely.Polygon([(x, y) for y, x in h3.cell_to_boundary(f["id"])])
        for f in answer["features"]
    ]
    box = shapely.box(west, south, west + width, south + height)
    assert box.difference(shapely.union_all(shapes).buffer(1e-4)).area < 1e-6


def test_hexagons_get_finer_with_zoom():
    country = client.get("/hexagons", params={**GERMANY, "zoom": 5}).json()
    city_view = {"west": 9.8, "south": 53.4, "east": 10.2, "north": 53.7, "zoom": 11}
    city = client.get("/hexagons", params=city_view).json()
    assert (country["resolution"], city["resolution"]) == (4, 7)
    assert country["features"] and city["features"]


def test_hexagons_limit_the_answer_size():
    answer = client.get("/hexagons", params={**GERMANY, "zoom": 12}).json()
    assert len(answer["features"]) <= 4000


def test_many_map_views_do_not_fill_the_memory():
    """Every cached view stays in memory, so 30 different large ones must not add up."""
    forecast.hexagons.cache_clear()
    tracemalloc.start()
    try:
        for i in range(30):
            forecast.hexagons(8.0 + i / 100, 49.0, 9.8 + i / 100, 49.8, 11)
        used, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        forecast.hexagons.cache_clear()
    assert used < 75e6


def test_map_page_is_served():
    assert "ChargeHex" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_every_feature_has_a_label():
    assert set(LABELS) == set(config.ALL_FEATURES)
