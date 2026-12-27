"""The API answers valid requests and rejects bad ones with a clear status code."""

import pytest
from fastapi.testclient import TestClient

from chargehex import config
from chargehex.forecast import LABELS

HAMBURG = {"lat": 53.5511, "lon": 9.9937}
GERMANY = {"west": 5.8, "south": 47.2, "east": 15.1, "north": 55.1}

if not (config.MODEL_PATH.exists() and config.LATEST_PATH.exists()):
    pytest.skip("model or features not available", allow_module_level=True)

from predict import app  # noqa: E402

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


def test_hexagons_get_finer_with_zoom():
    country = client.get("/hexagons", params={**GERMANY, "zoom": 5}).json()
    city_view = {"west": 9.8, "south": 53.4, "east": 10.2, "north": 53.7, "zoom": 11}
    city = client.get("/hexagons", params=city_view).json()
    assert (country["resolution"], city["resolution"]) == (4, 7)
    assert country["features"] and city["features"]


def test_hexagons_limit_the_answer_size():
    answer = client.get("/hexagons", params={**GERMANY, "zoom": 12}).json()
    assert len(answer["features"]) <= 4000


def test_map_page_is_served():
    assert "ChargeHex" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_every_feature_has_a_label():
    assert set(LABELS) == set(config.FEATURES + config.SITE_FEATURES)
