"""Site features use only the past, and the network combines sites as described."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest
import torch

from chargehex import sites
from chargehex.blend import blend
from chargehex.config import SHOP_FEATURES, SITE_FEATURES
from chargehex.deep import any_logit
from chargehex.grid import NeighbourIndex, to_cell

CUTOFF = dt.date(2024, 11, 1)
LAT, LON = 53.5511, 9.9937


def shop(lat: float, snapshot: str = "2024-11-01") -> dict:
    cell = to_cell(lat, LON)
    return {
        "h3": cell,
        "kind": "supermarkets",
        "brand": "lidl",
        "lat": lat,
        "lon": LON,
        "snapshot": pd.Timestamp(snapshot),
    }


def device(date: str, lat: float = LAT) -> dict:
    return {
        "h3": to_cell(lat, LON),
        "lat": lat,
        "lon": LON,
        "date": pd.Timestamp(date),
        "is_fast": True,
        "points": 2,
        "power_kw": 150.0,
        "operator": "A",
    }


# 50 branches, 1.1 km apart, so that the chain is large enough to have its own rollout rate.
SHOPS = pd.DataFrame([shop(LAT + 0.01 * i) for i in range(50)] + [shop(LAT, "2025-11-01")])
CELLS = sorted(SHOPS["h3"].unique())


def test_sites_ignore_devices_from_the_cutoff_onwards():
    past = pd.DataFrame([device("2023-01-15"), device("2024-10-31", LAT + 0.01)])
    future = pd.DataFrame([device("2024-11-01", LAT + 0.02), device("2025-06-01", LAT + 0.03)])
    both = pd.concat([past, future])
    for function in (
        lambda chargers: sites.site_context(SHOPS, chargers, CUTOFF),
        lambda chargers: sites.device_context(chargers, CUTOFF),
        lambda chargers: sites.site_features(SHOPS, chargers, CUTOFF, CELLS),
    ):
        pd.testing.assert_frame_equal(function(past), function(both))


def test_chain_rollout_values():
    chargers = pd.DataFrame([device("2023-01-15"), device("2024-10-31", LAT + 0.01)])
    context = sites.site_context(SHOPS, chargers, CUTOFF)
    assert len(context) == 50  # the later map snapshot is not used
    assert context["served"].tolist()[:3] == [1, 1, 0]
    assert context["chain_share"].iloc[0] == pytest.approx(2 / 50)
    # One of the 49 branches without a charger a year ago got one since.
    assert context["chain_rate"].iloc[0] == pytest.approx(1 / 49, rel=0.01)


def test_site_features_have_one_complete_row_per_hexagon():
    table = sites.site_features(SHOPS, pd.DataFrame([device("2023-01-15")]), CUTOFF, CELLS)
    assert list(table.index) == CELLS
    assert list(table.columns) == SITE_FEATURES
    assert table.notna().all().all()
    assert table["supermarkets_unserved"].sum() == 49


def test_shop_features_count_every_kind():
    shops = SHOPS.assign(kind=["drugstores", "bakery", "bakery"] * 17)
    chargers = pd.DataFrame([device("2023-01-15"), device("2024-11-01", LAT + 0.01)])
    table = sites.shop_features(shops, chargers, CUTOFF, NeighbourIndex(CELLS))
    assert list(table.columns) == SHOP_FEATURES
    assert table.notna().all().all()
    assert table["shops"].sum() == 50  # the later map snapshot is not used
    assert (table["shop_drugstores"].sum(), table["shop_bakery"].sum()) == (17, 33)
    # Only the first shop has a charger: the second device starts operating on the cutoff date.
    assert table["shop_drugstores_unserved"].sum() == 16
    assert table["shop_bakery_unserved"].sum() == 33


@pytest.mark.parametrize(
    ("kind", "name", "expected"),
    [
        ("drugstores", "dm-drogerie markt", "dm"),
        ("drugstores", "Müller", "muller"),
        ("drugstores", "Budnikowsky", "budni"),
        ("hairdresser", "Müller", "muller"),
        ("beverages", "Star Getränke", "star getranke"),
    ],
)
def test_shop_brands_are_unified(kind, name, expected):
    assert sites.shop_brand_of(kind, {"name": name}) == expected


def test_missing_snapshot_is_an_error():
    with pytest.raises(ValueError, match="No OpenStreetMap snapshot"):
        sites.site_context(SHOPS, pd.DataFrame([device("2023-01-15")]), dt.date(2020, 1, 1))


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        ({"brand": "ALDI Süd"}, "aldi"),
        ({"name": "Aldi"}, "aldi"),
        ({"brand": "Netto Marken-Discount"}, "netto"),
        ({"name": "Hotel zur Post"}, "hotel zur post"),
        ({}, ""),
    ],
)
def test_brand_names_are_unified(tags, expected):
    assert sites.brand_of(tags) == expected


def test_any_logit_is_the_chance_of_at_least_one():
    background, scores = torch.tensor([-2.0, -1.0]), torch.tensor([0.5, -0.3])
    result = torch.sigmoid(any_logit(background, scores, torch.tensor([0, 0])))
    p = torch.sigmoid(torch.cat([background[:1], scores]))
    assert result[0].item() == pytest.approx(1 - torch.prod(1 - p).item(), abs=1e-5)
    assert result[1].item() == pytest.approx(torch.sigmoid(background[1]).item(), abs=1e-5)


def test_blend():
    assert blend(0.3, 0.3) == pytest.approx(0.3)
    assert blend(0.2, 0.8) == pytest.approx(0.5)
    assert np.isfinite(blend(np.array([0.0, 1.0]), np.array([0.0, 1.0]))).all()
