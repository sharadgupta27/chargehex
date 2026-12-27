"""No feature may use anything that happened on or after its cutoff date."""

import datetime as dt

import h3
import pandas as pd
import pytest

from chargehex import config, features
from chargehex.grid import NeighbourIndex, to_cell

CUTOFF = dt.date(2024, 11, 1)
CENTRE = to_cell(53.5511, 9.9937)
CELLS = sorted(h3.grid_disk(CENTRE, 4))


def charger(date: str, cell: str = CENTRE, fast: bool = True) -> dict:
    return {"h3": cell, "date": date, "is_fast": fast, "points": 2, "operator": "A"}


def register(*rows: dict) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    table["date"] = pd.to_datetime(table["date"])
    return table


@pytest.fixture
def neighbours() -> NeighbourIndex:
    return NeighbourIndex(CELLS)


def test_history_ignores_devices_from_the_cutoff_onwards(neighbours):
    past = register(charger("2023-01-15"), charger("2024-10-31"))
    with_future = pd.concat(
        [past, register(charger("2024-11-01"), charger("2025-06-01", CELLS[0], False))]
    )
    pd.testing.assert_frame_equal(
        features.charging_history(past, CUTOFF, neighbours),
        features.charging_history(with_future, CUTOFF, neighbours),
    )


def test_history_values(neighbours):
    past = register(charger("2023-01-15", fast=False), charger("2024-10-31"))
    row = features.charging_history(past, CUTOFF, neighbours).loc[CENTRE]
    assert (row["devices"], row["fast_devices"], row["devices_added_1y"]) == (2, 1, 1)
    assert row["devices_ring1"] == 0  # the hexagon itself is not its own neighbour


@pytest.mark.parametrize(
    ("date", "expected"),
    [("2024-10-31", 0), ("2024-11-01", 1), ("2025-10-31", 1), ("2025-11-01", 0)],
)
def test_target_window_boundaries(date, expected):
    assert features.make_target(register(charger(date)), CUTOFF, CELLS)[CENTRE] == expected


def test_points_of_interest_use_the_dated_snapshot(neighbours):
    pois = pd.DataFrame(
        {
            "h3": [CENTRE, CENTRE],
            "kind": ["hotels", "supermarkets"],
            "snapshot": pd.to_datetime(["2024-11-01", "2025-11-01"]),
        }
    )
    row = features.points_of_interest(pois, CUTOFF, neighbours).loc[CENTRE]
    assert (row["hotels"], row["supermarkets"]) == (1, 0)
    with pytest.raises(ValueError, match="No OpenStreetMap snapshot"):
        features.points_of_interest(pois, dt.date(2020, 1, 1), neighbours)


def test_charging_stations_are_not_a_map_feature():
    assert "charging_station" not in {value for _, value in config.POI_TAGS.values()}


def test_time_split_is_ordered():
    assert max(config.TRAIN_CUTOFFS) < config.VALID_CUTOFF < config.TEST_CUTOFF


@pytest.mark.skipif(not config.PANEL_PATH.exists(), reason="processed data not available")
def test_committed_panel_matches_the_register():
    """Recompute two columns of the committed table directly from the committed register."""
    chargers = pd.read_parquet(config.CHARGERS_PATH)
    panel = pd.read_parquet(config.PANEL_PATH, columns=["h3", "cutoff", "devices", "target"])
    for cutoff, table in panel.groupby("cutoff"):
        past = chargers[chargers["date"] < cutoff]
        window = chargers["date"].between(cutoff, cutoff + pd.DateOffset(years=1), "left")
        assert table["devices"].sum() == len(past)
        assert table["target"].sum() == chargers.loc[window, "h3"].nunique()
    # Every year uses the same hexagons, whether or not they ever get a charger.
    assert panel.groupby("cutoff")["h3"].nunique().nunique() == 1
