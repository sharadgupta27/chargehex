# Data

`processed/` is committed. `raw/` is filled by `scripts/download_data.py` and ignored by Git.

| File | Content |
|---|---|
| `chargers.parquet` | 119,897 charging devices: hexagon, position, start date, power, operator |
| `sites.parquet` | About 110,000 supermarkets, fuel stations, hotels, car dealers, DIY stores and motorway points per map date: chain, position, hexagon |
| `shops.parquet` | All other shops, 385,000 to 433,000 per map date: kind, chain, position, hexagon |
| `hex_panel.parquet` | Training table: 78,367 hexagons × 4 cutoff dates, features and target |
| `hex_latest.parquet` | Features on 1 November 2026, used by the service |

Besides the features, the tables contain `h3` (hexagon ID), `cutoff`, `state` and, in the training table, `target` (1 if a device starts operating within 12 months of the cutoff).

## Features

"Ring 1" means the 6 adjacent hexagons and "ring 3" the 36 hexagons up to three steps away. Neither includes the hexagon itself.

| Group | Feature | Meaning |
|---|---|---|
| Charging history | `devices`, `fast_devices` | Devices, and fast devices, before the cutoff |
| | `devices_added_1y`, `fast_devices_added_1y` | Of these, added in the last 12 months |
| | `charge_points` | Total charge points (a device can have several) |
| | `operators` | Different operators |
| | `months_since_last` | Months since the newest device; missing if there is none |
| | `devices_ring1`, `devices_ring3` | Devices in the neighbourhood |
| | `devices_added_1y_ring1`, `devices_added_1y_ring3` | Added there in the last 12 months |
| Population | `population`, `population_ring1`, `population_ring3` | Residents, census 2022 |
| Socio-economic | `rent_eur_m2` | Average net rent, weighted by rented dwellings |
| | `ownership_pct` | Home ownership rate, weighted by dwellings |
| | `apartment_share` | Share of dwellings in buildings with 3 or more dwellings |
| | `mean_age` | Average age, weighted by residents |
| Points of interest | `supermarkets`, `fuel_stations`, `hotels`, `car_dealers`, `diy_stores` | Count on the cutoff date |
| | `motorway_junctions`, `motorway_services` | Count of mapped objects; one junction often has several |
| | `supermarkets_ring1`, `fuel_stations_ring1` | Count in the neighbourhood |
| Land cover | `built_share`, `tree_share`, `crop_share` | Share of pixels, from an 80 m version of the 10 m map |
| | `built_share_ring1` | Average built-up share of the neighbours |
| Network access | `motorway_km`, `trunk_km` | Road length, each direction counted, as mapped in November 2022 |
| | `cost_to_junction_min`, `cost_to_fast_charger_min`, `cost_to_city_min` | Approximate minutes to the nearest junction, fast charger, or hexagon with 10,000 residents |

### Site features

Used by the final model in addition to the features above, see [`chargehex/sites.py`](../chargehex/sites.py). A site is *served* if a device stands within 150 m.

| Feature | Meaning |
|---|---|
| `supermarkets_unserved`, `fuel_stations_unserved`, `hotels_unserved`, `car_dealers_unserved`, `diy_stores_unserved` | Sites without a charger |
| `chain_rollout` | Expected number of sites equipped in a year if every chain keeps last year's pace; served sites count half |
| `chain_rate_max` | Fastest pace among the chains of unserved sites |
| `chain_share_max` | Highest share of served branches among the chains of unserved sites |
| `operator_growth_max`, `operator_growth_mean` | Devices added last year, in all of Germany, by the operators present here (log) |
| `operator_size_max` | Devices of the largest operator present here (log) |

Chains with fewer than 40 branches are treated as independent sites.

### Shop features

Every other object with a `shop` tag in OpenStreetMap, such as drugstores, bakeries and hairdressers. The final LightGBM model uses all 146 features, the neural network the first eight.

| Feature | Meaning |
|---|---|
| `shops`, `shops_ring1`, `shops_ring3` | Number of these shops here and in the neighbourhood |
| `shop_kinds` | Number of different kinds |
| `shops_unserved` | Shops without a charger within 150 m |
| `shop_rollout`, `shop_rate_max`, `shop_share_max` | Like `chain_rollout`, `chain_rate_max` and `chain_share_max` above |
| `shop_<kind>`, `shop_<kind>_unserved` | Shops of one kind, all and without a charger |

The kinds are OpenStreetMap's own words, listed in `SHOP_KINDS` in [`chargehex/config.py`](../chargehex/config.py). There are 68 kinds with at least 1,000 shops on the first map date, and `other_shops` counts the more than 1,000 rarer ones together. `drugstores` is called `chemist` in OpenStreetMap. `vacant` marks empty premises and `yes` shops without a stated kind.

## Cleaning

- Of 120,230 register rows, 122 were duplicate device IDs and 211 lay outside the hexagon grid. Of the latter, 188 share one placeholder point in the North Sea.
- 1 km census cells are split into 16 points and shared between the hexagons they overlap. The total stays at 82.7 million residents.
- Census counts contain small random changes for privacy. `apartment_share` is therefore capped at 1.
