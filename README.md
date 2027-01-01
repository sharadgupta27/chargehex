# ChargeHex: where will Germany's next EV chargers appear?

ChargeHex estimates, for any location in Germany, the probability that **at least one new public EV charging device starts operating nearby within the next 12 months**. It combines the official charging register with census data, OpenStreetMap and satellite land cover on a grid of hexagons, and serves the forecast as a web map and an API.

This is a capstone project for the [Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp), a free course by [DataTalks.Club](https://datatalks.club/).

[![Demo: forecasts for Hamburg, a rural area and all of Germany](images/demo.gif)](images/demo.mp4)

*Click the animation for the [demo video](images/demo.mp4) (37 seconds, no sound).*

**Result:** on the 2025 test year, it reaches a PR-AUC of **0.566**, compared with 0.508 for simply ranking places by population. Of its 1,000 highest ranked hexagons, 835 did get a new charging device.

**Contents:** [Problem](#1-problem) · [Data](#2-data) · [EDA](#3-exploratory-data-analysis) · [Models](#4-models) · [Run it](#5-run-it) · [API](#6-the-service) · [Docker](#7-docker) · [Kubernetes and cloud](#8-deployment) · [Limits](#9-limitations) · [Project files](#10-project-files)

---

## 1. Problem

Germany's public charging network grows by about 20,000 devices a year, but not evenly. New devices follow population, traffic, land use and earlier investment.

**Question:** given what is known about an area today, will a new public charging device start operating there in the next 12 months?

| Who                        | How they would use the forecast                                                        |
| -------------------------- | -------------------------------------------------------------------------------------- |
| Electricity grid operators | See where charging demand on local grids is likely to grow, and plan upgrades          |
| Municipalities             | Find populated areas the market will probably not serve soon, and target funding there |
| Charging companies         | Rank areas by expected activity, including that of competitors                         |

**Machine learning task:** binary classification. One row is one hexagon at one date. The target is 1 if at least one device in the hexagon starts operating in the 12 months from that date.

**Hexagons:** [H3](https://h3geo.org/) divides the Earth into numbered hexagons. At the size used here (resolution 7) each covers about 5 km², and Germany needs 78,367 of them. A common grid makes it easy to join very different datasets and to look at an area's neighbours.

**Metric:** PR-AUC (average precision), because only 7 to 9% of hexagons are positive. A random ranking would score about 0.07. The **baseline to beat** is ranking hexagons by population, which is simple and already strong.

## 2. Data

All sources are free and need no account.

| Source                                                                                                                                             | Used for                                                                                                              |
| -------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| [Charging register](https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/E-Mobilitaet/start.html), Bundesnetzagentur, 8 December 2026 | Target and charging history                                                                                           |
| [Census 2022](https://www.zensus2022.de/DE/Ergebnisse-des-Zensus/gitterzellen.html), 1 km grids                                                     | Residents, rent, home ownership, apartment buildings, age                                                             |
| [OpenStreetMap](https://overpass-api.de/), as mapped on each cutoff date                                                                            | Shops of every kind, fuel stations and hotels (485,000 to 535,000 per date), with their chain and position; motorways |
| [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access), satellite land cover                                                              | Built-up, tree and crop shares                                                                                        |
| [BKG VG250](https://gdz.bkg.bund.de/index.php/default/verwaltungsgebiete-1-250-000-stand-01-01-vg250-01-01.html)                                    | National border, federal states                                                                                       |

**The prepared tables are committed** in [`data/processed/`](data/processed), so nothing has to be downloaded. All features are described in [`data/README.md`](data/README.md).

### Splitting by time

| Cutoff                 | Role                                  | The target covers       |
| ---------------------- | ------------------------------------- | ----------------------- |
| 1 Nov 2022, 1 Nov 2023 | Training                              | The following 12 months |
| 1 Nov 2024             | Validation: all choices are made here | Nov 2024 – Oct 2025    |
| 1 Nov 2025             | **Test**                        | Nov 2025 – Oct 2026    |
| 1 Nov 2026             | Live forecast in the service          | Nov 2026 – Oct 2027    |

### Keeping the future out

- Every time-dependent feature drops records from the cutoff date onwards. [Automated tests](tests/test_leakage.py) check this.
- Map data is queried **as it was on each cutoff date**, and OSM charging stations are never used.
- The list of hexagons depends only on the national border. An early experiment added every hexagon that has a charger, so merely being on the list gave the answer away and inflated the score.

## 3. Exploratory data analysis

The full analysis is in [`notebook.ipynb`](notebook.ipynb).

![Maps of residents, charging devices and built-up land](images/eda_maps.png)

- **Imbalanced target.** The share of positive hexagons falls from 8.7% (2022) to 6.6% (2025).
- **Two different problems.** Hexagons that already have a device get another in 25 to 38% of cases. Those without get their first in only 1.6 to 4%.
- **Residents and built-up land** separate best. In the top tenth of hexagons about 47% are positive, at the bottom almost none.
- **Missing values mean something:** 82% of hexagons have no device, and rent is withheld or absent in 13%.
- **Errors found:** 188 devices share one point in the North Sea, although their addresses are in 19 inland towns. They were dropped.
- **Neighbours resemble each other** (Moran's I of 0.23 for the target), so random train/test splits would look too good.

| Positive share over time and by state     | Positive share by feature                      |
| ----------------------------------------- | ---------------------------------------------- |
| ![Target analysis](images/eda_target.png) | ![Relationships](images/eda_relationships.png) |

**Feature importance.** Built-up share from satellite data comes first, then population, supermarkets and fuel stations.

![Feature importance](images/feature_importance.png)

## 4. Models

The final forecast is a **blend of LightGBM and a neural network**. It was built in two steps.

### Step 1: classic models on 36 features

Four model types were tuned on the 2024 cutoff in [`notebook.ipynb`](notebook.ipynb), with 10 to 36 settings each. *Spatial CV* trains on part of Germany and scores a later year in regions the model has never seen.

| Model                         | Validation PR-AUC (2024) | Spatial CV PR-AUC | Test PR-AUC (2025) |
| ----------------------------- | :----------------------: | :---------------: | :----------------: |
| Population ranking (baseline) |          0.529          |       0.531       |       0.508       |
| Logistic regression           |          0.578          |       0.579       |       0.548       |
| Random forest                 |          0.584          |       0.584       |       0.559       |
| XGBoost                       |          0.584          |       0.581       |       0.561       |
| LightGBM                      |          0.584          |       0.580       |       0.562       |

The three tree models are practically tied, and logistic regression is close behind. LightGBM went into step 2 because it is small and explains each forecast exactly.

**Is the gain real?** Yes. Resampling whole regions gives LightGBM a 95% interval of 0.044 to 0.065 for its gain over population on the test year.

![Calibration and precision-recall on the test year](images/test_results.png)

**What does each data source add?** Validation PR-AUC when one group is removed:

| Removed                                           | Change |
| ------------------------------------------------- | :-----: |
| Points of interest                                | −0.008 |
| Charging history                                  | −0.004 |
| Land cover                                        | −0.002 |
| Population                                        | −0.001 |
| Socio-economic                                    | −0.001 |
| Network access                                    | −0.001 |
| Everything except charging history and population | −0.019 |

The groups overlap, because most of them partly measure how urban a place is. Travel cost over the hexagon network added nothing measurable.

![Forecast compared with what happened](images/forecast_vs_actual.png)

### Step 2: every shop, its chain, and deep learning

A count of supermarkets hides which chain they belong to and whether they already have a charger. Yet chains equip their branches one after the other, at very different speeds:

![Rollout by chain](images/chain_rollout.png)

[`deep_learning.ipynb`](deep_learning.ipynb) adds this in three ways:

- **Site features (11):** how many supermarkets, fuel stations, hotels, car dealers and DIY stores have no charger yet, and how fast their chains are building.
- **Shop features (146):** the same for all other shops. 68 kinds, from drugstores to hairdressers, are counted separately and the rarer ones together.
- **SiteNet:** a neural network that scores every supermarket, fuel station, hotel, car dealer and DIY store on its own. It then combines them as "at least one site gets a charger": `1 − ∏(1 − pᵢ)`.

| Model                                    | Validation PR-AUC (2024) | Spatial CV PR-AUC | Test PR-AUC (2025) |
| ---------------------------------------- | :----------------------: | :---------------: | :----------------: |
| LightGBM, 36 features                    |          0.584          |       0.580       |       0.562       |
| LightGBM + site features                 |          0.587          |       0.581       |       0.566       |
| LightGBM + site and shop features        |          0.587          |       0.582       |  **0.568**  |
| SiteNet (neural network)                 |          0.586          |       0.586       |       0.560       |
| **Blend of the last two (chosen)** |     **0.590**     |  **0.588**  |       0.566       |

![Test scores of all models](images/deep_comparison.png)

- **Better data helped.** The site features improve every classic model on the test year. For LightGBM the gain is 0.004 (95% interval 0.002 to 0.006). All other shops add another 0.002 (0.0001 to 0.004).
- **Deep learning did not improve the test score.** The blend was best on validation and in unseen regions, so it was chosen before the test. On the test year it is level with LightGBM on the same data (difference −0.001, interval −0.003 to 0.0002). LightGBM alone is simpler and would do just as well.
- Graph, image and time-series networks were also tried and were no better.

## 5. Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), a tool that installs Python 3.12 and the exact package versions listed in `uv.lock`.

```bash
git clone https://github.com/sharadgupta27/chargehex.git
cd chargehex
uv sync                          # creates the virtual environment in .venv

uv run python train.py           # about 30 minutes; prints the scores, writes model.bin and network.pt
uv run pytest                    # runs the tests
uv run uvicorn predict:app --port 9696
```

The trained models are committed, so training is optional. It runs on the processor and uses an NVIDIA GPU if a CUDA build of PyTorch is installed.

Then open [http://localhost:9696](http://localhost:9696) for the map.

`uv run` uses the virtual environment automatically. To activate it yourself:

```bash
source .venv/bin/activate        # Linux and macOS
.venv\Scripts\Activate.ps1       # Windows PowerShell
```

<details>
<summary>Without uv</summary>

Use Python 3.12:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

This runs the service. Training also needs `pip install torch scipy`.

</details>

<details>
<summary>Re-run the notebook, or rebuild the data from the original sources</summary>

```bash
# about 15 minutes on a 16-thread laptop
uv run jupyter nbconvert --to notebook --execute --inplace notebook.ipynb

# deep learning: about 2 hours on the same laptop, faster with an NVIDIA GPU
uv run jupyter nbconvert --to notebook --execute --inplace deep_learning.ipynb

# optional: 800 MB of downloads, 2 hours or more because the free map server limits heavy use
uv run python scripts/download_data.py
uv run python scripts/build_features.py
```

The register's file name contains its date and may disappear from the server. The committed tables keep the results repeatable.

</details>

## 6. The service

[`predict.py`](predict.py) is a [FastAPI](https://fastapi.tiangolo.com/) application. Callers send only a location, and the service looks up the hexagon and its features.

| Address           | Purpose                           |
| ----------------- | --------------------------------- |
| `GET /`         | Interactive map                   |
| `POST /predict` | Forecast for one location         |
| `GET /hexagons` | Hexagons in view, used by the map |
| `GET /health`   | Confirms that the model is loaded |
| `GET /docs`     | Interactive API documentation     |

```bash
curl -X POST http://localhost:9696/predict -H "Content-Type: application/json" -d '{"lat": 53.5511, "lon": 9.9937}'
```

```text
{
  "h3_index": "871f15ad3ffffff",
  "state": "Hamburg",
  "probability": 0.9893,
  "new_charger_expected": true,
  "threshold": 0.3348,
  "rank": 1,
  "hexagons": 78367,
  "existing_devices": 264,
  "existing_fast_devices": 16,
  "population": 19284,
  "forecast_start": "2026-11-01",
  "forecast_end": "2027-10-31",
  "top_factors": [
    {"feature": "chain_rollout", "label": "Sites expected to be equipped at their chains' pace", "value": 4.5, "effect": 1.486},
    {"feature": "built_share", "label": "Built-up share of the land", "value": 0.84, "effect": 1.04}
    ... 3 more
  ],
  "boundary": [... hexagon corners]
}
```

`effect` shows how strongly a feature pushed the LightGBM half of the forecast up or down (SHAP value, in log-odds). The network half is calculated for every hexagon by `train.py` and stored in `model.bin`, so the service does not need PyTorch. A location outside Germany returns 404, and invalid coordinates return 422.

![Forecast map of Hamburg](images/map_hamburg.png)

| Map of Germany                           | API documentation                         |
| ---------------------------------------- | ----------------------------------------- |
| ![Overview map](images/map_overview.png) | ![API documentation](images/api_docs.png) |

## 7. Docker

```bash
docker build -t chargehex .
docker run --rm -p 9696:9696 chargehex
```

Check it from a second terminal, or open [http://localhost:9696](http://localhost:9696):

```bash
uv run python scripts/test_api.py
```

The image contains only the runtime packages, the model and the newest feature table, and it runs as a non-root user. It uses up to about 350 MB of memory under heavy load, so give it 512 MB.

## 8. Deployment

### Kubernetes (deployed and tested)

You need Docker, [kind](https://kind.sigs.k8s.io/) (Kubernetes inside Docker) and kubectl. On Windows, run this in Git Bash:

```bash
bash deploy/kubernetes/deploy.sh
uv run python scripts/test_api.py http://localhost:30096
```

The script builds the image, creates a local cluster and starts two copies of the service with health checks. The map is then at [http://localhost:30096](http://localhost:30096).

![Service running on Kubernetes](images/kubernetes_test.png)

The same app, opened from the cluster:

![Map served by Kubernetes](images/kubernetes_map.png)

Remove everything with `kind delete cluster --name chargehex`.

**On a remote cluster:** push the image to a registry, set `newName` in [`kustomization.yaml`](deploy/kubernetes/kustomization.yaml) to its address, and run `kubectl apply -k deploy/kubernetes`.

### Public URL with Render

[`render.yaml`](render.yaml) describes the service for [Render](https://render.com/docs/free), which has a free tier and builds the Dockerfile straight from GitHub:

1. Push this repository to GitHub.
2. In Render, choose **New → Blueprint** and select the repository.
3. Test it: `uv run python scripts/test_api.py https://<service>.onrender.com`

Free services sleep when unused, so the first request can take a minute.

## 9. Limitations

- **A forecast is not a recommendation.** The model learns where chargers *were* built. A low probability does not mean a low need.
- **First chargers are hard to predict.** In hexagons without any device, PR-AUC is 0.159 (population ranking: 0.110).
- **Probabilities are slightly too high** (LightGBM predicted 7.8% on average in the test year, 6.6% was observed), because growth has slowed.
- **The register is incomplete.** Removed chargers are not listed, and operators report late, so recent months are probably undercounted.
- **Past counts are reconstructed** from one register published in December 2026, not from the registers of each year.
- **Travel times are rough,** calculated between neighbouring hexagons rather than on real streets.
- **Only load a `model.bin` you trust.** It is a Python pickle, which can run code when opened. LightGBM up to 4.7.0 also has a flaw that a manipulated model file can exploit ([CVE-2026-92786](https://nvd.nist.gov/vuln/detail/CVE-2026-92786)), with no fixed release as of December 2026. Visitors of the service cannot supply a model.

## 10. Project files

```text
├── notebook.ipynb         EDA, feature importance, tuning, final test
├── deep_learning.ipynb    site data, neural network, comparison of all models
├── train.py               trains the final models, writes model.bin and network.pt
├── predict.py             FastAPI service
├── chargehex/             shared code: features, sites and shops, neural network, validation, forecast
├── scripts/               download, feature building, API check
├── tests/                 leakage, grid, sites, validation and API tests
├── data/processed/        prepared tables
├── static/                map page
├── deploy/kubernetes/     manifests and deployment script
├── Dockerfile
├── render.yaml            cloud deployment
└── .github/workflows/     tests and image build on every push
```

| Evaluation criterion         | Where                                                                                        |
| ---------------------------- | -------------------------------------------------------------------------------------------- |
| Problem description          | [Section 1](#1-problem)                                                                       |
| EDA                          | [Section 3](#3-exploratory-data-analysis), notebook sections 1–6                             |
| Model training               | [Section 4](#4-models), notebook sections 7–9, [`deep_learning.ipynb`](deep_learning.ipynb) |
| Exporting notebook to script | [`train.py`](train.py)                                                                      |
| Reproducibility              | [Section 5](#5-run-it), committed data                                                        |
| Model deployment             | [Section 6](#6-the-service), [`predict.py`](predict.py)                                      |
| Dependencies and environment | [Section 5](#5-run-it), `pyproject.toml`, `uv.lock`                                       |
| Containerization             | [Section 7](#7-docker), [`Dockerfile`](Dockerfile)                                           |
| Cloud deployment             | [Section 8](#8-deployment), [`deploy/kubernetes/`](deploy/kubernetes)                        |

## Attribution

Charging data: Bundesnetzagentur.de. Census: Statistische Ämter des Bundes und der Länder, Zensus 2022. Map data: © OpenStreetMap contributors, [ODbL](https://www.openstreetmap.org/copyright). Land cover: © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021), CC BY 4.0. Boundaries: © BKG. Map library: [Leaflet](https://leafletjs.com/), BSD 2-Clause.
