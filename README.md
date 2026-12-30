# KrishiAI — Smart Crop Profit & Yield Predictor

[![CI](https://github.com/madanreddy39/smart-crop-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/madanreddy39/smart-crop-ml/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3%2B-22c55e.svg)](https://lightgbm.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**KrishiAI** is an end-to-end agronomic machine learning platform and interactive web application that recommends the most profitable crops for any Indian village before sowing. It combines **496,605 indexed Indian villages** (SQLite FTS5), **district soil & pH profiles** (ISRIC SoilGrids), **live & 5-year Open-Meteo climate windows**, **LightGBM yield prediction**, and **crop rotation / mandi economics** inside a FastAPI + Three.js web interface.

---

## Key Features

- **Pan-India Village Autocomplete (< 15 ms)**: Prefix full-text search across **496,605 Indian villages** (`data/processed/india_villages.db`) with mapped soil type, average pH, and WGS84 coordinates.
- **LightGBM Yield Modeling**: Trained on historical district-level APY crop production data (`data/raw/APY.csv`) and 4-month growing-season weather telemetry (`temp`, `rainfall`, `ET0`).
- **Climate-Aware Sowing Windows**: Scores 5-day sliding sowing windows using Open-Meteo's live 16-day forecast (for current-month planting) or 5-year historical climatology.
- **Hybrid Field + Horticulture Engine**: Evaluates **55 trained field crops** alongside **8 high-value vegetable crops** with balanced ranking, regional suitability scoring, irrigation constraints (`rainfed` vs. `borewell`), and legume rotation bonuses.
- **Live Mandi Price Integration (Optional)**: Supports live Agmarknet modal prices via `DATA_GOV_API_KEY`, with automatic fallback to 5-year regional/MSP baselines.
- **Interactive 3D Web UI**: Dark-mode dashboard (`static/index.html`) featuring a WebGL Three.js scene, 3D tilt cards, ROI breakdown, and profit-volatility bands.

---

## Model Performance

Evaluated on a strict time-based holdout split (most recent 2 crop years in `scripts/02_train_model.py`, logged in `models/model_meta.json`):

| Metric | Score |
| :--- | :--- |
| **Log-Scale $R^2$** | `0.9422` |
| **Raw Yield $R^2$** | `0.9058` |
| **Top-3 Crop Accuracy** | `99.4%` |
| **MAE** | `96.49 q/acre` (across all 55 crops, incl. high-tonnage sugarcane/banana) |

---

## Architecture

```mermaid
flowchart LR
    UI["Browser UI (static/index.html + Three.js)"] -->|/api/villages| FTS["SQLite FTS5 (496,605 Villages)"]
    UI -->|/api/predict| API["FastAPI Backend (main.py)"]
    API --> Weather["Open-Meteo Archive & Forecast API"]
    API --> Mandi["Agmarknet API (Optional) / MSP Fallback"]
    API --> LGBM["LightGBM Yield Model (yield_lgbm.joblib)"]
    API --> Rules["Agronomy & Rotation Engine"]
```

---

## Project Structure

```text
smart-crop-ml/
├── .github/workflows/ci.yml           # GitHub Actions CI (syntax + pytest)
├── data/
│   ├── raw/
│   │   ├── APY.csv                    # Historical India district crop production
│   │   ├── crop_metadata.csv          # Field crop agronomy, costs, MSP/fallback prices
│   │   ├── district_soil.csv          # District soil classification & pH
│   │   └── horticulture_crops.csv     # Vegetable crop parameters
│   └── processed/
│       ├── india_villages.db          # SQLite FTS5 village lookup index (496,605 rows)
│       └── training_data.csv          # Cleaned & weather-joined ML training dataset
├── models/
│   ├── yield_lgbm.joblib              # Trained LightGBM yield regressor
│   └── model_meta.json                # Feature schema, categorical levels, & metrics
├── scripts/
│   ├── 00_generate_district_soil.py   # Fetch district soil & pH via ISRIC SoilGrids
│   ├── 01_build_dataset.py            # Build weather-enriched training dataset
│   ├── 02_train_model.py              # Train & evaluate LightGBM model
│   ├── 03_planting_window.py          # Standalone sowing-window utility
│   └── db_setup.py                    # Build SQLite FTS5 village index
├── static/
│   └── index.html                     # Frontend UI & Three.js WebGL scene
├── tests/
│   └── test_api.py                    # API, validation, & security tests
├── main.py                            # FastAPI application & inference engine
├── requirements.txt                   # Runtime Python dependencies
├── requirements-dev.txt               # Dev, test, & data-pipeline dependencies
├── .env.example                       # Optional environment variable template
├── SECURITY.md                        # Security policy & hardening details
├── CONTRIBUTING.md                    # Contribution & pipeline guide
└── LICENSE                            # MIT License
```

---

## Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/madanreddy39/smart-crop-ml.git
cd smart-crop-ml

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. (Optional) Configure Live Mandi Prices

Copy `.env.example` to `.env` (or export the environment variable directly) if you have a free [data.gov.in](https://data.gov.in/) API key:

```bash
cp .env.example .env
# Set DATA_GOV_API_KEY in your shell before starting uvicorn
```

### 3. Run the Application

```bash
uvicorn main:app --reload
```

Open **`http://127.0.0.1:8000`** in your browser, or view interactive Swagger API docs at **`http://127.0.0.1:8000/docs`**.

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health check and artifact status |
| `GET` | `/api/villages?q={query}&limit={1..50}` | Fast FTS5 village autocomplete with soil & coordinate metadata |
| `GET` | `/api/crops` | List all supported field and horticulture crops |
| `POST` | `/api/predict` | Run yield, sowing window, and net profit simulation |

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest -v
```

---

## Security

See [SECURITY.md](SECURITY.md) for vulnerability reporting instructions and implemented hardening controls (read-only FTS5 database access, sanitized search tokenization, strict Pydantic input bounds, XSS output escaping, bounded caches, and HTTP security headers).

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
