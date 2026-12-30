# Contributing to KrishiAI (`smart-crop-ml`)

Thank you for your interest in contributing!

## Local Development Setup

```bash
git clone https://github.com/madanreddy39/smart-crop-ml.git
cd smart-crop-ml
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
```

## Running the App Locally

```bash
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

## Running Tests

```bash
pytest -v
```

## Data & Training Pipeline

If you are regenerating datasets or retraining the LightGBM model:

1. `python scripts/00_generate_district_soil.py` — fetches ISRIC SoilGrids v2.0 district soil types and pH (requires `data/raw/SOI_villages.parquet`).
2. `python scripts/01_build_dataset.py` — cleans `data/raw/APY.csv`, aligns districts, fetches Open-Meteo archive weather, and writes `data/processed/training_data.csv`.
3. `python scripts/02_train_model.py` — trains LightGBM on time-split yields and saves `models/yield_lgbm.joblib` + `models/model_meta.json`.
4. `python scripts/db_setup.py` — builds the SQLite FTS5 village autocomplete database (`data/processed/india_villages.db`).

## Pull Request Checklist

- Keep secrets out of commits (use `.env` locally; never commit `.env`).
- Validate all new API parameters with Pydantic/FastAPI constraints.
- Ensure `pytest -v` passes with no regressions.
