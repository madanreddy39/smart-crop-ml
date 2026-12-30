import os
import re
import json
import sqlite3
from collections import OrderedDict
from datetime import date
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# --- Paths ---
MODEL_PATH = "models/yield_lgbm.joblib"
META_PATH = "models/model_meta.json"
DB_PATH = "data/processed/india_villages.db"
CROP_META_PATH = "data/raw/crop_metadata.csv"
HORT_META_PATH = "data/raw/horticulture_crops.csv"

# Optional: set DATA_GOV_API_KEY env var for live Agmarknet prices
DATA_GOV_API_KEY = os.environ.get("DATA_GOV_API_KEY", "")
AGMARKNET_RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"

MONTH_NAMES = [
    "", "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]

# Crops that cannot be grown reliably without borewell/canal irrigation
STRICT_IRRIGATED_CROPS = {
    "sugarcane", "banana", "wheat", "potato", "onion", "garlic",
    "ginger", "turmeric", "tomato", "cabbage", "brinjal", "green_chilli",
    "bottle_gourd", "french_beans",
}

# Multi-year orchard crops (3-7 years to bear fruit) excluded from seasonal rankings by default
PERENNIAL_CROPS = {"arecanut", "cashewnut", "cardamom", "black pepper"}

STATE_NORMALIZE = {
    "tamilnadu": "tamil nadu",
    "lakshadweep-ut": "lakshadweep",
    "andaman & nicobar": "andaman and nicobar islands",
    "jammu & kashmir": "jammu and kashmir",
    "nct of delhi": "delhi",
    "orissa": "odisha",
    "pondicherry": "puducherry",
}

# Crops that cannot be grown reliably without borewell/canal irrigation
TRAINING_DATA_PATH = "data/processed/training_data.csv"

if os.path.exists(TRAINING_DATA_PATH):
    _tdf = pd.read_csv(TRAINING_DATA_PATH, usecols=["state", "district", "crop"]).drop_duplicates()
    _tdf["state"] = _tdf["state"].astype(str).str.strip().str.lower()
    _tdf["district"] = _tdf["district"].astype(str).str.strip().str.lower()
    _tdf["crop"] = _tdf["crop"].astype(str).str.strip().str.lower()

    STATE_VALID_CROPS = _tdf.groupby("state")["crop"].apply(set).to_dict()
    DISTRICT_VALID_CROPS = _tdf.groupby(["state", "district"])["crop"].apply(set).to_dict()
    del _tdf
else:
    STATE_VALID_CROPS = {}
    DISTRICT_VALID_CROPS = {}

app = FastAPI(
    title="KrishiAI — India Smart Crop Profit Predictor",
    description="ML-powered crop yield, sowing window, and net profit recommendation API for Indian villages.",
    version="2.1.0",
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    response.headers["Content-Security-Policy"] = (
        "frame-ancestors 'none'; base-uri 'self'; object-src 'none'; form-action 'self'"
    )
    return response

# --- Load Artifacts Once at Startup ---
model = joblib.load(MODEL_PATH)
with open(META_PATH, "r", encoding="utf-8") as f:
    model_meta = json.load(f)

FEATURES = model_meta["features"]
CAT_COLS = model_meta["cat_cols"]
CATEGORY_LEVELS = model_meta["category_levels"]
TRAINED_CROPS = set(CATEGORY_LEVELS["crop"])

crop_meta_df = pd.read_csv(CROP_META_PATH)
crop_meta_df["apy_crop"] = crop_meta_df["apy_crop"].astype(str).str.strip().str.lower()
crop_meta_df = crop_meta_df[crop_meta_df["apy_crop"].isin(TRAINED_CROPS)].copy()

if os.path.exists(HORT_META_PATH):
    hort_meta_df = pd.read_csv(HORT_META_PATH)
    hort_meta_df["crop_id"] = hort_meta_df["crop_id"].astype(str).str.strip().str.lower()
else:
    hort_meta_df = pd.DataFrame()

# Bounded in-memory caches to prevent unbounded memory growth
MAX_WEATHER_CACHE_SIZE = 512
MAX_PRICE_CACHE_SIZE = 1024
WEATHER_SESSION_CACHE: OrderedDict[tuple, dict] = OrderedDict()
PRICE_SESSION_CACHE: OrderedDict[tuple, Optional[float]] = OrderedDict()
HTTP_SESSION = requests.Session()


def _cache_set(cache: OrderedDict, key: tuple, value, max_size: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)


class PredictRequest(BaseModel):
    village: str = Field(..., min_length=1, max_length=120)
    district: str = Field(..., min_length=1, max_length=120)
    state: str = Field(..., min_length=1, max_length=120)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    soil_type: str = Field("Red Loamy", min_length=1, max_length=60)
    avg_ph: float = Field(6.8, ge=0.0, le=14.0)
    acres: float = Field(1.0, gt=0.0, le=100000.0)
    irrigation: str = Field("rainfed", pattern="^(rainfed|borewell)$")
    planting_month: int = Field(6, ge=1, le=12)
    max_duration_days: Optional[int] = Field(None, ge=45, le=400)
    previous_crop: str = Field("none", max_length=80)
    max_budget: Optional[float] = Field(None, gt=0.0, le=1e12)
    include_perennials: bool = False

def fetch_weather_profile(lat: float, lon: float, planting_month: int) -> dict:
    """
    Fetches a 5-year historical climate average for the 4-month growing season.
    If planting_month is the current month, overlays Open-Meteo's live 16-day forecast
    for accurate near-term sowing dates.
    """
    today = date.today()
    is_current_month = (planting_month == today.month)
    cache_key = (round(lat, 2), round(lon, 2), planting_month, today.isoformat() if is_current_month else "hist5y")
    if cache_key in WEATHER_SESSION_CACHE:
        WEATHER_SESSION_CACHE.move_to_end(cache_key)
        return WEATHER_SESSION_CACHE[cache_key]

    # 1. Fetch 5-year historical archive (e.g., 2021-01-01 to 2025-12-31)
    start_year = today.year - 5
    end_year = today.year - 1
    season_months = {((planting_month + offset - 1) % 12) + 1 for offset in range(4)}

    archive_url = "https://archive-api.open-meteo.com/v1/archive"
    archive_params = {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "start_date": f"{start_year}-01-01",
        "end_date": f"{end_year}-12-31",
        "daily": ["temperature_2m_mean", "precipitation_sum", "et0_fao_evapotranspiration"],
        "timezone": "Asia/Kolkata",
    }

    try:
        r = HTTP_SESSION.get(archive_url, params=archive_params, timeout=15)
        r.raise_for_status()
        daily = r.json()["daily"]

        df_w = pd.DataFrame({
            "time": pd.to_datetime(daily["time"]),
            "temp": daily["temperature_2m_mean"],
            "rain": daily["precipitation_sum"],
            "et0": daily["et0_fao_evapotranspiration"],
        })
        df_w["month"] = df_w["time"].dt.month
        df_w["day"] = df_w["time"].dt.day

        # 5-year average across the 4-month growing season
        season_df = df_w[df_w["month"].isin(season_months)]
        num_years = max(end_year - start_year + 1, 1)

        avg_temp_c = round(float(season_df["temp"].mean()), 1)
        season_rainfall_mm = round(float(season_df["rain"].sum() / num_years), 1)
        season_et0_mm = round(float(season_df["et0"].sum() / num_years), 1)

        # Day-of-month 5-year averages for historical sowing window
        pm_df = df_w[df_w["month"] == planting_month].groupby("day")[["temp", "rain"]].mean()
        month_daily_temps = pm_df["temp"].tolist()[:30]
        month_daily_rains = pm_df["rain"].tolist()[:30]

        profile = {
            "avg_temp_c": avg_temp_c,
            "season_rainfall_mm": season_rainfall_mm,
            "season_et0_mm": season_et0_mm,
            "month_daily_temps": month_daily_temps,
            "month_daily_rains": month_daily_rains,
            "forecast_dates": None,
            "is_live_forecast": False,
            "source": f"5-Yr Historical Avg ({start_year}–{end_year})",
        }
    except Exception:
        profile = {
            "avg_temp_c": 27.0,
            "season_rainfall_mm": 520.0 if planting_month in [6, 7, 8, 9] else 120.0,
            "season_et0_mm": 480.0,
            "month_daily_temps": [27.0] * 28,
            "month_daily_rains": [6.0 if planting_month in [6, 7, 8, 9] else 1.0] * 28,
            "forecast_dates": None,
            "is_live_forecast": False,
            "source": "Regional Default (Offline)",
        }

    # 2. If planting in the current month, overlay Open-Meteo's live 16-day forecast
    if is_current_month:
        try:
            fc_url = "https://api.open-meteo.com/v1/forecast"
            fc_params = {
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "daily": ["temperature_2m_mean", "precipitation_sum"],
                "forecast_days": 16,
                "timezone": "Asia/Kolkata",
            }
            fc_r = HTTP_SESSION.get(fc_url, params=fc_params, timeout=10)
            fc_r.raise_for_status()
            fc_daily = fc_r.json()["daily"]

            if len(fc_daily.get("time", [])) >= 5:
                profile["forecast_dates"] = fc_daily["time"]
                profile["month_daily_temps"] = fc_daily["temperature_2m_mean"]
                profile["month_daily_rains"] = fc_daily["precipitation_sum"]
                profile["is_live_forecast"] = True
                profile["source"] = "Live 16-Day Forecast + 5-Yr Seasonal Avg"
        except Exception:
            pass  # Gracefully keep 5-year historical average

    _cache_set(WEATHER_SESSION_CACHE, cache_key, profile, MAX_WEATHER_CACHE_SIZE)
    return profile

def recommend_sowing_window(
    daily_temps: list,
    daily_rains: list,
    month: int,
    irrigation: str,
    opt_temp: float,
    forecast_dates: Optional[list] = None,
) -> dict:
    """Scores every 5-day sliding window using live 16-day forecast or 5-year historical averages."""
    if len(daily_temps) < 5:
        return {"dates": f"{MONTH_NAMES[month]} 5–10", "week": "First week", "reason": "Standard sowing window"}

    best_score = -1e9
    best_idx = 0

    for i in range(len(daily_temps) - 4):
        w_rains = [r or 0.0 for r in daily_rains[i:i + 5]]
        w_temps = [t or opt_temp for t in daily_temps[i:i + 5]]
        cum_rain = sum(w_rains)
        max_day_rain = max(w_rains)
        avg_t = sum(w_temps) / 5.0

        temp_penalty = abs(avg_t - opt_temp) * 3.0

        if irrigation == "rainfed":
            rain_score = 40.0 if 20 <= cum_rain <= 65 else (
                cum_rain * 1.5 if cum_rain < 20 else 40.0 - (cum_rain - 65) * 0.4
            )
            flood_penalty = 35.0 if max_day_rain > 55 else 0.0
            score = rain_score - temp_penalty - flood_penalty
        else:
            heavy_rain_penalty = 30.0 if max_day_rain > 25 else 0.0
            score = 50.0 - temp_penalty - heavy_rain_penalty

        if score > best_score:
            best_score = score
            best_idx = i

    if forecast_dates and len(forecast_dates) >= best_idx + 5:
        d_start = date.fromisoformat(forecast_dates[best_idx])
        d_end = date.fromisoformat(forecast_dates[best_idx + 4])
        date_str = f"{d_start.strftime('%b %d')}–{d_end.strftime('%b %d')}"
        week_label = "Live 16-Day Forecast"
        reason = (
            "Forecast shows ideal moisture & germination temp"
            if irrigation == "rainfed"
            else "Forecast shows dry seedbed & optimal temp"
        )
    else:
        best_start = best_idx + 1
        end_day = best_start + 4
        date_str = f"{MONTH_NAMES[month]} {best_start}–{end_day}"
        week_label = "5-Yr Historical Window"
        reason = (
            "Historically ideal soil moisture & germination temp"
            if irrigation == "rainfed"
            else "Historically dry seedbed & optimal germination temp"
        )

    return {"dates": date_str, "week": week_label, "reason": reason}

def get_rotation_adjustment(prev_crop: str, next_crop: str, next_family: str) -> tuple[float, float, str]:
    """Returns (yield_multiplier, cost_multiplier, note) based on crop rotation agronomy."""
    prev = prev_crop.strip().lower()
    if prev in ("", "none", "fallow"):
        return 1.0, 1.0, ""

    if prev == next_crop:
        return 0.82, 1.05, "Rotation warning: same crop back-to-back (-18% yield risk)"

    # --- UPDATED SECTION ---
    prev_row = crop_meta_df[crop_meta_df["apy_crop"] == prev]
    if not prev_row.empty:
        prev_family = prev_row["crop_family"].iloc[0]
    elif not hort_meta_df.empty and (hort_meta_df["crop_id"] == prev).any():
        prev_family = hort_meta_df.loc[hort_meta_df["crop_id"] == prev, "crop_family"].iloc[0]
    else:
        prev_family = ""
    # -----------------------

    if prev_family == "legume" and next_family in ("cereal", "solanaceae", "allium", "malvaceae", "grass"):
        return 1.12, 0.92, "Legume rotation bonus: +12% yield & -8% fertilizer cost"

    if prev_family and prev_family == next_family:
        return 0.92, 1.0, f"Same plant family ({next_family}) as previous crop (-8% yield)"

    return 1.0, 1.0, "Healthy crop rotation"

def estimate_vegetable_yield(
    row: pd.Series, weather: dict, soil_type: str, avg_ph: float, irrigation: str
) -> float:
    """Adjusts ICAR/NHB baseline vegetable yield for local temp, soil keywords, pH, and water."""
    y = float(row["base_yield_q_acre"])

    # Temperature suitability (prevents cool-season crops like cabbage in peak summer)
    temp_diff = abs(weather["avg_temp_c"] - float(row["opt_temp_c"]))
    if temp_diff <= 3:
        temp_mult = 1.0
    elif temp_diff <= 6:
        temp_mult = 0.88
    elif temp_diff <= 9:
        temp_mult = 0.72
    else:
        temp_mult = 0.50

    # Flexible soil keyword match (e.g., "Red Sandy Loam" matches "red")
    soil_lower = soil_type.strip().lower()
    ideal_keywords = [s.strip().lower().split()[0] for s in str(row["ideal_soils"]).split("|") if s.strip()]
    soil_mult = 1.0 if any(k in soil_lower for k in ideal_keywords) else 0.85

    ph_mult = 1.0 if float(row["min_ph"]) <= avg_ph <= float(row["max_ph"]) else 0.90

    # Irrigation impact (vegetables perform best under borewell/drip)
    if irrigation == "borewell":
        water_mult = 1.0
    else:
        water_mult = 0.82 if weather["season_rainfall_mm"] >= float(row["water_need_mm"]) * 0.85 else 0.60

    return y * temp_mult * soil_mult * ph_mult * water_mult

# Ideal soil keywords and pH ranges by crop family for field crops
FAMILY_SOIL_PROFILES = {
    "cereal":     (["alluvial", "black", "red", "loam", "clay"], 5.5, 8.0),
    "legume":     (["red", "black", "alluvial", "sandy", "loam"], 6.0, 7.8),
    "oilseed":    (["red", "black", "sandy", "alluvial", "loam"], 5.8, 7.8),
    "solanaceae": (["red", "black", "alluvial", "loam"], 5.5, 7.5),
    "allium":     (["alluvial", "red", "black", "loam"], 6.0, 7.5),
    "malvaceae":  (["black", "red", "alluvial"], 6.0, 8.2),
    "rhizome":    (["red", "laterite", "alluvial", "loam"], 5.5, 7.0),
    "grass":      (["alluvial", "black", "red", "loam"], 6.0, 8.0),
    "musaceae":   (["alluvial", "red", "black", "loam"], 6.0, 7.5),
    "fiber":      (["alluvial", "loam"], 6.0, 7.5),
    "spice":      (["red", "laterite", "alluvial", "loam"], 5.5, 7.2),
    "tuber":      (["red", "laterite", "sandy", "alluvial"], 5.5, 7.0),
}


def evaluate_regional_suitability(
    crop_key: str,
    crop_family: str,
    opt_temp_c: float,
    water_need_mm: float,
    state_clean: str,
    district_clean: str,
    soil_type: str,
    avg_ph: float,
    weather: dict,
    irrigation: str,
    ideal_soils_override: Optional[str] = None,
    min_ph_override: Optional[float] = None,
    max_ph_override: Optional[float] = None,
) -> tuple[bool, int, str]:
    """
    Returns (is_allowed, suitability_score_0_to_100, regional_status).
    - Grown in district + suitable land  -> Allowed ('Proven Local Crop')
    - Not grown in district + high fit   -> Allowed ('Untapped Local Opportunity')
    - Not grown in district + weak fit   -> Rejected
    """
    district_crops = DISTRICT_VALID_CROPS.get((state_clean, district_clean), set())
    grown_in_district = crop_key in district_crops

    # 1. Soil & pH check
    soil_lower = soil_type.strip().lower()
    if ideal_soils_override:
        ideal_keys = [s.strip().lower().split()[0] for s in str(ideal_soils_override).split("|") if s.strip()]
        min_ph, max_ph = float(min_ph_override or 5.5), float(max_ph_override or 7.8)
    else:
        ideal_keys, min_ph, max_ph = FAMILY_SOIL_PROFILES.get(
            str(crop_family).strip().lower(), (["alluvial", "red", "black", "loam"], 5.5, 8.0)
        )

    soil_ok = any(k in soil_lower for k in ideal_keys)
    ph_ok = min_ph <= avg_ph <= max_ph

    # 2. Temperature & Water check
    temp_diff = abs(weather["avg_temp_c"] - float(opt_temp_c))
    water_ok = (irrigation == "borewell") or (weather["season_rainfall_mm"] >= float(water_need_mm) * 0.78)

    # Calculate 0-100 Biophysical Land Suitability Score
    score = 0
    score += 30 if soil_ok else 10
    score += 25 if ph_ok else 10
    score += 25 if temp_diff <= 4 else (15 if temp_diff <= 7 else 0)
    score += 20 if water_ok else 0

    if grown_in_district:
        # Proven locally: allow as long as climate/water aren't completely off
        return (score >= 55), score, "Proven Local Crop"

    # Not grown in this district: allow ONLY if land suitability is strictly high (diversification opportunity)
    if soil_ok and ph_ok and temp_diff <= 5.0 and water_ok and score >= 80:
        return True, score, "Untapped Opportunity (High Land Fit)"

    return False, score, "Not Suitable for Region"

def get_live_district_price(state: str, district: str, commodity: str) -> Optional[float]:
    """Optional live Agmarknet lookup when DATA_GOV_API_KEY is configured."""
    if not DATA_GOV_API_KEY:
        return None
    cache_key = (date.today().isoformat(), state.lower(), district.lower(), commodity.lower())
    if cache_key in PRICE_SESSION_CACHE:
        PRICE_SESSION_CACHE.move_to_end(cache_key)
        return PRICE_SESSION_CACHE[cache_key]

    url = f"https://api.data.gov.in/resource/{AGMARKNET_RESOURCE_ID}"
    params = {
        "api-key": DATA_GOV_API_KEY,
        "format": "json",
        "limit": 10,
        "filters[state]": state.title(),
        "filters[district]": district.title(),
        "filters[commodity]": commodity,
    }
    price: Optional[float] = None
    try:
        resp = HTTP_SESSION.get(url, params=params, timeout=5)
        resp.raise_for_status()
        records = resp.json().get("records", [])
        prices = [float(r["modal_price"]) for r in records if r.get("modal_price")]
        if prices:
            price = round(sum(prices) / len(prices), 0)
    except Exception:
        price = None

    _cache_set(PRICE_SESSION_CACHE, cache_key, price, MAX_PRICE_CACHE_SIZE)
    return price


# --- API Endpoints ---

@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "villages_db_present": os.path.exists(DB_PATH),
        "trained_crops": len(TRAINED_CROPS),
    }


@app.get("/api/villages")
def autocomplete_villages(
    q: str = Query(..., min_length=2, max_length=100),
    limit: int = Query(8, ge=1, le=50),
):
    # Extract alphanumeric/word tokens only so FTS5 operators (*, ", :, ^, etc.) cannot break queries
    tokens = re.findall(r"[^\W_]+", q)
    if not tokens:
        return []
    fts_query = " ".join(f'"{t}"*' for t in tokens[:10])

    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=503, detail="Village database is unavailable.")

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT village, subdistrict, district, state, lat, lon, soil_type, avg_ph
            FROM villages_fts
            WHERE villages_fts MATCH ?
            LIMIT ?
            """,
            (fts_query, limit),
        )
        results = []
        for row in cur.fetchall():
            d = dict(row)
            sub = "" if str(d["subdistrict"]).lower() in ("none", "nan", "") else d["subdistrict"]
            parts = [p for p in [d["village"], sub, d["district"], d["state"]] if p]
            d["label"] = ", ".join(parts)
            results.append(d)
        return results
    finally:
        conn.close()


@app.get("/api/crops")
def list_crops():
    items = crop_meta_df[["apy_crop", "display_name"]].copy()
    if not hort_meta_df.empty:
        veg = hort_meta_df[["crop_id", "display_name"]].rename(columns={"crop_id": "apy_crop"})
        items = pd.concat([items, veg], ignore_index=True)
    return items.sort_values("display_name").to_dict(orient="records")

@app.post("/api/predict")
def predict_crops(req: PredictRequest):
    weather = fetch_weather_profile(req.lat, req.lon, req.planting_month)

    state_clean = req.state.strip().lower().replace("-ut", "")
    state_clean = STATE_NORMALIZE.get(state_clean, state_clean)
    district_clean = req.district.strip().lower()

    # 1. Pre-filter candidate field crops
    candidates = crop_meta_df.copy()

    if not req.include_perennials:
        candidates = candidates[~candidates["apy_crop"].isin(PERENNIAL_CROPS)]

    valid_state_crops = STATE_VALID_CROPS.get(state_clean)
    if valid_state_crops:
        candidates = candidates[candidates["apy_crop"].isin(valid_state_crops)]

    # Temperature gate: exclude out-of-season field crops (e.g., winter wheat in hot monsoon)
    candidates = candidates[(candidates["opt_temp_c"] - weather["avg_temp_c"]).abs() <= 8.0]

    if req.max_duration_days is not None:
        candidates = candidates[candidates["min_days"] <= req.max_duration_days]

    if req.irrigation == "rainfed":
        candidates = candidates[~candidates["apy_crop"].isin(STRICT_IRRIGATED_CROPS)]
        candidates = candidates[candidates["water_need_mm"] <= max(weather["season_rainfall_mm"] * 1.35, 420)]

    field_recs = []

    # 2. Batch LightGBM Yield Prediction for Field Crops
    if not candidates.empty:
        def build_feature_df(irr_mode: str) -> pd.DataFrame:
            rows = [{
                "state": state_clean,
                "district": district_clean,
                "soil_type": req.soil_type,
                "crop": c["apy_crop"],
                "irrigation": irr_mode,
                "avg_ph": req.avg_ph,
                "planting_month": req.planting_month,
                "season_rainfall_mm": weather["season_rainfall_mm"],
                "avg_temp_c": weather["avg_temp_c"],
                "season_et0_mm": weather["season_et0_mm"],
            } for _, c in candidates.iterrows()]
            df_x = pd.DataFrame(rows)
            for col in CAT_COLS:
                df_x[col] = pd.Categorical(df_x[col], categories=CATEGORY_LEVELS[col])
            return df_x[FEATURES]

        pred_rain = np.expm1(np.clip(model.predict(build_feature_df("rainfed")), 0, None))
        if req.irrigation == "borewell":
            pred_bore = np.expm1(np.clip(model.predict(build_feature_df("borewell")), 0, None))
            # Guarantee borewell baseline is never lower than rainfed baseline
            pred_yields_per_acre = np.maximum(pred_rain, pred_bore)
        else:
            pred_yields_per_acre = pred_rain

        for (_, c), base_yield_acre in zip(candidates.iterrows(), pred_yields_per_acre):
            allowed, suit_score, reg_status = evaluate_regional_suitability(
            crop_key=c["apy_crop"],
            crop_family=c["crop_family"],
            opt_temp_c=float(c["opt_temp_c"]),
            water_need_mm=float(c["water_need_mm"]),
            state_clean=state_clean,
            district_clean=district_clean,
            soil_type=req.soil_type,
            avg_ph=req.avg_ph,
            weather=weather,
            irrigation=req.irrigation,
            )
            if not allowed:
                continue
            y_mult, cost_mult, rot_note = get_rotation_adjustment(
                req.previous_crop, c["apy_crop"], c["crop_family"]
            )

            water_need = float(c["water_need_mm"])
            rain_ratio = weather["season_rainfall_mm"] / max(water_need, 1.0)

            if req.irrigation == "borewell":
                irr_yield_mult = 1.22 if rain_ratio < 0.75 else (1.14 if rain_ratio < 1.0 else 1.06)
                pump_factor = 1.0 if rain_ratio < 0.75 else (0.65 if rain_ratio < 1.0 else 0.30)
                irr_extra = float(c["borewell_extra_inr"]) * pump_factor
            else:
                irr_yield_mult = 0.85 if rain_ratio < 0.80 else 1.0
                irr_extra = 0.0

            adj_yield_acre = float(base_yield_acre) * y_mult * irr_yield_mult
            total_yield_q = adj_yield_acre * req.acres
            cost_per_acre = (float(c["cost_per_acre_inr"]) * cost_mult) + irr_extra
            total_cost = cost_per_acre * req.acres

            if req.max_budget is not None and total_cost > req.max_budget:
                continue

            avg_days = int((c["min_days"] + c["max_days"]) / 2)
            duration_months = max(avg_days / 30.0, 1.0)
            harvest_month_num = ((req.planting_month + max(1, round(avg_days / 30)) - 1) % 12) + 1

            live_price = get_live_district_price(state_clean, district_clean, str(c["agmarknet_name"]))
            expected_price = live_price if live_price else float(c["fallback_price_inr_q"])
            is_msp = str(c["is_msp"]).lower() == "true"

            low_price = expected_price * (0.92 if is_msp else 0.72)
            high_price = expected_price * (1.12 if is_msp else 1.35)

            exp_profit = (total_yield_q * expected_price) - total_cost
            low_profit = (total_yield_q * low_price) - total_cost
            high_profit = (total_yield_q * high_price) - total_cost

            sowing = recommend_sowing_window(
                weather["month_daily_temps"],
                weather["month_daily_rains"],
                req.planting_month,
                req.irrigation,
                float(c["opt_temp_c"]),
                forecast_dates=weather.get("forecast_dates"),
            )

            field_recs.append({
                "crop": c["display_name"],
                "category": "Field Crop",
                "duration_days": f"{int(c['min_days'])}–{int(c['max_days'])} days",
                "sowing_window": sowing["dates"],
                "sowing_week": sowing["week"],
                "sowing_reason": sowing["reason"],
                "harvest_month": MONTH_NAMES[harvest_month_num],
                "expected_yield_q": round(total_yield_q, 1),
                "price_per_q": round(expected_price, 0),
                "price_source": "Live Agmarknet" if live_price else "5-Yr Regional Avg / MSP",
                "estimated_cost_inr": round(total_cost, 0),
                "expected_net_profit_inr": round(exp_profit, 0),
                "profit_per_month_inr": round(exp_profit / duration_months, 0),
                "profit_range_low_inr": round(low_profit, 0),
                "profit_range_high_inr": round(high_profit, 0),
                "price_risk": "Low (MSP Floor)" if is_msp else "High (Market Volatile)",
                "rotation_note": rot_note,
                "regional_status": reg_status,
                "suitability_score": suit_score,
            })

    # 3. Hybrid Horticulture Engine (Fresh Vegetables)
    veg_recs = []
    if not hort_meta_df.empty:
        veg_candidates = hort_meta_df.copy()
        if req.max_duration_days is not None:
            veg_candidates = veg_candidates[veg_candidates["min_days"] <= req.max_duration_days]

        if req.irrigation == "rainfed":
            veg_candidates = veg_candidates[~veg_candidates["crop_id"].isin(STRICT_IRRIGATED_CROPS)]
            veg_candidates = veg_candidates[
                veg_candidates["water_need_mm"] <= max(weather["season_rainfall_mm"] * 1.35, 420)
            ]

        for _, v in veg_candidates.iterrows():
            allowed, suit_score, reg_status = evaluate_regional_suitability(
            	crop_key=v["crop_id"],
            	crop_family=v["crop_family"],
            	opt_temp_c=float(v["opt_temp_c"]),
            	water_need_mm=float(v["water_need_mm"]),
            	state_clean=state_clean,
            	district_clean=district_clean,
            	soil_type=req.soil_type,
            	avg_ph=req.avg_ph,
            	weather=weather,
            	irrigation=req.irrigation,
            	ideal_soils_override=str(v["ideal_soils"]),
            	min_ph_override=float(v["min_ph"]),
            	max_ph_override=float(v["max_ph"]),
            )
            if not allowed:
                continue
            base_yield_acre = estimate_vegetable_yield(v, weather, req.soil_type, req.avg_ph, req.irrigation)
            y_mult, cost_mult, rot_note = get_rotation_adjustment(
                req.previous_crop, v["crop_id"], v["crop_family"]
            )
            total_yield_q = base_yield_acre * y_mult * req.acres

            irr_extra = float(v["borewell_extra_inr"]) if req.irrigation == "borewell" else 0.0
            total_cost = ((float(v["cost_per_acre_inr"]) * cost_mult) + irr_extra) * req.acres

            if req.max_budget is not None and total_cost > req.max_budget:
                continue

            avg_days = int((v["min_days"] + v["max_days"]) / 2)
            duration_months = max(avg_days / 30.0, 1.0)
            harvest_month_num = ((req.planting_month + max(1, round(avg_days / 30)) - 1) % 12) + 1

            live_price = get_live_district_price(state_clean, district_clean, str(v["agmarknet_name"]))
            expected_price = live_price if live_price else float(v["fallback_price_inr_q"])

            low_price = expected_price * 0.65
            high_price = expected_price * 1.45
            exp_profit = (total_yield_q * expected_price) - total_cost

            sowing = recommend_sowing_window(
                weather["month_daily_temps"],
                weather["month_daily_rains"],
                req.planting_month,
                req.irrigation,
                float(v["opt_temp_c"]),
                forecast_dates=weather.get("forecast_dates"),
            )

            veg_recs.append({
                "crop": v["display_name"],
                "category": "Vegetable",
                "duration_days": f"{int(v['min_days'])}–{int(v['max_days'])} days",
                "sowing_window": sowing["dates"],
                "sowing_week": sowing["week"],
                "sowing_reason": sowing["reason"],
                "harvest_month": MONTH_NAMES[harvest_month_num],
                "expected_yield_q": round(total_yield_q, 1),
                "price_per_q": round(expected_price, 0),
                "price_source": "Live Agmarknet" if live_price else "Regional Veg Avg",
                "estimated_cost_inr": round(total_cost, 0),
                "expected_net_profit_inr": round(exp_profit, 0),
                "profit_per_month_inr": round(exp_profit / duration_months, 0),
                "profit_range_low_inr": round((total_yield_q * low_price) - total_cost, 0),
                "profit_range_high_inr": round((total_yield_q * high_price) - total_cost, 0),
                "price_risk": "High (Perishable Vegetable)",
                "rotation_note": rot_note,
                "regional_status": reg_status,
                "suitability_score": suit_score,
            })

    # 4. Balanced Quota: Top 8 Field Crops + Top 6 Vegetables (prevents veg crowding out staples)
    field_recs.sort(key=lambda x: x["profit_per_month_inr"], reverse=True)
    veg_recs.sort(key=lambda x: x["profit_per_month_inr"], reverse=True)

    recommendations = field_recs[:8] + veg_recs[:6]
    recommendations.sort(key=lambda x: x["profit_per_month_inr"], reverse=True)

    return {
        "location": {
            "village": req.village,
            "district": req.district,
            "state": req.state,
            "soil_type": req.soil_type,
            "avg_ph": req.avg_ph,
        },
        "weather": {
            "avg_temp_c": weather["avg_temp_c"],
            "season_rainfall_mm": weather["season_rainfall_mm"],
            "season_et0_mm": weather["season_et0_mm"],
            "source": weather["source"],
        },
        "recommendations": recommendations,
        "message": "" if recommendations else "No crops matched your filters. Try increasing max days, budget, or switching to borewell.",
    }


# Serve static/index.html at root
os.makedirs("static", exist_ok=True)
app.mount("/", StaticFiles(directory="static", html=True), name="static")