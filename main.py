import os
import json
import sqlite3
from datetime import date
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, Query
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
STRICT_IRRIGATED_CROPS = {
    "sugarcane", "banana", "wheat", "potato", "onion", "garlic",
    "ginger", "turmeric", "tomato", "cabbage", "brinjal", "green_chilli",
    "bottle_gourd", "french_beans",
}

app = FastAPI(title="India Smart Crop Profit Predictor")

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

TRAINING_DATA_PATH = "data/processed/training_data.csv"

if os.path.exists(TRAINING_DATA_PATH):
    _tdf = pd.read_csv(TRAINING_DATA_PATH, usecols=["state", "crop"]).drop_duplicates()
    STATE_VALID_CROPS = _tdf.groupby("state")["crop"].apply(set).to_dict()
else:
    STATE_VALID_CROPS = {}

if os.path.exists(HORT_META_PATH):
    hort_meta_df = pd.read_csv(HORT_META_PATH)
    hort_meta_df["crop_id"] = hort_meta_df["crop_id"].astype(str).str.strip().str.lower()
else:
    hort_meta_df = pd.DataFrame()

# In-memory weather cache to avoid repeated Open-Meteo calls during the same session
WEATHER_SESSION_CACHE: dict[tuple, dict] = {}


class PredictRequest(BaseModel):
    village: str
    district: str
    state: str
    lat: float
    lon: float
    soil_type: str = "Red Loamy"
    avg_ph: float = 6.8
    acres: float = Field(1.0, gt=0)
    irrigation: str = Field("rainfed", pattern="^(rainfed|borewell)$")
    planting_month: int = Field(6, ge=1, le=12)
    max_duration_days: Optional[int] = Field(None, ge=45, le=400)
    previous_crop: str = "none"
    max_budget: Optional[float] = Field(None, gt=0)


def fetch_weather_profile(lat: float, lon: float, planting_month: int) -> dict:
    """Fetches 4-month growing-season climate + daily profile for the planting month."""
    cache_key = (round(lat, 2), round(lon, 2), planting_month)
    if cache_key in WEATHER_SESSION_CACHE:
        return WEATHER_SESSION_CACHE[cache_key]

    ref_year = date.today().year - 1
    start_date = f"{ref_year}-{planting_month:02d}-01"
    end_month = ((planting_month + 3 - 1) % 12) + 1
    end_year = ref_year + (1 if end_month < planting_month else 0)
    end_day = 28 if end_month == 2 else 30
    end_date = f"{end_year}-{end_month:02d}-{end_day:02d}"

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "start_date": start_date,
        "end_date": end_date,
        "daily": ["temperature_2m_mean", "precipitation_sum", "et0_fao_evapotranspiration"],
        "timezone": "Asia/Kolkata",
    }

    try:
        r = requests.get(url, params=params, timeout=12)
        r.raise_for_status()
        daily = r.json()["daily"]
        temps = [t for t in daily["temperature_2m_mean"] if t is not None]
        rains = [p for p in daily["precipitation_sum"] if p is not None]
        et0s = [e for e in daily["et0_fao_evapotranspiration"] if e is not None]

        # Extract first 28-30 days for planting-window scoring
        m_days = 28 if planting_month == 2 else 30
        profile = {
            "avg_temp_c": round(float(np.mean(temps)), 1) if temps else 27.0,
            "season_rainfall_mm": round(float(np.sum(rains)), 1) if rains else 450.0,
            "season_et0_mm": round(float(np.sum(et0s)), 1) if et0s else 480.0,
            "month_daily_temps": daily["temperature_2m_mean"][:m_days],
            "month_daily_rains": daily["precipitation_sum"][:m_days],
            "source": "Open-Meteo Climate",
        }
    except Exception:
        # Offline fallback so app never crashes
        profile = {
            "avg_temp_c": 27.0,
            "season_rainfall_mm": 520.0 if planting_month in [6, 7, 8, 9] else 120.0,
            "season_et0_mm": 480.0,
            "month_daily_temps": [27.0] * 28,
            "month_daily_rains": [6.0 if planting_month in [6, 7, 8, 9] else 1.0] * 28,
            "source": "Regional Default (Offline)",
        }

    WEATHER_SESSION_CACHE[cache_key] = profile
    return profile


def recommend_sowing_window(
    daily_temps: list, daily_rains: list, month: int, irrigation: str, opt_temp: float
) -> dict:
    """Scores every 5-day sliding window in the chosen month to pick ideal sowing dates."""
    if len(daily_temps) < 5:
        return {"dates": f"{MONTH_NAMES[month]} 5–10", "week": "First week", "reason": "Standard sowing window"}

    best_score = -1e9
    best_start = 1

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
            # Borewell farmers control irrigation; avoid heavy downpours that wash seeds away
            heavy_rain_penalty = 30.0 if max_day_rain > 25 else 0.0
            score = 50.0 - temp_penalty - heavy_rain_penalty

        if score > best_score:
            best_score = score
            best_start = i + 1

    end_day = best_start + 4
    if best_start <= 7:
        week = "First week"
    elif best_start <= 14:
        week = "Second week"
    elif best_start <= 21:
        week = "Third week"
    else:
        week = "Fourth week"

    reason = (
        "Ideal soil moisture & germination temp"
        if irrigation == "rainfed"
        else "Dry seedbed window with optimal germination temp"
    )
    return {
        "dates": f"{MONTH_NAMES[month]} {best_start}–{end_day}",
        "week": week,
        "reason": reason,
    }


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
    """Adjusts ICAR/NHB baseline vegetable yield for local temp, soil, pH, and water."""
    y = float(row["base_yield_q_acre"])

    # Temperature suitability (e.g., prevents cool-season cabbage in peak summer)
    temp_diff = abs(weather["avg_temp_c"] - float(row["opt_temp_c"]))
    if temp_diff <= 3:
        temp_mult = 1.0
    elif temp_diff <= 6:
        temp_mult = 0.88
    elif temp_diff <= 9:
        temp_mult = 0.72
    else:
        temp_mult = 0.50

    # Soil & pH match
    ideal_soils = [s.strip().lower() for s in str(row["ideal_soils"]).split("|")]
    soil_mult = 1.0 if soil_type.strip().lower() in ideal_soils else 0.85
    ph_mult = 1.0 if float(row["min_ph"]) <= avg_ph <= float(row["max_ph"]) else 0.90

    # Irrigation impact (vegetables perform best under borewell/drip)
    if irrigation == "borewell":
        water_mult = 1.0
    else:
        water_mult = 0.82 if weather["season_rainfall_mm"] >= float(row["water_need_mm"]) * 0.85 else 0.60

    return y * temp_mult * soil_mult * ph_mult * water_mult

def get_live_district_price(state: str, district: str, commodity: str) -> Optional[float]:
    """Optional live Agmarknet lookup when DATA_GOV_API_KEY is configured."""
    if not DATA_GOV_API_KEY:
        return None
    url = f"https://api.data.gov.in/resource/{AGMARKNET_RESOURCE_ID}"
    params = {
        "api-key": DATA_GOV_API_KEY,
        "format": "json",
        "limit": 10,
        "filters[state]": state.title(),
        "filters[district]": district.title(),
        "filters[commodity]": commodity,
    }
    try:
        records = requests.get(url, params=params, timeout=5).json().get("records", [])
        prices = [float(r["modal_price"]) for r in records if r.get("modal_price")]
        if prices:
            return round(sum(prices) / len(prices), 0)
    except Exception:
        pass
    return None


# --- API Endpoints ---

@app.get("/api/villages")
def autocomplete_villages(q: str = Query(..., min_length=2), limit: int = 8):
    tokens = [t.strip().replace('"', "") for t in q.split() if t.strip()]
    if not tokens:
        return []
    fts_query = " ".join(f'"{t}"*' for t in tokens)

    conn = sqlite3.connect(DB_PATH)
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
    conn.close()
    return results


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

    # 1. Pre-filter candidate crops by duration, water feasibility, and budget
    candidates = crop_meta_df.copy()
    
    valid_state_crops = STATE_VALID_CROPS.get(state_clean)
    if valid_state_crops:
        candidates = candidates[candidates["apy_crop"].isin(valid_state_crops)]

    if req.max_duration_days is not None:
        candidates = candidates[candidates["min_days"] <= req.max_duration_days]

    if req.irrigation == "rainfed":
        candidates = candidates[~candidates["apy_crop"].isin(STRICT_IRRIGATED_CROPS)]
        candidates = candidates[candidates["water_need_mm"] <= max(weather["season_rainfall_mm"] * 1.35, 420)]

    if candidates.empty:
        return {
            "location": req.model_dump(),
            "weather": {k: weather[k] for k in ["avg_temp_c", "season_rainfall_mm", "season_et0_mm", "source"]},
            "recommendations": [],
            "message": "No crops matched your strict duration, rainfall, or budget filters. Try increasing max days or switching to borewell.",
        }

    # 2. Build batch feature matrix matching LightGBM training categories exactly
    rows = []
    for _, c in candidates.iterrows():
        rows.append({
            "state": state_clean,
            "district": district_clean,
            "soil_type": req.soil_type,
            "crop": c["apy_crop"],
            "irrigation": req.irrigation,
            "avg_ph": req.avg_ph,
            "planting_month": req.planting_month,
            "season_rainfall_mm": weather["season_rainfall_mm"],
            "avg_temp_c": weather["avg_temp_c"],
            "season_et0_mm": weather["season_et0_mm"],
        })

    X_df = pd.DataFrame(rows)
    for col in CAT_COLS:
        X_df[col] = pd.Categorical(X_df[col], categories=CATEGORY_LEVELS[col])

    # 3. Predict yield (quintals/acre) from log-scale LightGBM output
    pred_yields_per_acre = np.expm1(np.clip(model.predict(X_df[FEATURES]), 0, None))

    recommendations = []
    for (_, c), base_yield_acre in zip(candidates.iterrows(), pred_yields_per_acre):
        y_mult, cost_mult, rot_note = get_rotation_adjustment(
            req.previous_crop, c["apy_crop"], c["crop_family"]
        )
    # Supplemental irrigation adjustment based on rainfall vs. crop water need
        water_need = float(c["water_need_mm"])
        rain_ratio = weather["season_rainfall_mm"] / max(water_need, 1.0)

        if req.irrigation == "borewell":
            # Borewell eliminates dry-spell stress; bigger yield boost when rainfall is low
            irr_yield_mult = 1.22 if rain_ratio < 0.75 else (1.14 if rain_ratio < 1.0 else 1.06)
            # Only pay full pumping cost when rainfall is below crop need
            pump_factor = 1.0 if rain_ratio < 0.75 else (0.65 if rain_ratio < 1.0 else 0.30)
            irr_extra = float(c["borewell_extra_inr"]) * pump_factor
        else:
            # Rainfed crops suffer yield loss if seasonal rainfall falls short
            irr_yield_mult = 0.85 if rain_ratio < 0.80 else 1.0
            irr_extra = 0.0

        adj_yield_acre = float(base_yield_acre) * y_mult * irr_yield_mult
        total_yield_q = adj_yield_acre * req.acres
        cost_per_acre = (float(c["cost_per_acre_inr"]) * cost_mult) + irr_extra
        total_cost = cost_per_acre * req.acres

        # Hard budget filter
        if req.max_budget is not None and total_cost > req.max_budget:
            continue

        # Harvest month & price estimation
        avg_days = int((c["min_days"] + c["max_days"]) / 2)
        harvest_month_num = ((req.planting_month + max(1, round(avg_days / 30)) - 1) % 12) + 1

        live_price = get_live_district_price(state_clean, district_clean, str(c["agmarknet_name"]))
        expected_price = live_price if live_price else float(c["fallback_price_inr_q"])
        is_msp = str(c["is_msp"]).lower() == "true"

        # Conservative / High bands reflect real Indian market volatility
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
        )

        recommendations.append({
            "crop": c["display_name"],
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
            "profit_range_low_inr": round(low_profit, 0),
            "profit_range_high_inr": round(high_profit, 0),
            "price_risk": "Low (MSP Floor)" if is_msp else "High (Market Volatile)",
            "rotation_note": rot_note,
        })
# 4. Hybrid Horticulture Engine (Fresh Vegetables)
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
            harvest_month_num = ((req.planting_month + max(1, round(avg_days / 30)) - 1) % 12) + 1

            live_price = get_live_district_price(state_clean, district_clean, str(v["agmarknet_name"]))
            expected_price = live_price if live_price else float(v["fallback_price_inr_q"])

            # Vegetables have higher market price swings than MSP field crops
            low_price = expected_price * 0.65
            high_price = expected_price * 1.45

            sowing = recommend_sowing_window(
                weather["month_daily_temps"],
                weather["month_daily_rains"],
                req.planting_month,
                req.irrigation,
                float(v["opt_temp_c"]),
            )

            recommendations.append({
                "crop": v["display_name"],
                "duration_days": f"{int(v['min_days'])}–{int(v['max_days'])} days",
                "sowing_window": sowing["dates"],
                "sowing_week": sowing["week"],
                "sowing_reason": sowing["reason"],
                "harvest_month": MONTH_NAMES[harvest_month_num],
                "expected_yield_q": round(total_yield_q, 1),
                "price_per_q": round(expected_price, 0),
                "price_source": "Live Agmarknet" if live_price else "Regional Veg Avg",
                "estimated_cost_inr": round(total_cost, 0),
                "expected_net_profit_inr": round((total_yield_q * expected_price) - total_cost, 0),
                "profit_range_low_inr": round((total_yield_q * low_price) - total_cost, 0),
                "profit_range_high_inr": round((total_yield_q * high_price) - total_cost, 0),
                "price_risk": "High (Perishable Vegetable)",
                "rotation_note": rot_note,
            })
    recommendations.sort(key=lambda x: x["expected_net_profit_inr"], reverse=True)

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
        "recommendations": recommendations[:12],
        "message": "" if recommendations else "All suitable crops exceeded your maximum budget. Try increasing your budget or reducing acres.",
    }


# Serve static/index.html at root
os.makedirs("static", exist_ok=True)
app.mount("/", StaticFiles(directory="static", html=True), name="static")