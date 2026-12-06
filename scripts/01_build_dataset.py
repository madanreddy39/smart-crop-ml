import os
import time
import requests
import numpy as np
import pandas as pd
from difflib import get_close_matches

# --- Configuration ---
APY_PATH = "data/raw/APY.csv"
SOIL_PATH = "data/raw/district_soil.csv"
WEATHER_CACHE_PATH = "data/processed/weather_cache.csv"
OUTPUT_PATH = "data/processed/training_data.csv"

MIN_YEAR = 2010
FILTER_STATES = None  # None = all Indian states

STATE_NORMALIZE = {
    "tamilnadu": "tamil nadu",
    "andaman & nicobar": "andaman and nicobar islands",
    "jammu & kashmir": "jammu and kashmir",
    "orissa": "odisha",
    "pondicherry": "puducherry",
}

SEASON_TO_MONTH = {
    "kharif": 6,
    "rabi": 10,
    "summer": 2,
    "zaid": 2,
    "autumn": 9,
    "winter": 11,
    "whole year": 6,
}

IRRIGATED_CROPS = {
    "sugarcane", "banana", "paddy", "rice", "wheat", "tomato", "onion", "potato"
}


def load_and_clean_apy(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    rename_map = {
        "state_name": "state",
        "district_name": "district",
        "year": "crop_year",
    }
    df = df.rename(columns=rename_map)

    required = ["state", "district", "crop_year", "season", "crop", "area", "production"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns in {path}: {missing}. Found: {list(df.columns)}")

    for col in ["state", "district", "season", "crop"]:
        df[col] = df[col].astype(str).str.strip().str.lower()

    df["state"] = df["state"].replace(STATE_NORMALIZE)

    df["crop_year"] = pd.to_numeric(df["crop_year"].astype(str).str[:4], errors="coerce")
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df["production"] = pd.to_numeric(df["production"], errors="coerce")

    df = df.dropna(subset=["crop_year", "area", "production"])
    df = df[(df["crop_year"] >= MIN_YEAR) & (df["area"] > 0) & (df["production"] > 0)].copy()
    df["crop_year"] = df["crop_year"].astype(int)

    if FILTER_STATES:
        df = df[df["state"].isin([s.lower() for s in FILTER_STATES])]

    df["planting_month"] = df["season"].map(SEASON_TO_MONTH)
    df = df.dropna(subset=["planting_month"]).copy()
    df["planting_month"] = df["planting_month"].astype(int)

    # Convert Tonnes/Hectare -> Quintals/Acre
    df["yield_q_per_acre"] = (df["production"] / df["area"]) * 4.04686

    # Remove extreme top 1% data-entry outliers per crop
    q99 = df.groupby("crop")["yield_q_per_acre"].transform(lambda s: s.quantile(0.99))
    df = df[df["yield_q_per_acre"] <= q99].copy()

    return df


def align_district_names(apy_df: pd.DataFrame, soil_df: pd.DataFrame, cutoff: float = 0.78) -> pd.DataFrame:
    """Maps misspelled APY district names to the closest matching district in the same state."""
    soil_by_state = soil_df.groupby("state")["district"].apply(set).to_dict()
    mapping = {}

    for st, dt in apy_df[["state", "district"]].drop_duplicates().values:
        valid_districts = soil_by_state.get(st, set())
        if dt in valid_districts:
            continue
        match = get_close_matches(dt, list(valid_districts), n=1, cutoff=cutoff)
        if match:
            mapping[(st, dt)] = match[0]

    print(f"   Fuzzy-matched {len(mapping)} additional districts.")
    apy_df = apy_df.copy()
    apy_df["district"] = [
        mapping.get((st, dt), dt) for st, dt in zip(apy_df["state"], apy_df["district"])
    ]
    return apy_df


def fetch_district_daily_weather(lat: float, lon: float, start_year: int, end_year: int) -> pd.DataFrame | None:
    """Fetches daily temperature, rainfall, and ET0 for a district in one API call."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": round(lat, 4),
        "longitude": round(lon, 4),
        "start_date": f"{start_year}-01-01",
        "end_date": f"{end_year + 1}-04-30",
        "daily": ["temperature_2m_mean", "precipitation_sum", "et0_fao_evapotranspiration"],
        "timezone": "Asia/Kolkata",
    }

    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=30)
            if r.status_code == 429:
                wait = 30 * (attempt + 1)
                print(f"Rate limited (429). Waiting {wait}s...")
                time.sleep(wait)
                continue
            r.raise_for_status()
            daily = r.json().get("daily", {})
            if not daily or "time" not in daily:
                return None

            wdf = pd.DataFrame({
                "date": pd.to_datetime(daily["time"]),
                "temp": daily["temperature_2m_mean"],
                "rain": daily["precipitation_sum"],
                "et0": daily["et0_fao_evapotranspiration"],
            })
            wdf["year"] = wdf["date"].dt.year
            wdf["month"] = wdf["date"].dt.month
            return wdf.groupby(["year", "month"], as_index=False).agg(
                temp=("temp", "mean"),
                rain=("rain", "sum"),
                et0=("et0", "sum"),
            )
        except Exception as e:
            print(f"Weather fetch error (attempt {attempt + 1}): {e}")
            time.sleep(3)
    return None


def compute_seasonal_weather(monthly_df: pd.DataFrame, state: str, district: str, years: list[int]) -> list[dict]:
    """Rolls up 4-month growing-window weather for each planting month."""
    records = []
    lookup = monthly_df.set_index(["year", "month"]).to_dict(orient="index")

    for yr in years:
        for p_month in set(SEASON_TO_MONTH.values()):
            temps, rains, et0s = [], [], []
            for offset in range(4):
                m = ((p_month + offset - 1) % 12) + 1
                y = yr + (1 if (p_month + offset) > 12 else 0)
                val = lookup.get((y, m))
                if val:
                    if pd.notna(val["temp"]): temps.append(val["temp"])
                    if pd.notna(val["rain"]): rains.append(val["rain"])
                    if pd.notna(val["et0"]): et0s.append(val["et0"])

            if temps and rains:
                records.append({
                    "state": state,
                    "district": district,
                    "crop_year": yr,
                    "planting_month": p_month,
                    "avg_temp_c": round(float(np.mean(temps)), 2),
                    "season_rainfall_mm": round(float(np.sum(rains)), 1),
                    "season_et0_mm": round(float(np.sum(et0s)), 1) if et0s else 450.0,
                })
    return records


def main():
    os.makedirs("data/processed", exist_ok=True)

    print("1. Cleaning APY.csv...")
    apy = load_and_clean_apy(APY_PATH)
    print(f"   Cleaned APY rows: {len(apy):,}")

    print("2. Merging district_soil.csv...")
    soil = pd.read_csv(SOIL_PATH)
    soil["state"] = soil["state"].astype(str).str.strip().str.lower()
    soil["district"] = soil["district"].astype(str).str.strip().str.lower()

    apy = align_district_names(apy, soil)
    merged = apy.merge(soil, on=["state", "district"], how="inner")
    print(f"   Matched rows after soil merge: {len(merged):,} ({merged['district'].nunique()} unique districts)")

    if merged.empty:
        raise RuntimeError("0 rows matched between APY.csv and district_soil.csv.")

    if os.path.exists(WEATHER_CACHE_PATH):
        weather_df = pd.read_csv(WEATHER_CACHE_PATH)
        done_districts = set(zip(weather_df["state"], weather_df["district"]))
        print(f"3. Loaded weather cache ({len(done_districts)} districts already fetched).")
    else:
        weather_df = pd.DataFrame()
        done_districts = set()

    unique_districts = merged[["state", "district", "lat", "lon"]].drop_duplicates()
    min_yr, max_yr = int(merged["crop_year"].min()), int(merged["crop_year"].max())
    all_years = sorted(merged["crop_year"].unique().tolist())

    new_records = []
    for _, row in unique_districts.iterrows():
        key = (row["state"], row["district"])
        if key in done_districts:
            continue

        print(f"   Fetching weather for {row['district'].title()}, {row['state'].title()} ({min_yr}-{max_yr})...")
        monthly = fetch_district_daily_weather(row["lat"], row["lon"], min_yr, max_yr)
        if monthly is not None:
            new_records.extend(compute_seasonal_weather(monthly, row["state"], row["district"], all_years))

        done_districts.add(key)
        if len(new_records) > 0 and len(done_districts) % 15 == 0:
            weather_df = pd.concat([weather_df, pd.DataFrame(new_records)], ignore_index=True)
            weather_df.to_csv(WEATHER_CACHE_PATH, index=False)
            new_records = []

        time.sleep(2.5)

    if new_records:
        weather_df = pd.concat([weather_df, pd.DataFrame(new_records)], ignore_index=True)
        weather_df.to_csv(WEATHER_CACHE_PATH, index=False)

    print("4. Merging weather and creating final training_data.csv...")
    final_df = merged.merge(
        weather_df,
        on=["state", "district", "crop_year", "planting_month"],
        how="inner",
    )

    final_df["irrigation"] = np.where(
        (final_df["crop"].isin(IRRIGATED_CROPS)) |
        ((final_df["planting_month"].isin([2, 10, 11])) & (final_df["season_rainfall_mm"] < 200)),
        "borewell",
        "rainfed",
    )

    keep_cols = [
        "state", "district", "soil_type", "avg_ph",
        "crop", "irrigation", "planting_month", "crop_year",
        "season_rainfall_mm", "avg_temp_c", "season_et0_mm",
        "yield_q_per_acre",
    ]
    final_df = final_df[keep_cols].dropna()
    final_df.to_csv(OUTPUT_PATH, index=False)
    print(f"Done! Saved {len(final_df):,} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()