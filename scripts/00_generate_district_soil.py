import os
import time
import requests
import pandas as pd
import geopandas as gpd

VILLAGES_PATH = "data/raw/SOI_villages.parquet"
OUTPUT_SOIL_PATH = "data/raw/district_soil.csv"

# Set to None for all Indian states, or e.g. ["karnataka"] for a quick test
FILTER_STATES = None

STATE_NORMALIZE = {
    "tamilnadu": "tamil nadu",
    "lakshadweep-ut": "lakshadweep",
    "andaman & nicobar": "andaman and nicobar islands",
    "jammu & kashmir": "jammu and kashmir",
    "nct of delhi": "delhi",
    "orissa": "odisha",
    "pondicherry": "puducherry",
}

# Fallback dominant soil (soil_type, avg_ph) if SoilGrids API rate-limits or times out
STATE_SOIL_FALLBACK = {
    "karnataka": ("Red Loamy", 6.6),
    "maharashtra": ("Black", 7.4),
    "gujarat": ("Black", 7.6),
    "madhya pradesh": ("Black", 7.3),
    "punjab": ("Alluvial", 7.5),
    "haryana": ("Alluvial", 7.6),
    "uttar pradesh": ("Alluvial", 7.4),
    "bihar": ("Alluvial", 7.2),
    "west bengal": ("Alluvial", 6.5),
    "rajasthan": ("Sandy", 7.9),
    "tamil nadu": ("Red Loamy", 6.8),
    "andhra pradesh": ("Red Loamy", 6.9),
    "telangana": ("Red Loamy", 6.8),
    "kerala": ("Laterite", 5.6),
    "odisha": ("Red Loamy", 6.2),
    "chhattisgarh": ("Red Loamy", 6.4),
    "jharkhand": ("Red Loamy", 6.1),
    "assam": ("Alluvial", 5.8),
    "himachal pradesh": ("Alluvial", 6.5),
    "uttarakhand": ("Alluvial", 6.6),
    "jammu and kashmir": ("Alluvial", 6.8),
    "goa": ("Laterite", 5.8),
}


def classify_soil(clay: float, sand: float) -> str:
    if clay >= 40:
        return "Black"
    if sand >= 70:
        return "Sandy"
    if clay >= 20 and sand >= 45:
        return "Red Loamy"
    return "Alluvial"


def main():
    os.makedirs("data/raw", exist_ok=True)
    print("1. Loading SOI_villages.parquet...")
    gdf = gpd.read_parquet(VILLAGES_PATH)
    gdf.columns = [c.strip().lower() for c in gdf.columns]

    state_col = "state_c"
    dist_col = "district_c"

    # Ensure WGS84 (lat/lon) and extract a representative center point inside each village polygon
    if gdf.crs and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    points = gdf.geometry.representative_point()
    gdf["lat"] = points.y
    gdf["lon"] = points.x

    gdf["state_clean"] = (
        gdf[state_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.replace("-ut", "", regex=False)
        .replace(STATE_NORMALIZE)
    )
    gdf["district_clean"] = gdf[dist_col].astype(str).str.strip().str.lower()

    # Drop invalid/empty rows
    gdf = gdf[
        (~gdf["state_clean"].isin(["none", "nan", ""])) &
        (~gdf["district_clean"].isin(["none", "nan", ""]))
    ]

    if FILTER_STATES:
        gdf = gdf[gdf["state_clean"].isin([s.lower() for s in FILTER_STATES])]

    # Compute 1 representative (lat, lon) per (state, district)
    districts = (
        gdf.groupby(["state_clean", "district_clean"], as_index=False)[["lat", "lon"]]
        .mean()
        .dropna()
    )

    # Resume support: load already-fetched districts if CSV exists
    if os.path.exists(OUTPUT_SOIL_PATH):
        existing_df = pd.read_csv(OUTPUT_SOIL_PATH)
        rows = existing_df.to_dict(orient="records")
        done = set(zip(existing_df["state"], existing_df["district"]))
        print(f"2. Resuming: {len(done)} districts already saved. Total districts: {len(districts)}.")
    else:
        rows = []
        done = set()
        print(f"2. Found {len(districts)} unique districts across India. Fetching soil data...")

    url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    processed_this_run = 0

    for _, row in districts.iterrows():
        st, dt = row["state_clean"], row["district_clean"]
        if (st, dt) in done:
            continue

        soil_type, ph = STATE_SOIL_FALLBACK.get(st, ("Alluvial", 6.8))

        try:
            r = requests.get(
                url,
                params={
                    "lat": round(row["lat"], 4),
                    "lon": round(row["lon"], 4),
                    "property": ["clay", "sand", "phh2o"],
                    "depth": ["0-15cm"],
                    "value": ["mean"],
                },
                timeout=8,
            )
            if r.status_code == 200:
                layers = {
                    l["name"]: l["depths"][0]["values"]["mean"] / l["unit_measure"]["d_factor"]
                    for l in r.json()["properties"]["layers"]
                    if l["depths"][0]["values"]["mean"] is not None
                }
                if "clay" in layers and "sand" in layers:
                    soil_type = classify_soil(layers["clay"] / 10.0, layers["sand"] / 10.0)
                if "phh2o" in layers:
                    ph = round(layers["phh2o"], 2)
        except Exception:
            pass  # Uses STATE_SOIL_FALLBACK automatically

        rows.append({
            "state": st,
            "district": dt,
            "lat": round(row["lat"], 4),
            "lon": round(row["lon"], 4),
            "soil_type": soil_type,
            "avg_ph": ph,
        })
        done.add((st, dt))
        processed_this_run += 1

        # Checkpoint every 25 districts
        if processed_this_run % 25 == 0:
            pd.DataFrame(rows).to_csv(OUTPUT_SOIL_PATH, index=False)
            print(f"   Saved {len(rows)}/{len(districts)} districts...")

        time.sleep(0.5)

    pd.DataFrame(rows).to_csv(OUTPUT_SOIL_PATH, index=False)
    print(f"Done! Created {OUTPUT_SOIL_PATH} with {len(rows)} districts.")


if __name__ == "__main__":
    main()