import os
import sqlite3
import pandas as pd
import geopandas as gpd

VILLAGES_PATH = "data/raw/SOI_villages.parquet"
SOIL_PATH = "data/raw/district_soil.csv"
DB_PATH = "data/processed/india_villages.db"

STATE_NORMALIZE = {
    "tamilnadu": "tamil nadu",
    "lakshadweep-ut": "lakshadweep",
    "andaman & nicobar": "andaman and nicobar islands",
    "jammu & kashmir": "jammu and kashmir",
    "nct of delhi": "delhi",
    "orissa": "odisha",
    "pondicherry": "puducherry",
}


def build_village_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    print("1. Loading SOI_villages.parquet...")
    gdf = gpd.read_parquet(VILLAGES_PATH)
    gdf.columns = [c.strip().lower() for c in gdf.columns]

    # Ensure WGS84 lat/lon and extract a point inside each village polygon
    if gdf.crs and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    print("2. Computing village coordinates...")
    points = gdf.geometry.representative_point()
    gdf["lat"] = points.y.round(5)
    gdf["lon"] = points.x.round(5)

    # Prefer cleaned *_c columns, falling back to raw columns if any cell is null
    df = pd.DataFrame({
        "village": gdf["village_c"].fillna(gdf.get("village", "")).astype(str).str.strip(),
        "subdistrict": gdf["subdistrict_c"].fillna(gdf.get("subdistrict", "")).astype(str).str.strip(),
        "district_display": gdf["district_c"].fillna(gdf.get("district", "")).astype(str).str.strip(),
        "state_display": gdf["state_c"].fillna(gdf.get("state", "")).astype(str).str.strip(),
        "lat": gdf["lat"],
        "lon": gdf["lon"],
    })

    # Drop empty/invalid village rows
    df = df[
        (~df["village"].str.lower().isin(["", "none", "nan"])) &
        (~df["district_display"].str.lower().isin(["", "none", "nan"])) &
        df["lat"].notna() & df["lon"].notna()
    ].copy()

    # Normalized keys for joining with district_soil.csv
    df["state_key"] = (
        df["state_display"].str.lower()
        .str.replace("-ut", "", regex=False)
        .replace(STATE_NORMALIZE)
    )
    df["district_key"] = df["district_display"].str.lower()

    print("3. Merging district_soil.csv...")
    soil = pd.read_csv(SOIL_PATH)
    soil["state_key"] = soil["state"].astype(str).str.strip().str.lower()
    soil["district_key"] = soil["district"].astype(str).str.strip().str.lower()
    soil = soil[["state_key", "district_key", "soil_type", "avg_ph"]].drop_duplicates(
        subset=["state_key", "district_key"]
    )

    merged = df.merge(soil, on=["state_key", "district_key"], how="left")
    merged["soil_type"] = merged["soil_type"].fillna("Alluvial")
    merged["avg_ph"] = merged["avg_ph"].fillna(6.8)

    # Deduplicate identical village entries in the same subdistrict/district
    merged = merged.drop_duplicates(subset=["village", "subdistrict", "district_key", "state_key"])

    print(f"4. Building SQLite FTS5 index ({len(merged):,} villages)...")
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA synchronous = OFF;")
    conn.execute("PRAGMA journal_mode = MEMORY;")

    # FTS5 virtual table for instant prefix autocomplete (< 15ms)
    conn.execute("""
        CREATE VIRTUAL TABLE villages_fts USING fts5(
            village,
            subdistrict,
            district,
            state,
            lat UNINDEXED,
            lon UNINDEXED,
            soil_type UNINDEXED,
            avg_ph UNINDEXED,
            tokenize='unicode61 remove_diacritics 2'
        );
    """)

    rows = merged[[
        "village", "subdistrict", "district_display", "state_display",
        "lat", "lon", "soil_type", "avg_ph"
    ]].values.tolist()

    conn.executemany(
        "INSERT INTO villages_fts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows
    )
    conn.commit()
    conn.close()
    print(f"Done! Created {DB_PATH}")


def search_villages(query: str, limit: int = 8) -> list[dict]:
    """Prefix search across village, subdistrict, district, and state."""
    tokens = [t.strip() for t in query.split() if t.strip()]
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
    results = [dict(r) for r in cur.fetchall()]
    conn.close()
    return results


if __name__ == "__main__":
    build_village_db()
    print("\n--- Quick Search Test ('chelur') ---")
    for r in search_villages("chelur", limit=5):
        print(f"  {r['village']}, {r['subdistrict']}, {r['district']}, {r['state']} | {r['soil_type']} (pH {r['avg_ph']}) | ({r['lat']}, {r['lon']})")