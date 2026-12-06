import os
import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error

DATA_PATH = "data/processed/training_data.csv"
MODEL_PATH = "models/yield_lgbm.joblib"
META_PATH = "models/model_meta.json"

CAT_COLS = ["state", "district", "soil_type", "crop", "irrigation"]
NUM_COLS = [
    "avg_ph",
    "planting_month",
    "season_rainfall_mm",
    "avg_temp_c",
    "season_et0_mm",
]
FEATURES = CAT_COLS + NUM_COLS
TARGET = "yield_q_per_acre"


def compute_top_k_accuracy(test_df: pd.DataFrame, preds: np.ndarray, k: int = 3) -> float:
    """
    Checks how often the historically highest-yielding crop in a (district, year, season)
    appears in the model's top-K predicted crops.
    """
    eval_df = test_df[["state", "district", "crop_year", "planting_month", "crop", TARGET]].copy()
    eval_df["pred_yield"] = preds

    hits = 0
    total_groups = 0

    for _, group in eval_df.groupby(["state", "district", "crop_year", "planting_month"]):
        if len(group) < k + 1:
            continue
        actual_best_crop = group.loc[group[TARGET].idxmax(), "crop"]
        top_k_pred_crops = set(group.nlargest(k, "pred_yield")["crop"])
        if actual_best_crop in top_k_pred_crops:
            hits += 1
        total_groups += 1

    return (hits / total_groups * 100.0) if total_groups > 0 else 0.0


def main():
    os.makedirs("models", exist_ok=True)

    print(f"1. Loading {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    print(f"   Total rows: {len(df):,} | Unique crops: {df['crop'].nunique()} | Years: {df['crop_year'].min()}–{df['crop_year'].max()}")

    # Cast categorical columns and save category lists for the FastAPI backend
    category_levels = {}
    for col in CAT_COLS:
        df[col] = df[col].astype("category")
        category_levels[col] = df[col].cat.categories.tolist()

    # Dynamic time-based split: hold out the most recent 2 years for testing
    max_year = int(df["crop_year"].max())
    split_year = max_year - 1

    train_df = df[df["crop_year"] < split_year].copy()
    test_df = df[df["crop_year"] >= split_year].copy()
    print(f"2. Time split: Train (< {split_year}) = {len(train_df):,} rows | Test (>= {split_year}) = {len(test_df):,} rows")

    X_train, y_train_log = train_df[FEATURES], np.log1p(train_df[TARGET])
    X_test, y_test_log = test_df[FEATURES], np.log1p(test_df[TARGET])

    print("3. Training LightGBM Regressor...")
    model = lgb.LGBMRegressor(
        n_estimators=1200,
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=30,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train_log,
        eval_set=[(X_test, y_test_log)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=200),
        ],
    )

    # Convert log predictions back to quintals/acre
    preds_log = model.predict(X_test)
    preds = np.expm1(np.clip(preds_log, 0, None))
    y_true = test_df[TARGET].values

    r2_log = r2_score(y_test_log, preds_log)
    r2_raw = r2_score(y_true, preds)
    mae = mean_absolute_error(y_true, preds)
    mape = mean_absolute_percentage_error(y_true, preds) * 100.0
    top3_acc = compute_top_k_accuracy(test_df, preds, k=3)

    print("\n--- Validation Results ---")
    print(f"Log-Scale R²:            {r2_log:.4f}")
    print(f"Raw Yield R²:            {r2_raw:.4f}")
    print(f"MAE (quintals/acre):     {mae:.2f}")
    print(f"MAPE:                    {mape:.2f}%")
    print(f"Top-3 Crop Accuracy:     {top3_acc:.2f}%")

    # Save model and metadata
    joblib.dump(model, MODEL_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "features": FEATURES,
                "cat_cols": CAT_COLS,
                "category_levels": category_levels,
                "metrics": {
                    "r2_log": round(r2_log, 4),
                    "r2_raw": round(r2_raw, 4),
                    "mae": round(mae, 2),
                    "top3_accuracy_pct": round(top3_acc, 2),
                },
            },
            f,
            indent=2,
        )

    print(f"\nSaved trained model to {MODEL_PATH} and metadata to {META_PATH}")


if __name__ == "__main__":
    main()