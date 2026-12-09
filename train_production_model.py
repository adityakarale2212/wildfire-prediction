import os
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.geometry import Point, Polygon

from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss
)

FEATURES = ['temperature', 'humidity', 'wind_speed', 'oni_index', 'ndvi', 'elevation', 'slope']
TARGET = 'fire_occurred'

# Terrestrial polygon enclosing the Western Ghats land corridor
GHATS_LAND_POLYGON = Polygon([
    (72.6, 21.2),  # North Gujarat / Daman border
    (74.8, 21.2),  # Satpura / Tapi margin
    (75.5, 19.5),  # East of Nashik / Ahmednagar
    (76.0, 17.5),  # Maharashtra-Karnataka interior
    (76.8, 15.0),  # Central Karnataka margin
    (77.6, 12.0),  # Mysore plateau / Nilgiris East
    (77.9, 10.0),  # Anamalai / Palani hills East
    (77.6, 8.2),   # Kanyakumari tip
    (77.0, 8.2),   # South Kerala coast
    (76.2, 9.8),   # Kochi coast
    (75.5, 11.8),  # Kozhikode / Kannur coast
    (74.7, 13.5),  # Mangalore / Udupi coast
    (73.8, 15.5),  # Goa coast
    (73.0, 18.0),  # Konkan coast / Raigad
    (72.7, 19.5),  # Mumbai / Thane coast
    (72.6, 21.2)   # Close loop
])

def filter_land_grid_cells(df):
    """Filters unique grid cells against the land boundary polygon."""
    unique_cells = df[['grid_id', 'centroid_lat', 'centroid_lon']].drop_duplicates()
    if hasattr(shapely, 'contains_xy'):
        is_land = shapely.contains_xy(
            GHATS_LAND_POLYGON,
            unique_cells['centroid_lon'].to_numpy(dtype=float),
            unique_cells['centroid_lat'].to_numpy(dtype=float),
        )
    else:
        points = [Point(xy) for xy in zip(unique_cells['centroid_lon'], unique_cells['centroid_lat'])]
        is_land = [GHATS_LAND_POLYGON.contains(p) for p in points]
    valid_land_ids = set(unique_cells[is_land]['grid_id'])
    
    return df[df['grid_id'].isin(valid_land_ids)].copy()

def train_and_export_pipeline():
    os.makedirs("outputs", exist_ok=True)
    
    print("1/5 Loading master training dataset...")
    df = pd.read_csv("data/master_training_dataset.csv")
    df['date'] = pd.to_datetime(df['date'])
    
    # 1. Filter out Arabian Sea ocean cells
    initial_rows = len(df)
    df = filter_land_grid_cells(df)
    print(f"   Land cells preserved: {len(df):,} / {initial_rows:,} (dropped ocean grid cells)")
    
    # 2. Chronological Split (Train: Jan-Aug 2023 | Test: Sep-Dec 2023)
    split_date = pd.to_datetime("2023-09-01")
    train_mask = df['date'] < split_date
    test_mask = df['date'] >= split_date
    
    df_train = df[train_mask].copy()
    df_test = df[test_mask].copy()
    
    print(f"   Train Records: {len(df_train):,} | Test Records: {len(df_test):,}")
    
    # 3. Subsampling non-fire cases (10:1 ratio) to balance classes and optimize memory
    positives = df_train[df_train[TARGET] == 1]
    if positives.empty:
        raise ValueError("No positive fire samples found in training split.")
    neg_pool = df_train[df_train[TARGET] == 0]
    neg_sample_n = min(len(positives) * 10, len(neg_pool))
    negatives = neg_pool.sample(n=neg_sample_n, random_state=42)
    df_train_balanced = pd.concat([positives, negatives]).sample(frac=1.0, random_state=42)
    
    X_train = df_train_balanced[FEATURES]
    y_train = df_train_balanced[TARGET]
    
    X_test = df_test[FEATURES]
    y_test = df_test[TARGET]
    
    print(f"2/5 Training Random Forest on {len(X_train):,} balanced samples...")
    base_rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_split=6,
        class_weight='balanced_subsample',
        random_state=42,
        n_jobs=-1
    )
    
    # Probability Calibration via Isotonic Regression
    print("3/5 Calibrating continuous risk probabilities...")
    calibrated_model = CalibratedClassifierCV(estimator=base_rf, method='isotonic', cv=3)
    calibrated_model.fit(X_train, y_train)
    
    # 4. Evaluate on unseen test horizon
    print("4/5 Evaluating model on unseen test horizon...")
    test_probs = calibrated_model.predict_proba(X_test)[:, 1]
    
    pr_auc = average_precision_score(y_test, test_probs)
    roc_auc = roc_auc_score(y_test, test_probs)
    brier = brier_score_loss(y_test, test_probs)
    
    print("\n" + "="*45)
    print("📊 MODEL EVALUATION METRICS (TEST HORIZON)")
    print("="*45)
    print(f"PR-AUC (Average Precision) : {pr_auc:.4f}")
    print(f"ROC-AUC Score              : {roc_auc:.4f}")
    print(f"Brier Calibration Loss     : {brier:.4f}")
    print("="*45 + "\n")
    
    # 5. Export Model Artifact
    model_export_path = "outputs/calibrated_rf_model.joblib"
    joblib.dump(calibrated_model, model_export_path)
    print(f"Exported serialized model to: {model_export_path}")
    
    # 6. Generate GeoJSON spanning Peak Fire Season (March-April) & Fall Horizon (October)
    print("5/5 Generating GIS predictions layer for interactive map...")
    
    export_slice = df[
        ((df['date'] >= '2023-03-01') & (df['date'] <= '2023-04-30')) |
        ((df['date'] >= '2023-10-01') & (df['date'] <= '2023-10-15'))
    ].copy()
    
    if export_slice.empty:
        print("Warning: No records matched export date horizon; skipping GeoJSON export.")
        return

    export_slice['fire_probability'] = calibrated_model.predict_proba(export_slice[FEATURES])[:, 1]
    
    # Assign Risk Tiers
    conditions = [
        export_slice['fire_probability'] < 0.25,
        (export_slice['fire_probability'] >= 0.25) & (export_slice['fire_probability'] < 0.50),
        (export_slice['fire_probability'] >= 0.50) & (export_slice['fire_probability'] < 0.75),
        export_slice['fire_probability'] >= 0.75
    ]
    tiers = ['Low Risk', 'Moderate Risk', 'High Risk', 'Very High Risk']
    export_slice['alert_level'] = np.select(conditions, tiers, default='Low Risk')
    
    # Stratified daily sampling: preserve all active fires while sub-sampling quiet cells
    sampled_dfs = []
    for _, group in export_slice.groupby('date'):
        fires = group[group['fire_occurred'] == 1]
        non_fires = group[group['fire_occurred'] == 0]
        n_sample = min(250, len(non_fires))
        non_fires_sampled = non_fires.sample(n=n_sample, random_state=42) if len(non_fires) > 0 else non_fires
        sampled_dfs.append(pd.concat([fires, non_fires_sampled]))
        
    export_df = pd.concat(sampled_dfs, ignore_index=True)
    
    # Format date as ISO string for GeoJSON serialization
    export_df['date'] = pd.to_datetime(export_df['date']).dt.strftime('%Y-%m-%d')
    
    geometry = [Point(xy) for xy in zip(export_df['centroid_lon'], export_df['centroid_lat'])]
    gdf_predictions = gpd.GeoDataFrame(export_df, geometry=geometry, crs="EPSG:4326")
    
    geojson_export_path = "outputs/test_predictions.geojson"
    gdf_predictions.to_file(geojson_export_path, driver="GeoJSON")
    print(f"Exported GIS layer to {geojson_export_path} ({len(gdf_predictions):,} points)")

if __name__ == "__main__":
    train_and_export_pipeline()