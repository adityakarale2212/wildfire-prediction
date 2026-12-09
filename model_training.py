"""
Phase 2: Model Training, Spatio-Temporal Evaluation, and Probability Calibration.
Wildfire Early-Warning System for Western Ghats.

This script implements a production-grade machine learning pipeline for predicting wildfire risk.
It includes:
1. Temporal Train-Test Splitting
2. Spatial Cross-Validation using GroupKFold
3. Random Forest Model Training with Class Balancing & Hyperparameter Tuning
4. Probability Calibration (Isotonic)
5. Risk Stratification into standard danger tiers
6. Comprehensive Rare-Event Evaluation Metrics & Feature Importance Analysis
7. Serialization of the model (.joblib) and export of predictions (GeoJSON)
"""

import os
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
from datetime import datetime, timedelta
from typing import Dict, Any, Tuple, List
from shapely.geometry import Point

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    precision_recall_curve, auc, roc_auc_score, recall_score,
    precision_score, f1_score, brier_score_loss
)
from sklearn.inspection import permutation_importance

def generate_mock_data(n_samples: int = 5000) -> pd.DataFrame:
    """
    Generates synthetic data matching the expected schema to demonstrate the workflow.
    """
    np.random.seed(42)
    dates = [datetime(2022, 1, 1) + timedelta(days=np.random.randint(0, 730)) for _ in range(n_samples)]
    
    df = pd.DataFrame({
        'grid_id': np.random.randint(1, 100, n_samples),
        'district_id': np.random.randint(1, 15, n_samples),
        'date': dates,
        'latitude': np.random.uniform(8.0, 21.0, n_samples),
        'longitude': np.random.uniform(73.0, 77.0, n_samples),
        'temperature': np.random.uniform(20.0, 45.0, n_samples),
        'humidity': np.random.uniform(10.0, 90.0, n_samples),
        'wind_speed': np.random.uniform(0.0, 15.0, n_samples),
        'oni_index': np.random.uniform(-2.0, 2.5, n_samples),
        'ndvi': np.random.uniform(0.1, 0.9, n_samples),
        'elevation': np.random.uniform(0, 2000, n_samples),
        'slope': np.random.uniform(0, 45, n_samples),
    })
    
    # Generate synthetic target with logical correlation to features (imbalanced)
    risk_score = (
        (df['temperature'] - 20) / 25 * 0.3 +
        (90 - df['humidity']) / 80 * 0.3 +
        (df['oni_index'] + 2) / 4.5 * 0.2 +
        (0.9 - df['ndvi']) / 0.8 * 0.2
    )
    df['fire_occurred'] = (np.random.rand(n_samples) < (risk_score * 0.15)).astype(int) 
    return df

def temporal_split(
    df: pd.DataFrame, 
    date_col: str = 'date', 
    split_date_str: str = '2023-09-01'
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits the dataset temporally to reserve the most recent period for out-of-time evaluation.
    """
    df[date_col] = pd.to_datetime(df[date_col])
    split_date = pd.to_datetime(split_date_str)
    
    train_df = df[df[date_col] < split_date].copy()
    test_df = df[df[date_col] >= split_date].copy()
    
    print(f"Temporal Split ({split_date_str}):")
    print(f"  Train samples: {len(train_df)}")
    print(f"  Test samples: {len(test_df)}")
    
    return train_df, test_df

def prepare_features_target(
    df: pd.DataFrame, 
    target_col: str, 
    drop_cols: List[str]
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separates features and target variable, dropping non-predictive identifiers.
    """
    X = df.drop(columns=[target_col] + drop_cols, errors='ignore')
    y = df[target_col]
    return X, y

def train_and_tune_model(
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    groups: pd.Series, 
    random_state: int = 42
) -> RandomForestClassifier:
    """
    Trains a RandomForest with RandomizedSearchCV and Spatial GroupKFold CV.
    Handles class imbalance using 'balanced_subsample'.
    """
    print("\nStarting hyperparameter tuning with Spatial GroupKFold...")
    
    rf = RandomForestClassifier(class_weight='balanced_subsample', random_state=random_state)
    
    param_distributions = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 15, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    # Group by spatial blocks (district_id) to prevent spatial data leakage
    n_groups = groups.nunique()
    if n_groups < 2:
        raise ValueError(f"GroupKFold requires at least 2 spatial groups, got {n_groups}.")
    gkf = GroupKFold(n_splits=min(5, n_groups))
    
    search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_distributions,
        n_iter=10,
        cv=gkf,
        scoring='average_precision', # Optimizing for rare events (PR-AUC)
        n_jobs=-1,
        random_state=random_state,
        verbose=1
    )
    
    search.fit(X_train, y_train, groups=groups)
    print(f"Best parameters found: {search.best_params_}")
    
    return search.best_estimator_

def calibrate_model(
    model: RandomForestClassifier, 
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    cv: Any = 5
) -> CalibratedClassifierCV:
    """
    Calibrates model probabilities using CalibratedClassifierCV.
    """
    print("\nCalibrating model probabilities (isotonic)...")
    min_class_count = int(y_train.value_counts().min())
    effective_cv = min(cv, min_class_count) if isinstance(cv, int) and min_class_count >= 2 else cv
    calibrated_clf = CalibratedClassifierCV(estimator=model, method='isotonic', cv=effective_cv)
    calibrated_clf.fit(X_train, y_train)
    return calibrated_clf

def assign_risk_tiers(probabilities: np.ndarray) -> np.ndarray:
    """
    Maps calibrated probabilities to discrete operational alert levels.
    """
    conditions = [
        probabilities < 0.25,
        (probabilities >= 0.25) & (probabilities < 0.50),
        (probabilities >= 0.50) & (probabilities < 0.75),
        probabilities >= 0.75
    ]
    choices = ['Low Risk', 'Moderate Risk', 'High Risk', 'Very High Risk']
    return np.select(conditions, choices, default='Unknown')

def evaluate_model(
    y_true: pd.Series, 
    y_probs: np.ndarray, 
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Computes evaluation metrics suited for rare-event imbalance.
    """
    precision_arr, recall_arr, _ = precision_recall_curve(y_true, y_probs)
    pr_auc = auc(recall_arr, precision_arr)
    
    roc_auc = roc_auc_score(y_true, y_probs) if pd.Series(y_true).nunique() > 1 else float('nan')
    
    metrics = {
        'ROC-AUC': roc_auc,
        'PR-AUC (Average Precision)': pr_auc,
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
        'Brier Score Loss': brier_score_loss(y_true, y_probs)
    }
    
    print("\n--- Model Evaluation Metrics ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
        
    return metrics

def analyze_feature_importance(
    model: RandomForestClassifier, 
    X_test: pd.DataFrame, 
    y_test: pd.Series, 
    feature_names: List[str]
) -> None:
    """
    Extracts and displays MDI Gini importance and Permutation Importance.
    """
    # MDI Importance from the base Random Forest
    mdi_importances = model.feature_importances_
    mdi_series = pd.Series(mdi_importances, index=feature_names).sort_values(ascending=False)
    
    print("\n--- MDI Gini Feature Importances ---")
    print(mdi_series.to_string())
    
    # Permutation Importance
    print("\nComputing Permutation Importances (this may take a moment)...")
    result = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1)
    perm_series = pd.Series(result.importances_mean, index=feature_names).sort_values(ascending=False)
    
    print("\n--- Permutation Feature Importances ---")
    print(perm_series.to_string())

def export_geojson(
    df: pd.DataFrame, 
    probabilities: np.ndarray, 
    alert_levels: np.ndarray, 
    output_path: str
) -> None:
    """
    Exports the evaluated dataset with predictions and geometry into a GeoJSON file.
    """
    print(f"\nExporting GeoJSON to {output_path}...")
    out_df = df.copy()
    out_df['fire_probability'] = probabilities
    out_df['alert_level'] = alert_levels
    
    # Ensure date is string for JSON serialization
    out_df['date'] = out_df['date'].astype(str)
    
    # Create Geometry
    geometry = [Point(xy) for xy in zip(out_df['longitude'], out_df['latitude'])]
    gdf = gpd.GeoDataFrame(out_df, geometry=geometry, crs="EPSG:4326")
    
    gdf.to_file(output_path, driver='GeoJSON')
    print("Export complete.")

def main(config: Dict[str, Any]):
    """
    Main orchestrator for Phase 2.
    """
    print("=== Phase 2: Model Training and Evaluation Pipeline ===\n")
    
    # 1. Load Data (Using Mock Data for demonstration)
    print("Generating Mock Data...")
    df = generate_mock_data(n_samples=config['n_samples'])
    print(f"Total dataset shape: {df.shape}")
    print(f"Target distribution:\n{df['fire_occurred'].value_counts(normalize=True)}")
    
    # 2. Data Splitting (Temporal)
    train_df, test_df = temporal_split(
        df, 
        date_col='date', 
        split_date_str=config['split_date']
    )
    
    # Columns to exclude from features (identifiers and coordinates)
    drop_cols = ['grid_id', 'district_id', 'date', 'latitude', 'longitude']
    target_col = 'fire_occurred'
    
    X_train, y_train = prepare_features_target(train_df, target_col, drop_cols)
    X_test, y_test = prepare_features_target(test_df, target_col, drop_cols)
    
    # Spatial groups for Cross-Validation
    groups_train = train_df['district_id']
    
    # 3. Model Training & Class Balancing
    best_rf = train_and_tune_model(X_train, y_train, groups=groups_train)
    
    # 4. Probability Calibration
    calibrated_model = calibrate_model(best_rf, X_train, y_train, cv=config['calibration_cv'])
    
    # 5. Predictions & Risk Stratification (on Test Set)
    print("\nEvaluating on Test Set...")
    y_probs = calibrated_model.predict_proba(X_test)[:, 1]
    y_pred = calibrated_model.predict(X_test)
    
    alert_levels = assign_risk_tiers(y_probs)
    
    # 6. Evaluation & Explainability
    evaluate_model(y_test, y_probs, y_pred)
    
    # Pass the underlying RandomForest for feature importance analysis (calibrated models abstract it)
    analyze_feature_importance(best_rf, X_test, y_test, list(X_test.columns))
    
    # 7. Model Serialization & Export
    os.makedirs(config['output_dir'], exist_ok=True)
    
    model_path = os.path.join(config['output_dir'], 'calibrated_rf_model.joblib')
    print(f"\nSaving model to {model_path}...")
    joblib.dump(calibrated_model, model_path)
    
    geojson_path = os.path.join(config['output_dir'], 'test_predictions.geojson')
    export_geojson(test_df, y_probs, alert_levels, geojson_path)
    
    print("\n=== Pipeline Execution Finished Successfully ===")

if __name__ == "__main__":
    # Configuration dictionary to avoid hardcoded paths
    PIPELINE_CONFIG = {
        'n_samples': 5000,
        'split_date': '2023-09-01', # Reserve recent data (e.g. recent El Nino season) for testing
        'calibration_cv': 3,
        'output_dir': './outputs/'
    }
    main(PIPELINE_CONFIG)
