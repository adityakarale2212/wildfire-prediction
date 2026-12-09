"""
Data Harmonization and Feature Engineering Pipeline for Wildfire Prediction.
Targeting Western Ghats Region, India.

This module handles:
1. Spatial Grid Generation
2. NASA POWER API Integration for Weather Data
3. Mocking ONI, DEM, and NDVI Data
4. Spatial Joins for FIRMS Fire Points
5. Class Imbalance Handling using SMOTE
"""

import time
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon, Point
from imblearn.over_sampling import SMOTE
from typing import Tuple, Optional
import warnings

# Ignore pyproj warnings from geopandas if any
warnings.filterwarnings('ignore', 'GeoSeries.isna', UserWarning)

def generate_spatial_grid(
    min_lon: float, min_lat: float, max_lon: float, max_lat: float, cell_size: float = 0.045
) -> gpd.GeoDataFrame:
    """
    Generate a spatial grid (bounding boxes) over a specified region.
    
    Args:
        min_lon (float): Minimum longitude.
        min_lat (float): Minimum latitude.
        max_lon (float): Maximum longitude.
        max_lat (float): Maximum latitude.
        cell_size (float): Grid cell size in degrees (0.045 degrees is ~5km).
        
    Returns:
        gpd.GeoDataFrame: GeoDataFrame containing the grid polygons, unique IDs, and centroids.
    """
    lon_bins = np.arange(min_lon, max_lon, cell_size)
    lat_bins = np.arange(min_lat, max_lat, cell_size)
    
    polygons = []
    for lon in lon_bins:
        for lat in lat_bins:
            polygons.append(Polygon([
                (lon, lat),
                (lon + cell_size, lat),
                (lon + cell_size, lat + cell_size),
                (lon, lat + cell_size)
            ]))
            
    grid = gpd.GeoDataFrame({'geometry': polygons}, crs="EPSG:4326")
    grid['grid_id'] = range(len(grid))
    
    # Calculate centroids directly from polygon bounds to avoid geographic CRS warnings
    bounds = grid.geometry.bounds
    grid['centroid_lon'] = (bounds['minx'] + bounds['maxx']) / 2.0
    grid['centroid_lat'] = (bounds['miny'] + bounds['maxy']) / 2.0
    
    return grid

def fetch_nasa_power_data(
    grid_gdf: gpd.GeoDataFrame, start_date: str, end_date: str, 
    rate_limit_delay: float = 0.5, test_limit: Optional[int] = None
) -> pd.DataFrame:
    """
    Fetch daily weather data from NASA POWER API.
    
    Args:
        grid_gdf (gpd.GeoDataFrame): The spatial grid.
        start_date (str): Start date in YYYYMMDD format.
        end_date (str): End date in YYYYMMDD format.
        rate_limit_delay (float): Delay in seconds between API requests.
        test_limit (int, optional): Limit the number of grid cells queried for testing.
        
    Returns:
        pd.DataFrame: DataFrame containing daily weather features per grid cell.
    """
    weather_records = []
    base_url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    
    # Optionally limit iterations for testing to avoid huge API usage
    if test_limit:
        grid_gdf = grid_gdf.head(test_limit)
        
    for _, row in grid_gdf.iterrows():
        grid_id = row['grid_id']
        lon = row['centroid_lon']
        lat = row['centroid_lat']
        
        params = {
            "parameters": "T2M,RH2M,WS2M", # Temperature, Relative Humidity, Wind Speed
            "community": "AG",
            "longitude": round(lon, 4),
            "latitude": round(lat, 4),
            "start": start_date,
            "end": end_date,
            "format": "JSON"
        }
        
        try:
            response = requests.get(base_url, params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
            
            features = data.get("properties", {}).get("parameter", {})
            if not features:
                print(f"Warning: No weather data returned for Grid ID {grid_id}")
                continue
                
            dates = features.get("T2M", {}).keys()
            for d in dates:
                t2m = features.get("T2M", {}).get(d)
                rh2m = features.get("RH2M", {}).get(d)
                ws2m = features.get("WS2M", {}).get(d)
                weather_records.append({
                    "grid_id": grid_id,
                    "date": pd.to_datetime(d, format="%Y%m%d"),
                    "temperature_2m": np.nan if t2m in (-999, -999.0) else t2m,
                    "humidity_2m": np.nan if rh2m in (-999, -999.0) else rh2m,
                    "wind_speed_2m": np.nan if ws2m in (-999, -999.0) else ws2m
                })
                
        except requests.exceptions.RequestException as e:
            print(f"Error fetching data for Grid ID {grid_id}: {e}")
            
        # Obey API rate limits
        time.sleep(rate_limit_delay)
        
    return pd.DataFrame(weather_records)

def mock_oni_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge mock NOAA Oceanic Niño Index (ONI) data.
    
    Args:
        df (pd.DataFrame): Base dataframe containing 'date'.
        
    Returns:
        pd.DataFrame: DataFrame with the mock ONI feature added.
    """
    if df.empty or 'date' not in df.columns:
        return df
    # Extract year and month for joining monthly ONI
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    
    # In reality, you would merge a dataset mapping (Year, Month) -> ONI value.
    # Here, we generate a mock index between -2 (La Niña) and 2 (El Niño).
    df['oni_index'] = np.random.uniform(-2.0, 2.0, size=len(df))
    return df

def mock_terrain_vegetation_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge mock SRTM DEM and MODIS NDVI data based on grid_id.
    
    Args:
        df (pd.DataFrame): Base dataframe containing 'grid_id'.
        
    Returns:
        pd.DataFrame: DataFrame with mock terrain and vegetation features added.
    """
    if df.empty or 'grid_id' not in df.columns:
        return df
    unique_grids = df['grid_id'].unique()
    
    # Mock static terrain/vegetation data per grid cell
    terrain_data = pd.DataFrame({
        'grid_id': unique_grids,
        'elevation_m': np.random.uniform(0, 2695, size=len(unique_grids)), # Western Ghats max ~2695m
        'slope_deg': np.random.uniform(0, 60, size=len(unique_grids)),
        'ndvi': np.random.uniform(0.1, 0.85, size=len(unique_grids))
    })
    
    return df.merge(terrain_data, on='grid_id', how='left')

def map_firms_to_grid(grid_gdf: gpd.GeoDataFrame, firms_df: pd.DataFrame) -> pd.DataFrame:
    """
    Spatial join to map FIRMS fire points to the corresponding grid cell.
    
    Args:
        grid_gdf (gpd.GeoDataFrame): Spatial grid.
        firms_df (pd.DataFrame): FIRMS data with 'latitude', 'longitude', and 'date'.
        
    Returns:
        pd.DataFrame: Grid-date combinations with a binary 'fire_occurrence' target.
    """
    # Convert FIRMS to GeoDataFrame
    geometry = [Point(xy) for xy in zip(firms_df['longitude'], firms_df['latitude'])]
    firms_gdf = gpd.GeoDataFrame(firms_df, geometry=geometry, crs="EPSG:4326")
    firms_gdf['date'] = pd.to_datetime(firms_gdf['date'])
    
    # Perform spatial join to find which grid cell each fire point belongs to
    joined = gpd.sjoin(firms_gdf, grid_gdf, how="inner", predicate="within")
    
    # Aggregate to grid-date level (1 if any fire occurred in the grid on that date)
    fire_events = joined.groupby(['grid_id', 'date']).size().reset_index(name='fire_count')
    fire_events['fire_occurrence'] = 1
    
    return fire_events[['grid_id', 'date', 'fire_occurrence']]

def apply_smote(
    df: pd.DataFrame, target_col: str = 'fire_occurrence'
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTE to handle class imbalance between fire and no-fire samples.
    
    Args:
        df (pd.DataFrame): Cleaned and merged dataset.
        target_col (str): The name of the target variable column.
        
    Returns:
        Tuple[pd.DataFrame, pd.Series]: Resampled feature DataFrame (X) and target Series (y).
    """
    # Drop identifier and date columns before modeling
    drop_cols = [target_col, 'date', 'grid_id', 'year', 'month']
    feature_cols = [c for c in df.columns if c not in drop_cols]
    
    X = df[feature_cols]
    y = df[target_col]
    
    print(f"--- Class Distribution Before SMOTE ---\n{y.value_counts()}")
    
    if y.nunique() < 2 or y.value_counts().min() < 2:
        print("SMOTE skipped: requires at least 2 classes with >= 2 samples each.")
        return X, y

    # If the minority class has very few samples, n_neighbors might need to be adjusted.
    # We'll use the default k_neighbors=5, but wrap in try-except if samples < 6
    try:
        k_neighbors = min(5, int(y.value_counts().min()) - 1)
        smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        print(f"--- Class Distribution After SMOTE ---\n{y_resampled.value_counts()}")
        return X_resampled, y_resampled
    except ValueError as e:
        print(f"SMOTE Error: {e}")
        print("Returning original X and y. You may need more minority samples.")
        return X, y

def main_pipeline(
    min_lon: float = 73.0, min_lat: float = 8.0, 
    max_lon: float = 77.0, max_lat: float = 21.0,
    start_date: str = "20230101", end_date: str = "20230131",
    firms_csv_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Master function to run Phase 1 Data Harmonization.
    """
    print("1. Generating Western Ghats spatial grid...")
    grid_gdf = generate_spatial_grid(min_lon, min_lat, max_lon, max_lat)
    print(f"   Created {len(grid_gdf)} grid cells.")
    
    print(f"2. Fetching NASA POWER weather data from {start_date} to {end_date}...")
    # NOTE: test_limit is applied here to prevent a massive API pull during testing. 
    # Remove test_limit=10 for full production run.
    weather_df = fetch_nasa_power_data(grid_gdf, start_date, end_date, test_limit=10)
    print(f"   Fetched weather data shape: {weather_df.shape}")
    if weather_df.empty:
        print("   Warning: No weather data fetched; returning empty dataset.")
        return weather_df
    
    print("3. Appending mock ONI, Terrain, and Vegetation data...")
    weather_df = mock_oni_data(weather_df)
    features_df = mock_terrain_vegetation_data(weather_df)
    
    print("4. Processing FIRMS geospatial fire data...")
    if firms_csv_path:
        firms_df = pd.read_csv(firms_csv_path)
    else:
        print("   No FIRMS CSV provided. Generating mock fire data.")
        firms_df = pd.DataFrame({
            'latitude': np.random.uniform(min_lat, max_lat, 50),
            'longitude': np.random.uniform(min_lon, max_lon, 50),
            'date': pd.date_range(start=start_date, periods=50).strftime('%Y-%m-%d')
        })
        
    fire_events = map_firms_to_grid(grid_gdf, firms_df)
    
    print("5. Merging Features and Target Variable...")
    final_df = pd.merge(features_df, fire_events, on=['grid_id', 'date'], how='left')
    
    # Fill missing fire occurrences with 0 (No Fire)
    final_df['fire_occurrence'] = final_df['fire_occurrence'].fillna(0).astype(int)
    
    # Drop rows where API might have returned missing values
    final_df.dropna(inplace=True)
    
    print(f"   Final Dataset shape: {final_df.shape}")
    return final_df

if __name__ == "__main__":
    # Execute the pipeline
    final_dataset = main_pipeline()
    
    # Apply SMOTE to the finalized dataset
    X_train_balanced, y_train_balanced = apply_smote(final_dataset)
    
    print("\nPipeline execution complete. Ready for Random Forest modeling!")
