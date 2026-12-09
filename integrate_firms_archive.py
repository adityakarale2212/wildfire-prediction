import os
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box, Point

# Western Ghats Approximate Bounding Coordinates
LAT_MIN, LAT_MAX = 8.0, 21.0
LON_MIN, LON_MAX = 73.0, 77.5
GRID_STEP_DEG = 0.045  # ~5 km resolution in degrees

def build_spatial_grid(lat_min, lat_max, lon_min, lon_max, step):
    """Generates a uniform 5km polygon grid over the Western Ghats."""
    cols = [x for x in np.arange(lon_min, lon_max, step) if x < lon_max - 1e-9]
    rows = [y for y in np.arange(lat_min, lat_max, step) if y < lat_max - 1e-9]
    
    grid_polygons = []
    grid_ids = []
    cell_idx = 0
    
    for x in cols:
        for y in rows:
            grid_polygons.append(box(x, y, x + step, y + step))
            grid_ids.append(f"WG_{cell_idx:05d}")
            cell_idx += 1
            
    gdf_grid = gpd.GeoDataFrame(
        {"grid_id": grid_ids, "geometry": grid_polygons},
        crs="EPSG:4326"
    )
    
    # Compute midpoint directly to avoid CRS degree warnings
    gdf_grid["centroid_lat"] = [round(b.bounds[1] + (step / 2), 4) for b in gdf_grid.geometry]
    gdf_grid["centroid_lon"] = [round(b.bounds[0] + (step / 2), 4) for b in gdf_grid.geometry]
    
    return gdf_grid

def process_firms_archive(raw_csv_path, gdf_grid):
    """Parses FIRMS detections and creates date-grid fire occurrence records."""
    if not os.path.exists(raw_csv_path):
        raise FileNotFoundError(f"Archive file not found at: {raw_csv_path}")
        
    print("Reading raw FIRMS CSV...")
    cols_to_load = ['latitude', 'longitude', 'acq_date', 'confidence']
    df = pd.read_csv(
        raw_csv_path,
        usecols=lambda c: c in cols_to_load or c in ['date', 'confidence'],
        dtype={'confidence': str},
    )
    
    date_col = 'acq_date' if 'acq_date' in df.columns else 'date'
    if date_col not in df.columns:
        raise KeyError("FIRMS CSV must contain an 'acq_date' or 'date' column.")
    df['date'] = pd.to_datetime(df[date_col], errors='coerce').dt.date
    df = df.dropna(subset=['date', 'latitude', 'longitude'])
    
    # 1. Geographic Boundary Filtering
    df = df[
        (df['latitude'] >= LAT_MIN) & (df['latitude'] <= LAT_MAX) &
        (df['longitude'] >= LON_MIN) & (df['longitude'] <= LON_MAX)
    ]
    print(f"Detections within Western Ghats bounding box: {len(df):,}")
    
    # 2. Type-Safe Confidence Filtering (Handles numeric 0-100 & VIIRS strings 'l','n','h')
    if 'confidence' in df.columns:
        numeric_conf = pd.to_numeric(df['confidence'], errors='coerce')
        is_numeric = numeric_conf.notna()
        
        str_conf = df['confidence'].astype(str).str.strip().str.lower()
        is_valid_categorical = str_conf.isin(['n', 'h', 'nominal', 'high'])
        
        # Keep numeric confidence >= 50% OR categorical 'nominal'/'high'
        df = df[(is_numeric & (numeric_conf >= 50)) | (~is_numeric & is_valid_categorical)]
            
    print(f"High-confidence detections retained: {len(df):,}")
    
    if df.empty:
        return pd.DataFrame(columns=['grid_id', 'date', 'fire_occurred'])

    # 3. Spatial Point Conversion & Spatial Join
    points = [Point(xy) for xy in zip(df['longitude'], df['latitude'])]
    gdf_fires = gpd.GeoDataFrame(df[['date']], geometry=points, crs="EPSG:4326")
    
    print("Performing spatial join with 5km grid...")
    joined = gpd.sjoin(
        gdf_fires, 
        gdf_grid[['grid_id', 'geometry']], 
        how='inner', 
        predicate='within'
    )
    
    # 4. Aggregate to unique daily grid activations (Target y = 1)
    fire_events = joined[['grid_id', 'date']].drop_duplicates()
    fire_events['fire_occurred'] = 1
    
    return fire_events

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    
    # Step A: Build & Save Spatial Grid
    grid_geojson_path = "data/western_ghats_grid.geojson"
    print("Step 1: Generating spatial grid...")
    grid = build_spatial_grid(LAT_MIN, LAT_MAX, LON_MIN, LON_MAX, GRID_STEP_DEG)
    grid.to_file(grid_geojson_path, driver="GeoJSON")
    print(f"Spatial grid saved to {grid_geojson_path} ({len(grid)} total cells)")
    
    # Step B: Process FIRMS Archive
    raw_archive_file = "data/firms_india_archive.csv"
    if os.path.exists(raw_archive_file):
        print("Step 2: Processing FIRMS archive records...")
        positive_fire_labels = process_firms_archive(raw_archive_file, grid)
        
        output_csv = "data/ground_truth_fire_labels.csv"
        positive_fire_labels.to_csv(output_csv, index=False)
        print(f"Ground truth target data saved to {output_csv} ({len(positive_fire_labels):,} positive grid-date events)")
    else:
        print(f"\n[Action Required] Place the CSV file at '{raw_archive_file}' and run again.")