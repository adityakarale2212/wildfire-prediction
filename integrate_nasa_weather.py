import os
import time
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial import cKDTree

# Grid GeoJSON path
GRID_PATH = "data/western_ghats_grid.geojson"
OUTPUT_WEATHER_PATH = "data/weather_features_daily.csv"

# Sampling resolution for weather nodes (0.5 degree step creates ~250 representative regional nodes)
SAMPLE_STEP_DEG = 0.5

# NASA POWER API Configuration
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

def get_sampled_weather_nodes(gdf_grid, step=SAMPLE_STEP_DEG):
    """Sub-samples representative coordinate nodes across the Western Ghats bounding area."""
    lats = gdf_grid["centroid_lat"].values
    lons = gdf_grid["centroid_lon"].values
    
    lat_min, lat_max = np.min(lats), np.max(lats)
    lon_min, lon_max = np.min(lons), np.max(lons)
    
    sample_lats = np.arange(lat_min, lat_max + step, step)
    sample_lons = np.arange(lon_min, lon_max + step, step)
    
    nodes = []
    for lat in sample_lats:
        for lon in sample_lons:
            nodes.append((round(float(lat), 2), round(float(lon), 2)))
            
    print(f"Generated {len(nodes)} regional weather sampling nodes.")
    return nodes

def fetch_nasa_point_weather(lat, lon, start_date="20200101", end_date="20251231"):
    """Fetches daily T2M, RH2M, WS10M, and PRECTOTCORR from NASA POWER API for a coordinate point."""
    params = {
        "parameters": "T2M,RH2M,WS10M,PRECTOTCORR",
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": start_date,
        "end": end_date,
        "format": "JSON"
    }
    
    try:
        res = requests.get(NASA_POWER_URL, params=params, timeout=15)
        res.raise_for_status()
        data = res.json()
        
        records = data['properties']['parameter']
        df_temp = pd.DataFrame(records['T2M'].items(), columns=['YYYYMMDD', 'temperature'])
        df_rh = pd.DataFrame(records['RH2M'].items(), columns=['YYYYMMDD', 'humidity'])
        df_ws = pd.DataFrame(records['WS10M'].items(), columns=['YYYYMMDD', 'wind_speed'])
        df_prec = pd.DataFrame(records['PRECTOTCORR'].items(), columns=['YYYYMMDD', 'precipitation'])
        
        df_merged = df_temp.merge(df_rh, on='YYYYMMDD') \
                           .merge(df_ws, on='YYYYMMDD') \
                           .merge(df_prec, on='YYYYMMDD')
                           
        for col in ['temperature', 'humidity', 'wind_speed', 'precipitation']:
            df_merged[col] = pd.to_numeric(df_merged[col], errors='coerce').replace([-999, -999.0], np.nan)
        df_merged['node_lat'] = lat
        df_merged['node_lon'] = lon
        df_merged['date'] = pd.to_datetime(df_merged['YYYYMMDD'], format='%Y%m%d').dt.date
        return df_merged.drop(columns=['YYYYMMDD'])
    
    except Exception as e:
        print(f"Failed node fetch ({lat}, {lon}): {e}")
        return None

def map_weather_to_grid(gdf_grid, df_weather_nodes):
    """Uses Spatial cKDTree nearest-neighbor lookup to map weather records onto all 5km grid cells."""
    print(f"Mapping node weather records to {len(gdf_grid):,} grid cells using cKDTree...")
    
    # Extract unique node coordinates
    unique_nodes = df_weather_nodes[['node_lat', 'node_lon']].drop_duplicates().values
    node_tree = cKDTree(unique_nodes)
    
    # Grid centroids
    grid_coords = gdf_grid[['centroid_lat', 'centroid_lon']].values
    
    # Nearest node index for each grid cell
    _, nearest_indices = node_tree.query(grid_coords)
    
    grid_mapping = pd.DataFrame({
        'grid_id': gdf_grid['grid_id'],
        'node_lat': unique_nodes[nearest_indices, 0],
        'node_lon': unique_nodes[nearest_indices, 1]
    })
    
    # Join daily node weather to grid cell IDs
    df_grid_weather = pd.merge(grid_mapping, df_weather_nodes, on=['node_lat', 'node_lon'], how='left')
    return df_grid_weather.drop(columns=['node_lat', 'node_lon'])

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    
    if not os.path.exists(GRID_PATH):
        raise FileNotFoundError(f"Missing spatial grid at {GRID_PATH}. Run integrate_firms_archive.py first.")
        
    gdf_grid = gpd.read_file(GRID_PATH)
    
    # 1. Generate sampling nodes
    nodes = get_sampled_weather_nodes(gdf_grid, step=0.5)
    
    # 2. Fetch daily weather for all nodes (Targeting 2023 El Niño period)
    print("Fetching daily meteorological data from NASA POWER API...")
    node_dfs = []
    for idx, (lat, lon) in enumerate(nodes):
        df_node = fetch_nasa_point_weather(lat, lon, start_date="20230101", end_date="20231231")
        if df_node is not None:
            node_dfs.append(df_node)
        
        if (idx + 1) % 10 == 0 or (idx + 1) == len(nodes):
            print(f"   Progress: {idx + 1}/{len(nodes)} nodes processed.")
        time.sleep(0.1)  # Rate limiting courtesy pause
        
    if node_dfs:
        df_all_nodes = pd.concat(node_dfs, ignore_index=True)
        
        # 3. Spatial Nearest Neighbor Mapping
        df_final_weather = map_weather_to_grid(gdf_grid, df_all_nodes)
        df_final_weather.to_csv(OUTPUT_WEATHER_PATH, index=False)
        print(f"Saved daily weather feature table to {OUTPUT_WEATHER_PATH} ({len(df_final_weather):,} rows)")
    else:
        print("Error: Failed to retrieve weather data.")
