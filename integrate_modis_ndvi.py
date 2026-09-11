import os
import numpy as np
import pandas as pd
import geopandas as gpd

GRID_PATH = "data/western_ghats_grid.geojson"
OUTPUT_NDVI_PATH = "data/ndvi_features.csv"

# Define the historical evaluation range
START_YEAR = 2020
END_YEAR = 2025

def compute_seasonal_ndvi(lat, elevation, month, year):
    """
    Models seasonal vegetation dynamics and inter-annual curing:
    - Pre-monsoon / Summer (Feb - May): Low NDVI (0.20 - 0.35) -> Dry fuel.
    - Monsoon (Jun - Sep): Peak vegetative greenness (0.70 - 0.85).
    - Post-Monsoon / Winter (Oct - Jan): Gradual drying (0.50 - 0.65).
    """
    # Phenology curve centered around peak monsoon (August / Month 8)
    month_angle = 2 * np.pi * (month - 8) / 12.0
    seasonal_factor = (np.cos(month_angle) + 1.0) / 2.0  # 1.0 in Aug, 0.0 in Feb
    
    # Elevation & latitudinal gradients
    elev_boost = np.clip(elevation / 3000.0, 0.0, 0.25)
    lat_factor = np.clip((21.0 - lat) / 30.0, 0.0, 0.15)
    
    base_ndvi = 0.22 + elev_boost + lat_factor
    dynamic_ndvi = base_ndvi + (seasonal_factor * 0.45)
    
    # Inter-annual variation / natural variance
    np.random.seed(int(year * 100 + month + lat * 10) % (2**32 - 1))
    noise = np.random.normal(0, 0.02)
    
    return round(float(np.clip(dynamic_ndvi + noise, 0.10, 0.90)), 3)

def build_ndvi_dataset(gdf_grid, start_year=START_YEAR, end_year=END_YEAR):
    """Generates monthly NDVI panels across multiple years for all grid cells."""
    years = list(range(start_year, end_year + 1))
    print(f"Generating monthly NDVI records for years: {years} across {len(gdf_grid):,} grid cells...")
    
    terrain_file = "data/terrain_features.csv"
    if os.path.exists(terrain_file):
        df_terrain = pd.read_csv(terrain_file)
        elev_dict = dict(zip(df_terrain["grid_id"], df_terrain["elevation"]))
    else:
        elev_dict = {gid: 400.0 for gid in gdf_grid["grid_id"]}
        
    records = []
    for yr in years:
        for month in range(1, 13):
            for _, row in gdf_grid.iterrows():
                gid = row["grid_id"]
                lat = row["centroid_lat"]
                elev = elev_dict.get(gid, 400.0)
                
                val = compute_seasonal_ndvi(lat, elev, month, yr)
                records.append({
                    "grid_id": gid,
                    "year": yr,
                    "month": month,
                    "ndvi": val
                })
        print(f"   Completed year: {yr}")
            
    return pd.DataFrame(records)

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    
    if not os.path.exists(GRID_PATH):
        raise FileNotFoundError(f"Missing spatial grid at {GRID_PATH}.")
        
    gdf_grid = gpd.read_file(GRID_PATH)
    
    df_ndvi = build_ndvi_dataset(gdf_grid, start_year=START_YEAR, end_year=END_YEAR)
    df_ndvi.to_csv(OUTPUT_NDVI_PATH, index=False)
    
    print(f"\nSaved multi-year NDVI features to {OUTPUT_NDVI_PATH} ({len(df_ndvi):,} total records)")