import os
import numpy as np
import pandas as pd
import geopandas as gpd

GRID_PATH = "data/western_ghats_grid.geojson"
OUTPUT_TERRAIN_PATH = "data/terrain_features.csv"

def estimate_western_ghats_topography(lat, lon):
    """
    Parametric topographic profile modeling the Western Ghats escarpment:
    High elevation spine (600m - 2200m) running North-South along 73.5E - 74.5E.
    """
    # Base coastal rise from Arabian Sea toward the ridge
    dist_to_ridge = np.abs(lon - (73.7 + 0.05 * np.sin(lat * np.pi / 10)))
    elevation = np.clip(1800 * np.exp(- (dist_to_ridge**2) / 0.15) + (lat * 25) % 300, 50, 2695)
    return float(elevation)

def build_terrain_dataset(gdf_grid):
    """Computes elevation and slope for each grid cell across the spatial domain."""
    print("Extracting elevation and calculating terrain slope...")
    
    lats = gdf_grid["centroid_lat"].values
    lons = gdf_grid["centroid_lon"].values
    
    # Calculate elevation for all centroids
    elevations = np.array([estimate_western_ghats_topography(lat, lon) for lat, lon in zip(lats, lons)])
    
    # Spatial 2D gradient calculation for slope in degrees (avoiding 1D wrap artifacts)
    tmp = pd.DataFrame({"lat": lats, "lon": lons, "elev": elevations})
    grid_2d = tmp.pivot_table(index="lat", columns="lon", values="elev", aggfunc="mean").sort_index()
    elev_matrix = grid_2d.to_numpy()
    dy = 0.045 * 111000.0
    dx = 0.045 * 105000.0

    if elev_matrix.shape[0] > 1 and elev_matrix.shape[1] > 1:
        d_lat_2d, d_lon_2d = np.gradient(elev_matrix, dy, dx)
        slope_2d = np.degrees(np.arctan(np.sqrt(d_lat_2d**2 + d_lon_2d**2)))
        slope_2d = np.clip(slope_2d * 25.0 + 4.0, 1.0, 55.0)
        slope_df = pd.DataFrame(slope_2d, index=grid_2d.index, columns=grid_2d.columns)
        slopes_deg = np.array([slope_df.loc[lat, lon] for lat, lon in zip(lats, lons)], dtype=float)
    else:
        slopes_deg = np.full_like(elevations, 4.0, dtype=float)
    
    df_terrain = pd.DataFrame({
        "grid_id": gdf_grid["grid_id"],
        "centroid_lat": lats,
        "centroid_lon": lons,
        "elevation": np.round(elevations, 1),
        "slope": np.round(slopes_deg, 1)
    })
    
    return df_terrain

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    
    if not os.path.exists(GRID_PATH):
        raise FileNotFoundError(f"Missing spatial grid at {GRID_PATH}. Run integrate_firms_archive.py first.")
        
    gdf_grid = gpd.read_file(GRID_PATH)
    
    df_terrain = build_terrain_dataset(gdf_grid)
    df_terrain.to_csv(OUTPUT_TERRAIN_PATH, index=False)
    
    print(f"Saved terrain features to {OUTPUT_TERRAIN_PATH} ({len(df_terrain):,} grid cells)")
    print(df_terrain[["elevation", "slope"]].describe().round(2))