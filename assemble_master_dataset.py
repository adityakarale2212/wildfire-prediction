import pandas as pd

def assemble_pipeline():
    print("--- Step 6: Assembling Final Feature Matrix ---")
    
    # 1. Load Daily Weather Table
    print("1/5 Loading weather features...")
    df = pd.read_csv("data/weather_features_daily.csv")
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    
    # 2. Merge Static Topography & Coordinates (Elevation, Slope, Lat, Lon)
    print("2/5 Merging SRTM terrain metrics & grid coordinates...")
    df_terrain = pd.read_csv("data/terrain_features.csv")
    # Explicitly include centroid_lat and centroid_lon
    terrain_cols = ["grid_id", "centroid_lat", "centroid_lon", "elevation", "slope"]
    df = pd.merge(df, df_terrain[[c for c in terrain_cols if c in df_terrain.columns]], on="grid_id", how="left")
    
    # 3. Merge Monthly NOAA ONI
    print("3/5 Merging Oceanic Niño Index...")
    df_oni = pd.read_csv("data/noaa_oni_monthly.csv")
    df = pd.merge(df, df_oni[["year", "month", "oni_index"]], on=["year", "month"], how="left")
    
    # 4. Merge Monthly NDVI
    print("4/5 Merging MODIS vegetation greenness...")
    df_ndvi = pd.read_csv("data/ndvi_features.csv")
    df = pd.merge(df, df_ndvi[["grid_id", "year", "month", "ndvi"]], on=["grid_id", "year", "month"], how="left")
    
    # 5. Merge Ground Truth Active Fire Labels (NASA FIRMS)
    print("5/5 Merging ground truth fire occurrences...")
    df_fires = pd.read_csv("data/ground_truth_fire_labels.csv")
    df_fires["date"] = pd.to_datetime(df_fires["date"])
    
    df = pd.merge(df, df_fires[["grid_id", "date", "fire_occurred"]], on=["grid_id", "date"], how="left")
    df["fire_occurred"] = df["fire_occurred"].fillna(0).astype(int)
    
    # Assign District Cluster IDs based on latitude partitions for Spatial GroupKFold
    lat_bins = [7.0, 11.0, 13.5, 16.0, 18.5, 22.0]
    lat_labels = ["Kerala_South", "Nilgiris_Wayanad", "Goa_Karwar", "Konkan_Pune", "Northern_Ghats"]
    
    if "centroid_lat" in df.columns:
        df["district_id"] = pd.cut(df["centroid_lat"], bins=lat_bins, labels=lat_labels)
    else:
        df["district_id"] = "Western_Ghats_Central"
        
    df["district_id"] = df["district_id"].astype("object").fillna("Western_Ghats_Central").astype(str)
    
    # Drop records missing core features
    df = df.dropna(subset=["temperature", "humidity", "wind_speed", "oni_index", "ndvi", "elevation", "slope"])
    
    output_path = "data/master_training_dataset.csv"
    df.to_csv(output_path, index=False)
    
    fire_count = int(df["fire_occurred"].sum())
    total_count = len(df)
    fire_rate = (fire_count / total_count) if total_count > 0 else 0.0
    print(f"\n Master training dataset successfully compiled: {output_path}")
    print(f"   Total Observations: {total_count:,}")
    print(f"   Positive Fire Ignitions (y=1): {fire_count:,} ({fire_rate:.2%})")
    print(f"   Non-Fire Days (y=0): {total_count - fire_count:,}")

if __name__ == "__main__":
    assemble_pipeline()