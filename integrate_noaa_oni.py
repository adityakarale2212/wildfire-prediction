import os
import requests
import pandas as pd
from io import StringIO

NOAA_ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
OUTPUT_MONTHLY_PATH = "data/noaa_oni_monthly.csv"
GROUND_TRUTH_LABELS_PATH = "data/ground_truth_fire_labels.csv"

# Season code to midpoint calendar month mapping
SEASON_TO_MONTH = {
    "DJF": 1,
    "JFM": 2,
    "FMA": 3,
    "MAM": 4,
    "AMJ": 5,
    "MJJ": 6,
    "JJA": 7,
    "JAS": 8,
    "ASO": 9,
    "SON": 10,
    "OND": 11,
    "NDJ": 12
}

def classify_enso_phase(oni):
    """Categorizes the ONI anomaly into standard ENSO phases."""
    if pd.isna(oni):
        return "Unknown"
    if oni >= 2.0:
        return "Very Strong El Niño"
    elif oni >= 1.5:
        return "Strong El Niño"
    elif oni >= 1.0:
        return "Moderate El Niño"
    elif oni >= 0.5:
        return "Weak El Niño"
    elif oni <= -1.5:
        return "Strong La Niña"
    elif oni <= -1.0:
        return "Moderate La Niña"
    elif oni <= -0.5:
        return "Weak La Niña"
    else:
        return "Neutral"

def fetch_and_parse_oni():
    """Downloads and parses NOAA CPC ONI ASCII dataset."""
    print(f"Fetching NOAA ONI series from {NOAA_ONI_URL}...")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    
    try:
        response = requests.get(NOAA_ONI_URL, headers=headers, timeout=15)
        response.raise_for_status()
        raw_text = response.text
    except Exception as e:
        print(f"Warning: Online fetch failed ({e}). Checking local fallback...")
        if os.path.exists("data/oni.ascii.txt"):
            with open("data/oni.ascii.txt", "r") as f:
                raw_text = f.read()
        else:
            raise RuntimeError("Could not retrieve NOAA ONI dataset. Verify internet connection.")

    # Parse whitespace-delimited ASCII table
    df_oni = pd.read_csv(
        StringIO(raw_text), 
        sep=r"\s+", 
        header=0,
        names=["SEAS", "YR", "TOTAL", "ANOM"]
    )

    # Clean and map month
    df_oni["month"] = df_oni["SEAS"].astype(str).str.strip().map(SEASON_TO_MONTH)
    df_oni["year"] = pd.to_numeric(df_oni["YR"], errors="coerce")
    df_oni["oni_index"] = pd.to_numeric(df_oni["ANOM"], errors="coerce")
    df_oni = df_oni.dropna(subset=["month", "year", "oni_index"]).copy()
    df_oni["month"] = df_oni["month"].astype(int)
    df_oni["year"] = df_oni["year"].astype(int)
    df_oni["enso_phase"] = df_oni["oni_index"].apply(classify_enso_phase)

    # Reorder clean columns
    df_clean = df_oni[["year", "month", "SEAS", "oni_index", "enso_phase"]].copy()
    return df_clean

def merge_oni_with_ground_truth(df_oni, ground_truth_path):
    """Merges monthly ONI indices into daily ground truth fire labels."""
    if not os.path.exists(ground_truth_path):
        print(f"⚠️ {ground_truth_path} not found. Skipping merge verification.")
        return

    df_fires = pd.read_csv(ground_truth_path)
    df_fires["date"] = pd.to_datetime(df_fires["date"])
    df_fires["year"] = df_fires["date"].dt.year
    df_fires["month"] = df_fires["date"].dt.month

    # Left join on year and month
    merged = pd.merge(df_fires, df_oni[["year", "month", "oni_index", "enso_phase"]], on=["year", "month"], how="left")
    
    print("\n--- Verification: Fire Occurrence Breakdown by ENSO Phase ---")
    phase_summary = merged["enso_phase"].value_counts().reset_index()
    phase_summary.columns = ["ENSO Phase", "Positive Fire Grid-Dates"]
    print(phase_summary.to_string(index=False))

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    
    # 1. Fetch & Parse ONI
    oni_df = fetch_and_parse_oni()
    oni_df.to_csv(OUTPUT_MONTHLY_PATH, index=False)
    print(f"Saved parsed ONI series to {OUTPUT_MONTHLY_PATH} ({len(oni_df)} months recorded)")
    
    # 2. Merge check with FIRMS ground truth
    merge_oni_with_ground_truth(oni_df, GROUND_TRUTH_LABELS_PATH)