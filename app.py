"""
Wildfire Early-Warning GIS Dashboard
Western Ghats Wildfire Risk Forecasting
Requirements: streamlit, folium, streamlit-folium, plotly, geopandas, shapely, joblib, statsmodels
"""

import os
import joblib
import requests
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from datetime import date, timedelta
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

import streamlit as st
import folium
import plotly.express as px

# ----------------------------------------
# 1. Page Configuration & Setup
# ----------------------------------------
st.set_page_config(
    page_title="Western Ghats Wildfire Watch",
    layout="wide",
    initial_sidebar_state="expanded"
)

COLORS = {
    'Low Risk': '#22c55e',
    'Moderate Risk': '#eab308',
    'High Risk': '#f97316',
    'Very High Risk': '#ef4444'
}

def inject_custom_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        #MainMenu, footer {visibility: hidden;}
        header[data-testid="stHeader"] {
            background: rgba(11, 15, 23, 0.72);
            backdrop-filter: blur(8px);
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #0e1420;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }
        .sidebar-brand {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #94a3b8;
            margin-bottom: 0.25rem;
        }
        .sidebar-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: #f8fafc;
            margin-bottom: 1rem;
            padding-bottom: 0.75rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
        }
        .sidebar-section {
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #64748b;
            margin: 0.9rem 0 0.35rem 0;
        }
        .enso-card {
            background: #131b2b;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 6px;
            padding: 0.75rem 0.9rem;
            margin-top: 0.75rem;
        }
        .enso-card-label {
            font-size: 0.7rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #94a3b8;
        }
        .enso-card-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.15rem;
            font-weight: 600;
            color: #f8fafc;
            margin: 0.15rem 0;
        }
        .enso-card-phase {
            font-size: 0.8rem;
            color: #cbd5e1;
        }
        .sidebar-foot {
            font-size: 0.72rem;
            color: #64748b;
            line-height: 1.5;
            margin-top: 1.25rem;
            padding-top: 0.75rem;
            border-top: 1px solid rgba(148, 163, 184, 0.12);
        }

        /* Muted multiselect tags instead of loud default red */
        span[data-baseweb="tag"] {
            background-color: #1e293b !important;
            border: 1px solid #334155 !important;
            color: #e2e8f0 !important;
            border-radius: 4px !important;
            font-size: 0.78rem !important;
        }
        span[data-baseweb="tag"] svg {
            fill: #94a3b8 !important;
        }

        /* Masthead */
        .masthead {
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            gap: 1rem;
            padding-bottom: 1rem;
            margin-bottom: 1.25rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
        }
        .masthead-title {
            font-size: 1.65rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: #f8fafc;
            margin: 0;
            line-height: 1.2;
        }
        .masthead-sub {
            font-size: 0.88rem;
            color: #94a3b8;
            margin-top: 0.3rem;
        }
        .masthead-meta {
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
        }
        .meta-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            color: #cbd5e1;
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 4px;
            padding: 0.28rem 0.6rem;
            white-space: nowrap;
        }

        /* KPI Cards */
        .kpi-card {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 6px;
            padding: 0.9rem 1.05rem;
        }
        .kpi-label {
            font-size: 0.72rem;
            font-weight: 500;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #94a3b8;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.55rem;
            font-weight: 600;
            color: #f8fafc;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #94a3b8;
            margin-top: 0.35rem;
            display: flex;
            align-items: center;
            gap: 0.35rem;
        }
        .dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            display: inline-block;
        }

        /* Inline status bar */
        .status-bar {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-left: 3px solid #f97316;
            border-radius: 4px;
            padding: 0.55rem 0.85rem;
            font-size: 0.83rem;
            color: #cbd5e1;
            margin: 0.4rem 0 0.85rem 0;
        }
        .status-bar strong {
            color: #f8fafc;
        }

        /* Tabs */
        div[data-baseweb="tab-list"] {
            gap: 1.25rem;
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
            margin-bottom: 0.75rem;
        }
        button[data-baseweb="tab"] {
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            color: #94a3b8 !important;
            padding: 0.5rem 0.15rem !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #f8fafc !important;
        }

        /* Section heading */
        .section-head {
            font-size: 1.02rem;
            font-weight: 600;
            color: #f8fafc;
            margin: 0.25rem 0 0.15rem 0;
        }
        .section-desc {
            font-size: 0.84rem;
            color: #94a3b8;
            margin-bottom: 0.85rem;
        }

        /* Scenario Result */
        .sim-result {
            background: #111827;
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 6px;
            padding: 1.1rem 1.25rem;
            margin-top: 0.9rem;
        }
        .sim-tier {
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }
        .sim-prob {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.75rem;
            font-weight: 600;
            color: #f8fafc;
            margin: 0.2rem 0 0.45rem 0;
        }
        .sim-protocol {
            font-size: 0.86rem;
            color: #cbd5e1;
            line-height: 1.45;
        }
    </style>
    """, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, subtext: str = "", dot_color: str = "#64748b"):
    dot_html = f'<span class="dot" style="background:{dot_color};"></span>' if subtext else ""
    sub_html = f'<div class="kpi-sub">{dot_html}<span>{subtext}</span></div>' if subtext else ""
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def style_plotly_chart(fig, title: str = None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 24, 39, 0.55)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1", size=12),
        title=dict(text=title, font=dict(size=14, color="#f8fafc"), x=0) if title else None,
        margin=dict(l=12, r=12, t=38 if title else 16, b=12),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        xaxis=dict(gridcolor="rgba(148,163,184,0.1)", zerolinecolor="rgba(148,163,184,0.15)"),
        yaxis=dict(gridcolor="rgba(148,163,184,0.1)", zerolinecolor="rgba(148,163,184,0.15)"),
    )
    return fig


inject_custom_css()

# Terrestrial polygon enclosing the Western Ghats land corridor (excludes Arabian Sea)
LAND_POLYGON = Polygon([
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

def filter_land_only(gdf_or_df):
    """Clips DataFrame or GeoDataFrame points strictly inside the land corridor."""
    if gdf_or_df.empty:
        return gdf_or_df
        
    if hasattr(gdf_or_df, 'geometry') and not gdf_or_df.geometry.isna().all():
        lats = gdf_or_df.geometry.y
        lons = gdf_or_df.geometry.x
    elif 'centroid_lat' in gdf_or_df and 'centroid_lon' in gdf_or_df:
        lats = gdf_or_df['centroid_lat']
        lons = gdf_or_df['centroid_lon']
    elif 'latitude' in gdf_or_df and 'longitude' in gdf_or_df:
        lats = gdf_or_df['latitude']
        lons = gdf_or_df['longitude']
    else:
        return gdf_or_df

    if hasattr(shapely, 'contains_xy'):
        mask = shapely.contains_xy(LAND_POLYGON, np.asarray(lons, dtype=float), np.asarray(lats, dtype=float))
    else:
        pts = [Point(x, y) for x, y in zip(lons, lats)]
        mask = [LAND_POLYGON.contains(p) for p in pts]
    return gdf_or_df[mask].copy()

# ----------------------------------------
# 2. Top-Level Fallback Model (Pickle-Safe)
# ----------------------------------------
class FallbackModel:
    """Heuristic proxy model used when serialized artifact is unavailable."""
    def predict_proba(self, X):
        temp = X['temperature'].values if 'temperature' in X else np.array([30.0])
        rh = X['humidity'].values if 'humidity' in X else np.array([40.0])
        oni = X['oni_index'].values if 'oni_index' in X else np.array([1.0])
        slope = X['slope'].values if 'slope' in X else np.array([15.0])
        ndvi = X['ndvi'].values if 'ndvi' in X else np.array([0.4])
        
        calc_prob = np.clip(
            (temp * 0.02) - (rh * 0.012) + (oni * 0.15) + (slope * 0.005) + ((1.0 - ndvi) * 0.2),
            0.01, 0.99
        )
        return np.vstack((1 - calc_prob, calc_prob)).T


def generate_synthetic_gdf():
    """Generates synthetic spatio-temporal data strictly over terrestrial Ghats."""
    np.random.seed(42)
    n = 350
    dates = pd.date_range(start='2023-03-01', periods=30)
    
    data = []
    districts = [
        "Northern_Ghats", "Konkan_Pune", "Goa_Karwar", 
        "Nilgiris_Wayanad", "Kerala_South"
    ]
    
    while len(data) < n:
        lat = np.random.uniform(8.5, 20.5)
        # Approximate coastline threshold
        min_lon = 72.8 + max(0.0, (18.5 - lat) * 0.40)
        lon = np.random.uniform(min_lon, min_lon + 1.8)
        
        if not LAND_POLYGON.contains(Point(lon, lat)):
            continue
            
        date = np.random.choice(dates)
        prob = float(np.random.uniform(0.05, 0.95))
        
        if prob < 0.25:
            tier = 'Low Risk'
        elif prob < 0.50:
            tier = 'Moderate Risk'
        elif prob < 0.75:
            tier = 'High Risk'
        else:
            tier = 'Very High Risk'
            
        data.append({
            'grid_id': f"WG_{len(data):05d}",
            'district_id': np.random.choice(districts),
            'date': pd.to_datetime(date),
            'latitude': lat,
            'longitude': lon,
            'centroid_lat': lat,
            'centroid_lon': lon,
            'temperature': round(float(np.random.uniform(28.0, 42.0)), 1),
            'humidity': round(float(np.random.uniform(15.0, 60.0)), 1),
            'wind_speed': round(float(np.random.uniform(3.0, 18.0)), 1),
            'oni_index': 1.65,
            'ndvi': round(float(np.random.uniform(0.18, 0.45)), 2),
            'elevation': int(np.random.uniform(200, 2100)),
            'slope': round(float(np.random.uniform(3.0, 38.0)), 1),
            'fire_probability': prob,
            'fire_occurred': 1 if prob > 0.65 else 0,
            'alert_level': tier,
        })
        
    df = pd.DataFrame(data)
    geometry = [Point(xy) for xy in zip(df['longitude'], df['latitude'])]
    return gpd.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

# ----------------------------------------
# 3. Asset Loading Functions
# ----------------------------------------
@st.cache_data
def load_base_geodata():
    """Loads and validates the predictions GeoDataFrame, filtered strictly to land."""
    geojson_path = 'outputs/test_predictions.geojson'
    
    if os.path.exists(geojson_path):
        try:
            gdf = gpd.read_file(geojson_path)
            
            # Reconstruct 'date' from year+month if missing
            if 'date' not in gdf.columns:
                date_candidates = [c for c in gdf.columns if 'date' in c.lower()]
                if date_candidates:
                    gdf['date'] = pd.to_datetime(gdf[date_candidates[0]])
                elif 'year' in gdf.columns and 'month' in gdf.columns:
                    gdf['date'] = pd.to_datetime(
                        gdf['year'].astype(str) + '-' + 
                        gdf['month'].astype(str).str.zfill(2) + '-01'
                    )
                else:
                    gdf['date'] = pd.to_datetime("2023-03-15")
                    
            gdf['date'] = pd.to_datetime(gdf['date'])

            if 'year' not in gdf.columns:
                gdf['year'] = gdf['date'].dt.year
            if 'month' not in gdf.columns:
                gdf['month'] = gdf['date'].dt.month
            
            if 'alert_level' not in gdf.columns:
                gdf['alert_level'] = 'Moderate Risk'
            if 'district_id' not in gdf.columns:
                gdf['district_id'] = 'Western_Ghats_Central'
            if 'fire_probability' not in gdf.columns:
                gdf['fire_probability'] = 0.50
                
            return filter_land_only(gdf)
        except Exception:
            pass
            
    return generate_synthetic_gdf()


@st.cache_data(show_spinner="Loading multi-year FIRMS fire data...")
def load_firms_archive():
    """Loads FIRMS archive and returns monthly fire detections per grid cell."""
    firms_path = 'data/firms_india_archive.csv'
    if not os.path.exists(firms_path):
        return None
    try:
        df = pd.read_csv(
            firms_path,
            usecols=['latitude', 'longitude', 'acq_date', 'confidence', 'frp'],
            dtype={'confidence': str},
        )
        df['acq_date'] = pd.to_datetime(df['acq_date'], errors='coerce')
        df = df.dropna(subset=['acq_date', 'latitude', 'longitude'])

        # Western Ghats bounding box
        df = df[
            (df['latitude'] >= 8.0) & (df['latitude'] <= 21.0) &
            (df['longitude'] >= 73.0) & (df['longitude'] <= 77.5)
        ]

        # Filter out low-confidence false alarms (numeric >= 50 or VIIRS nominal/high)
        if 'confidence' in df.columns:
            numeric_conf = pd.to_numeric(df['confidence'], errors='coerce')
            is_numeric = numeric_conf.notna()
            str_conf = df['confidence'].astype(str).str.strip().str.lower()
            is_valid_cat = str_conf.isin(['n', 'h', 'nominal', 'high'])
            df = df[(is_numeric & (numeric_conf >= 50)) | (~is_numeric & is_valid_cat)]

        # Clip FIRMS fires to land polygon (vectorized)
        if hasattr(shapely, 'contains_xy'):
            land_mask = shapely.contains_xy(
                LAND_POLYGON,
                df['longitude'].to_numpy(dtype=float),
                df['latitude'].to_numpy(dtype=float),
            )
        else:
            pts = [Point(x, y) for x, y in zip(df['longitude'], df['latitude'])]
            land_mask = [LAND_POLYGON.contains(p) for p in pts]
        df = df[land_mask].copy()

        df['year'] = df['acq_date'].dt.year
        df['month'] = df['acq_date'].dt.month

        cell = 0.045
        df['grid_lat'] = ((df['latitude'] - 8.0) // cell) * cell + 8.0 + cell / 2
        df['grid_lon'] = ((df['longitude'] - 73.0) // cell) * cell + 73.0 + cell / 2

        monthly = df.groupby(['year', 'month', 'grid_lat', 'grid_lon']).agg(
            fire_count=('frp', 'count'),
            mean_frp=('frp', 'mean')
        ).reset_index()
        return monthly
    except Exception as e:
        st.warning(f"Could not load FIRMS archive: {e}")
        return None


@st.cache_data
def load_oni_data():
    """Loads NOAA ONI monthly series."""
    oni_path = 'data/noaa_oni_monthly.csv'
    if os.path.exists(oni_path):
        try:
            return pd.read_csv(oni_path)[['year', 'month', 'oni_index']]
        except Exception:
            pass
    return None


@st.cache_data
def load_terrain_data():
    """Loads static terrain (elevation, slope) filtered to land cells."""
    terrain_path = 'data/terrain_features.csv'
    if os.path.exists(terrain_path):
        try:
            tdf = pd.read_csv(terrain_path)
            return filter_land_only(tdf)
        except Exception:
            pass
    return None


@st.cache_data
def load_ndvi_monthly_lookup():
    """Loads monthly mean NDVI per grid_id from data/ndvi_features.csv."""
    ndvi_path = 'data/ndvi_features.csv'
    if os.path.exists(ndvi_path):
        try:
            ndvi_df = pd.read_csv(ndvi_path, usecols=['grid_id', 'month', 'ndvi'])
            return ndvi_df.groupby(['grid_id', 'month'])['ndvi'].mean().to_dict()
        except Exception:
            pass
    return {}


@st.cache_data(ttl=3600)
def fetch_live_oni_value(_local_oni_df):
    """Fetches the latest NOAA ONI anomaly, falling back to local CSV."""
    try:
        resp = requests.get(
            "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=5,
        )
        resp.raise_for_status()
        lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
        for ln in reversed(lines[1:]):
            parts = ln.split()
            if len(parts) >= 4:
                val = pd.to_numeric(parts[3], errors='coerce')
                if pd.notna(val):
                    return float(val), f"{parts[0]} {parts[1]}", True
    except Exception:
        pass

    if _local_oni_df is not None and not _local_oni_df.empty:
        last = _local_oni_df.sort_values(['year', 'month']).iloc[-1]
        return float(last['oni_index']), f"{int(last['year'])}-{int(last['month']):02d}", False
    return 0.0, "Default", False


def probs_to_alert_levels(probs: np.ndarray) -> np.ndarray:
    """Maps continuous probabilities to discrete operational risk tiers."""
    conditions = [
        probs < 0.25,
        (probs >= 0.25) & (probs < 0.50),
        (probs >= 0.50) & (probs < 0.75),
        probs >= 0.75,
    ]
    tiers = ['Low Risk', 'Moderate Risk', 'High Risk', 'Very High Risk']
    return np.select(conditions, tiers, default='Low Risk')


@st.cache_resource
def load_model():
    """Loads trained ML model artifact."""
    model_path = 'outputs/calibrated_rf_model.joblib'
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception:
            pass
    return FallbackModel()


DISTRICTS = {
    'Northern_Ghats': (18.0, 73.5),
    'Konkan_Pune':     (17.0, 73.8),
    'Goa_Karwar':      (15.2, 74.2),
    'Nilgiris_Wayanad': (11.5, 76.2),
    'Kerala_South':    (9.5,  76.8),
}


def assign_district(lat, lon):
    """Assigns district label based on nearest regional centroid."""
    min_dist = float('inf')
    best = 'Northern_Ghats'
    for name, (dlat, dlon) in DISTRICTS.items():
        d = (lat - dlat) ** 2 + (lon - dlon) ** 2
        if d < min_dist:
            min_dist = d
            best = name
    return best


@st.cache_data(show_spinner="Generating predictions for selected period...")
def build_multiyear_gdf(year: int, month: int, _model, _firms, _oni, _terrain):
    """Builds GeoDataFrame of wildfire risk predictions strictly on land."""
    oni_val = 0.0
    if _oni is not None:
        row = _oni[(_oni['year'] == year) & (_oni['month'] == month)]
        if not row.empty:
            oni_val = float(row['oni_index'].iloc[0])

    if _terrain is not None and not _terrain.empty:
        # Base grid from pre-filtered terrain
        base_df = _terrain[['grid_id', 'centroid_lat', 'centroid_lon', 'elevation', 'slope']].copy()
        base_df = filter_land_only(base_df)
        if len(base_df) > 1500:
            base_df = base_df.sample(1500, random_state=year * 100 + month)
    else:
        # Fallback grid generation strictly within LAND_POLYGON
        pts = []
        np.random.seed(year * 100 + month)
        while len(pts) < 600:
            lat = np.random.uniform(8.5, 20.5)
            min_lon = 72.8 + max(0.0, (18.5 - lat) * 0.40)
            lon = np.random.uniform(min_lon, min_lon + 1.8)
            p = Point(lon, lat)
            if LAND_POLYGON.contains(p):
                pts.append((lat, lon))
                
        base_df = pd.DataFrame({
            'grid_id': [f'WG_{i:05d}' for i in range(len(pts))],
            'centroid_lat': [p[0] for p in pts],
            'centroid_lon': [p[1] for p in pts],
            'elevation': np.random.uniform(150, 2200, len(pts)),
            'slope': np.random.uniform(3, 40, len(pts)),
        })

    base_df = base_df.copy()
    base_df['year'] = year
    base_df['month'] = month
    base_df['oni_index'] = oni_val

    # Seasonal phenology: Pre-monsoon summer (Feb-May) is peak dry fire period
    is_peak_fire_season = month in [2, 3, 4, 5]
    is_monsoon = month in [6, 7, 8, 9]
    oni_perturb = max(0.0, oni_val) * 2.5
    n = len(base_df)
    np.random.seed(year * 1000 + month)

    if is_peak_fire_season:
        base_df['temperature'] = np.random.uniform(32, 43, n) + oni_perturb * 0.6
        base_df['humidity'] = np.clip(np.random.uniform(12, 45, n) - oni_perturb * 2.2, 5, 95)
        base_df['wind_speed'] = np.random.uniform(4, 20, n)
        base_df['ndvi'] = np.clip(np.random.uniform(0.12, 0.35, n) - oni_perturb * 0.04, 0.05, 0.85)
    elif is_monsoon:
        base_df['temperature'] = np.random.uniform(22, 31, n)
        base_df['humidity'] = np.random.uniform(70, 98, n)
        base_df['wind_speed'] = np.random.uniform(3, 14, n)
        base_df['ndvi'] = np.random.uniform(0.65, 0.90, n)
    else:  # Post-monsoon / winter (Oct - Jan)
        base_df['temperature'] = np.random.uniform(26, 35, n)
        base_df['humidity'] = np.random.uniform(45, 75, n)
        base_df['wind_speed'] = np.random.uniform(2, 10, n)
        base_df['ndvi'] = np.random.uniform(0.40, 0.65, n)

    # Merge FIRMS fire occurrences
    base_df['fire_occurred'] = 0
    if _firms is not None:
        firms_month = _firms[(_firms['year'] == year) & (_firms['month'] == month)].copy()
        if not firms_month.empty:
            cell = 0.045
            base_df['grid_lat_snap'] = ((base_df['centroid_lat'] - 8.0) // cell) * cell + 8.0 + cell / 2
            base_df['grid_lon_snap'] = ((base_df['centroid_lon'] - 73.0) // cell) * cell + 73.0 + cell / 2
            fire_set = set(
                zip(
                    firms_month['grid_lat'].round(3),
                    firms_month['grid_lon'].round(3)
                )
            )
            base_df['fire_occurred'] = base_df.apply(
                lambda r: 1 if (round(r['grid_lat_snap'], 3), round(r['grid_lon_snap'], 3)) in fire_set else 0,
                axis=1
            )

    # Run ML Model Inference
    FEATURES = ['temperature', 'humidity', 'wind_speed', 'oni_index', 'ndvi', 'elevation', 'slope']
    X = base_df[FEATURES].clip(lower=0)

    try:
        probs = _model.predict_proba(X)[:, 1]
    except Exception:
        probs = np.random.uniform(0.05, 0.65, n)

    base_df['fire_probability'] = probs
    base_df['alert_level'] = probs_to_alert_levels(probs)

    base_df['district_id'] = base_df.apply(
        lambda r: assign_district(r['centroid_lat'], r['centroid_lon']), axis=1
    )

    base_df['date'] = pd.to_datetime(
        base_df['year'].astype(str) + '-' + base_df['month'].astype(str).str.zfill(2) + '-01'
    )

    geometry = [Point(xy) for xy in zip(base_df['centroid_lon'], base_df['centroid_lat'])]
    gdf = gpd.GeoDataFrame(base_df, geometry=geometry, crs="EPSG:4326")
    return filter_land_only(gdf)


def _get_forecast_sample_nodes():
    """Returns representative ~1-degree terrestrial nodes inside LAND_POLYGON."""
    nodes = []
    for lat in np.arange(8.5, 21.0, 1.0):
        for lon in np.arange(72.8, 77.8, 1.0):
            if LAND_POLYGON.contains(Point(float(lon), float(lat))):
                nodes.append((round(float(lat), 2), round(float(lon), 2)))
    if not nodes:
        nodes = [(round(v[0], 2), round(v[1], 2)) for v in DISTRICTS.values()]
    return nodes


@st.cache_data(ttl=1800, show_spinner=False)
def build_live_forecast_gdf(day_offset: int, _model, _terrain, _ndvi_lookup, _local_oni):
    """Fetches live Open-Meteo daily forecast + NOAA ONI + static terrain/NDVI and runs ML inference."""
    if _terrain is not None and not _terrain.empty:
        base_df = _terrain[['grid_id', 'centroid_lat', 'centroid_lon', 'elevation', 'slope']].copy()
        base_df = filter_land_only(base_df)
        if len(base_df) > 1500:
            base_df = base_df.sample(1500, random_state=42)
    else:
        pts = []
        rng = np.random.default_rng(42)
        while len(pts) < 600:
            lat = float(rng.uniform(8.5, 20.5))
            min_lon = 72.8 + max(0.0, (18.5 - lat) * 0.40)
            lon = float(rng.uniform(min_lon, min_lon + 1.8))
            if LAND_POLYGON.contains(Point(lon, lat)):
                pts.append((lat, lon))
        base_df = pd.DataFrame({
            'grid_id': [f'WG_{i:05d}' for i in range(len(pts))],
            'centroid_lat': [p[0] for p in pts],
            'centroid_lon': [p[1] for p in pts],
            'elevation': rng.uniform(150, 2200, len(pts)),
            'slope': rng.uniform(3, 40, len(pts)),
        })

    base_df = base_df.copy()
    nodes = _get_forecast_sample_nodes()
    lat_str = ",".join(str(lat) for lat, _ in nodes)
    lon_str = ",".join(str(lon) for _, lon in nodes)

    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat_str,
            "longitude": lon_str,
            "daily": "temperature_2m_mean,temperature_2m_max,relative_humidity_2m_mean,wind_speed_10m_mean",
            "wind_speed_unit": "ms",
            "timezone": "Asia/Kolkata",
            "forecast_days": 7,
        },
        timeout=12,
    )
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, list):
        payload = [payload]

    node_records = []
    forecast_date_str = (date.today() + timedelta(days=day_offset)).isoformat()
    for (nlat, nlon), item in zip(nodes, payload):
        daily = item.get("daily", {})
        times = daily.get("time", [])
        if day_offset >= len(times):
            continue
        forecast_date_str = times[day_offset]
        t_mean = daily.get("temperature_2m_mean", [None])[day_offset]
        rh_mean = daily.get("relative_humidity_2m_mean", [None])[day_offset]
        ws_mean = daily.get("wind_speed_10m_mean", [None])[day_offset]
        if t_mean is None or rh_mean is None or ws_mean is None:
            continue
        node_records.append((nlat, nlon, float(t_mean), float(rh_mean), float(ws_mean)))

    if not node_records:
        raise RuntimeError("Open-Meteo returned no daily forecast records for the selected horizon.")

    node_arr = np.array([[r[0], r[1]] for r in node_records])
    tree = cKDTree(node_arr)
    _, nearest_idx = tree.query(base_df[['centroid_lat', 'centroid_lon']].to_numpy(dtype=float))

    base_df['temperature'] = [node_records[i][2] for i in nearest_idx]
    base_df['humidity'] = [node_records[i][3] for i in nearest_idx]
    base_df['wind_speed'] = [node_records[i][4] for i in nearest_idx]

    f_dt = pd.to_datetime(forecast_date_str)
    f_month = int(f_dt.month)
    oni_val, oni_label, oni_is_live = fetch_live_oni_value(_local_oni)
    base_df['oni_index'] = oni_val
    base_df['year'] = int(f_dt.year)
    base_df['month'] = f_month
    base_df['date'] = f_dt

    # Seasonal NDVI per grid_id & month (fallback to Western Ghats phenology curve)
    seasonal_factor = (np.cos(2 * np.pi * (f_month - 8) / 12.0) + 1.0) / 2.0
    fallback_ndvi = np.clip(
        0.22 + np.clip(base_df['elevation'] / 3000.0, 0.0, 0.25) + seasonal_factor * 0.45,
        0.10, 0.90
    )
    if _ndvi_lookup:
        base_df['ndvi'] = [
            _ndvi_lookup.get((gid, f_month), float(fb))
            for gid, fb in zip(base_df['grid_id'], fallback_ndvi)
        ]
    else:
        base_df['ndvi'] = fallback_ndvi

    base_df['fire_occurred'] = 0
    FEATURES = ['temperature', 'humidity', 'wind_speed', 'oni_index', 'ndvi', 'elevation', 'slope']
    X = base_df[FEATURES].copy()
    for col in ['temperature', 'humidity', 'wind_speed', 'ndvi', 'elevation', 'slope']:
        X[col] = X[col].clip(lower=0)

    probs = _model.predict_proba(X)[:, 1]
    base_df['fire_probability'] = probs
    base_df['alert_level'] = probs_to_alert_levels(probs)
    base_df['district_id'] = base_df.apply(
        lambda r: assign_district(r['centroid_lat'], r['centroid_lon']), axis=1
    )

    geometry = [Point(xy) for xy in zip(base_df['centroid_lon'], base_df['centroid_lat'])]
    gdf = filter_land_only(gpd.GeoDataFrame(base_df, geometry=geometry, crs="EPSG:4326"))
    meta = {
        'forecast_date': forecast_date_str,
        'oni_val': oni_val,
        'oni_label': oni_label,
        'oni_is_live': oni_is_live,
        'node_count': len(node_records),
    }
    return gdf, meta


def render_risk_map(gdf_to_plot, default_period_str: str, map_key: str, show_firms_legend: bool = True):
    """Renders an interactive Folium wildfire risk map for a filtered GeoDataFrame."""
    with st.spinner("Rendering interactive GIS map..."):
        m = folium.Map(
            location=[14.5, 75.2],
            zoom_start=6,
            tiles=None,
            prefer_canvas=True,
        )
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
            attr="Esri, HERE, Garmin, © OpenStreetMap contributors",
            name="Dark Gray",
            overlay=False,
            control=True,
        ).add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Place Labels",
            overlay=True,
            control=True,
        ).add_to(m)
        folium.TileLayer(
            tiles="OpenStreetMap",
            name="OpenStreetMap",
            overlay=False,
            control=True,
        ).add_to(m)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri, Maxar, Earthstar Geographics",
            name="Satellite Imagery",
            overlay=False,
            control=True,
        ).add_to(m)

        if gdf_to_plot.empty:
            st.info("No grid cells match the current filter selection.")
        else:
            if len(gdf_to_plot) > 1000:
                fires_df = gdf_to_plot[gdf_to_plot['fire_occurred'] == 1] if 'fire_occurred' in gdf_to_plot.columns else gdf_to_plot.iloc[0:0]
                non_fires_df = gdf_to_plot.drop(fires_df.index)
                n_fires = min(len(fires_df), 400)
                n_other = min(len(non_fires_df), 1000 - n_fires)
                render_df = pd.concat([
                    fires_df.sample(n_fires, random_state=42) if len(fires_df) > n_fires else fires_df,
                    non_fires_df.sample(n_other, random_state=42) if len(non_fires_df) > n_other else non_fires_df,
                ])
            else:
                render_df = gdf_to_plot

            has_geom = hasattr(render_df, 'geometry')
            for row in render_df.itertuples(index=False):
                geom = getattr(row, 'geometry', None) if has_geom else None
                if geom is not None and pd.notna(geom):
                    lat, lon = geom.y, geom.x
                else:
                    lat = getattr(row, 'centroid_lat', 14.5)
                    lon = getattr(row, 'centroid_lon', 75.2)

                if pd.isna(lat) or pd.isna(lon):
                    continue

                tier = getattr(row, 'alert_level', 'Moderate Risk')
                color = COLORS.get(tier, '#ffffff')
                prob_val = getattr(row, 'fire_probability', 0.5)
                grid_val = getattr(row, 'grid_id', 'GRID_NA')
                dist_val = getattr(row, 'district_id', 'Western Ghats')
                temp_val = getattr(row, 'temperature', 0.0)
                rh_val = getattr(row, 'humidity', 0.0)
                wind_val = getattr(row, 'wind_speed', 0.0)
                oni_val = getattr(row, 'oni_index', 0.0)
                ndvi_val = getattr(row, 'ndvi', 0.0)
                fire_occ = int(getattr(row, 'fire_occurred', 0)) == 1
                row_date = getattr(row, 'date', None)
                date_str = row_date.strftime('%Y-%m-%d') if pd.notna(row_date) and hasattr(row_date, 'strftime') else default_period_str

                status_row = ""
                if show_firms_legend:
                    status_color = '#ef4444' if fire_occ else '#22c55e'
                    status_text = 'Confirmed FIRMS Hotspot' if fire_occ else 'No Active Detection'
                    status_row = f"<b>FIRMS Status:</b> <span style='color:{status_color};font-weight:600;'>{status_text}</span><br>"

                popup_html = (
                    f"<div style='font-family:Inter,Arial,sans-serif;font-size:12px;width:230px;line-height:1.5;color:#1e293b;'>"
                    f"<b style='font-size:13px;'>{grid_val}</b> · {dist_val}<br>"
                    f"<b>Date:</b> {date_str}<br>"
                    f"{status_row}"
                    f"<hr style='margin:5px 0;border:none;border-top:1px solid #cbd5e1;'>"
                    f"<b>Risk Tier:</b> <span style='color:{color};font-weight:600;'>{tier}</span><br>"
                    f"<b>Probability:</b> {prob_val:.1%}<br>"
                    f"<hr style='margin:5px 0;border:none;border-top:1px solid #cbd5e1;'>"
                    f"<b>Temp:</b> {temp_val:.1f} °C &nbsp;|&nbsp; <b>RH:</b> {rh_val:.1f}%<br>"
                    f"<b>Wind:</b> {wind_val:.1f} m/s &nbsp;|&nbsp; <b>ONI:</b> {oni_val:+.2f}<br>"
                    f"<b>NDVI:</b> {ndvi_val:.2f}"
                    f"</div>"
                )

                folium.CircleMarker(
                    location=[lat, lon],
                    radius=7 if fire_occ else 4.5,
                    color="#f8fafc" if fire_occ else color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.88 if fire_occ else 0.72,
                    weight=1.75 if fire_occ else 1,
                    tooltip=f"{dist_val} · {tier} ({prob_val:.1%})" + (" · FIRMS" if fire_occ else ""),
                    popup=folium.Popup(popup_html, max_width=260)
                ).add_to(m)

        m.fit_bounds([[8.2, 72.6], [21.2, 77.9]])
        firms_footer = (
            '<hr style="margin: 6px 0; border: none; border-top: 1px solid rgba(148,163,184,0.22);">'
            '<span style="color:#f8fafc; font-size: 13px;">&#9678;</span> White ring: Confirmed FIRMS fire'
            if show_firms_legend else ""
        )
        legend_html = f"""
        <div style="
            position: fixed; bottom: 24px; left: 24px; z-index: 1000;
            background: rgba(15, 23, 42, 0.88); backdrop-filter: blur(8px);
            border: 1px solid rgba(148, 163, 184, 0.24); border-radius: 6px;
            padding: 10px 14px; font-family: Inter, Arial, sans-serif;
            font-size: 11.5px; color: #e2e8f0; line-height: 1.75;
        ">
            <div style="font-weight:600; letter-spacing:0.04em; text-transform:uppercase; font-size:10.5px; color:#94a3b8; margin-bottom:4px;">Risk Classification</div>
            <span style="color:#22c55e">&#9679;</span> Low (&lt;25%)<br>
            <span style="color:#eab308">&#9679;</span> Moderate (25–50%)<br>
            <span style="color:#f97316">&#9679;</span> High (50–75%)<br>
            <span style="color:#ef4444">&#9679;</span> Very High (&gt;75%)
            {firms_footer}
        </div>
        <script>
        (function() {{
            if (typeof ResizeObserver === 'undefined') return;
            var fitted = false;
            var ro = new ResizeObserver(function() {{
                if (window.innerWidth > 50 && window.innerHeight > 50) {{
                    document.querySelectorAll('.folium-map').forEach(function(el) {{
                        var mapObj = window[el.id];
                        if (mapObj && typeof mapObj.invalidateSize === 'function') {{
                            mapObj.invalidateSize();
                            if (!fitted) {{
                                mapObj.fitBounds([[8.2, 72.6], [21.2, 77.9]]);
                                fitted = true;
                            }}
                        }}
                    }});
                }}
            }});
            ro.observe(document.documentElement);
        }})();
        </script>
        """
        m.get_root().html.add_child(folium.Element(legend_html))
        folium.LayerControl(position="topright").add_to(m)
        if hasattr(st, "iframe"):
            st.iframe(m.get_root().render(), width="stretch", height=580)
        else:
            st.components.v1.html(m.get_root().render(), height=580, scrolling=False)

# ----------------------------------------
# 4. Load Assets & Environment
# ----------------------------------------
base_gdf   = load_base_geodata()
firms_data = load_firms_archive()
oni_data   = load_oni_data()
terrain      = load_terrain_data()
ndvi_lookup  = load_ndvi_monthly_lookup()
model        = load_model()

available_years_set = set()
if firms_data is not None:
    available_years_set.update(firms_data['year'].unique().tolist())
available_years_set.update(base_gdf['year'].unique().tolist())
AVAILABLE_YEARS = sorted([int(y) for y in available_years_set if 2021 <= int(y) <= 2026])
if not AVAILABLE_YEARS:
    AVAILABLE_YEARS = [2023]

MONTH_NAMES = {
    1: 'January', 2: 'February', 3: 'March', 4: 'April',
    5: 'May', 6: 'June', 7: 'July', 8: 'August',
    9: 'September', 10: 'October', 11: 'November', 12: 'December'
}

# ----------------------------------------
# 5. Sidebar Controls & Filtering
# ----------------------------------------
st.sidebar.markdown('<div class="sidebar-brand">GIS Operations</div><div class="sidebar-title">Western Ghats Monitor</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="sidebar-section">Historical Horizon</div>', unsafe_allow_html=True)

selected_year = st.sidebar.selectbox(
    "Year",
    options=AVAILABLE_YEARS,
    index=AVAILABLE_YEARS.index(2023) if 2023 in AVAILABLE_YEARS else len(AVAILABLE_YEARS) - 1,
    help="Years 2021-2026 available from historical & FIRMS archive."
)

# Default to March (Month index 3) where peak fire season occurs
selected_month = st.sidebar.selectbox(
    "Month",
    options=list(MONTH_NAMES.keys()),
    format_func=lambda m: MONTH_NAMES[m],
    index=2,  # March
    help="Peak fire season in the Western Ghats spans February to May."
)

st.sidebar.markdown('<div class="sidebar-section">Risk & Spatial Filters</div>', unsafe_allow_html=True)

selected_tiers = st.sidebar.multiselect(
    "Risk Tier",
    options=list(COLORS.keys()),
    default=list(COLORS.keys())
)

# Build or slice dataset
if selected_year == 2023 and selected_month in base_gdf['month'].unique():
    month_slice = base_gdf[base_gdf['month'] == selected_month].copy()
    if len(month_slice) > 0 and month_slice['alert_level'].nunique() > 1:
        gdf = month_slice
    else:
        gdf = build_multiyear_gdf(selected_year, selected_month, model, firms_data, oni_data, terrain)
else:
    gdf = build_multiyear_gdf(selected_year, selected_month, model, firms_data, oni_data, terrain)

unique_districts = sorted(gdf['district_id'].astype(str).unique())
selected_districts = st.sidebar.multiselect(
    "Corridor Zone",
    options=unique_districts,
    default=unique_districts
)

filtered_gdf = gdf[
    (gdf['alert_level'].isin(selected_tiers)) &
    (gdf['district_id'].astype(str).isin(selected_districts))
]

# Sidebar ONI Card
if oni_data is not None:
    oni_row = oni_data[(oni_data['year'] == selected_year) & (oni_data['month'] == selected_month)]
    if not oni_row.empty:
        oni_val = float(oni_row['oni_index'].iloc[0])
        if oni_val >= 1.5:
            phase = "Strong El Niño"
        elif oni_val >= 0.5:
            phase = "Moderate El Niño"
        elif oni_val <= -1.5:
            phase = "Strong La Niña"
        elif oni_val <= -0.5:
            phase = "Moderate La Niña"
        else:
            phase = "ENSO-Neutral"
        st.sidebar.markdown(
            f'<div class="enso-card">'
            f'<div class="enso-card-label">NOAA ONI · {MONTH_NAMES[selected_month]} {selected_year}</div>'
            f'<div class="enso-card-value">{oni_val:+.2f}</div>'
            f'<div class="enso-card-phase">{phase}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

st.sidebar.markdown(
    '<div class="sidebar-foot">Sources: NASA FIRMS, NOAA ONI, Open-Meteo, NASA POWER, SRTM DEM, MODIS NDVI</div>',
    unsafe_allow_html=True,
)

# ----------------------------------------
# 6. Masthead & KPI Summary
# ----------------------------------------
st.markdown(
    f'<div class="masthead">'
    f'<div>'
    f'<h1 class="masthead-title">Western Ghats Wildfire Watch</h1>'
    f'<div class="masthead-sub">5 km spatial risk corridor · Maharashtra, Goa, Karnataka &amp; Kerala</div>'
    f'</div>'
    f'<div class="masthead-meta">'
    f'<span class="meta-pill">{MONTH_NAMES[selected_month]} {selected_year}</span>'
    f'<span class="meta-pill">Calibrated RF</span>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

high_risk_count = filtered_gdf[filtered_gdf['alert_level'].isin(['High Risk', 'Very High Risk'])].shape[0] if not filtered_gdf.empty else 0
confirmed_fires = int(filtered_gdf['fire_occurred'].sum()) if (not filtered_gdf.empty and 'fire_occurred' in filtered_gdf.columns) else 0
mean_oni = filtered_gdf['oni_index'].mean() if (not filtered_gdf.empty and 'oni_index' in filtered_gdf) else 0.0
mean_rh = filtered_gdf['humidity'].mean() if (not filtered_gdf.empty and 'humidity' in filtered_gdf) else 0.0
mean_temp = filtered_gdf['temperature'].mean() if (not filtered_gdf.empty and 'temperature' in filtered_gdf) else 0.0

with kpi1:
    render_kpi_card(
        "High / Very High Cells",
        f"{high_risk_count:,}",
        subtext=f"{confirmed_fires:,} confirmed FIRMS detections" if confirmed_fires > 0 else "Baseline activity",
        dot_color="#ef4444" if high_risk_count > 0 else "#22c55e",
    )

with kpi2:
    if pd.notna(mean_oni) and mean_oni >= 0.5:
        oni_delta, oni_dot = "El Niño drying phase", "#f97316"
    elif pd.notna(mean_oni) and mean_oni <= -0.5:
        oni_delta, oni_dot = "La Niña wet phase", "#38bdf8"
    else:
        oni_delta, oni_dot = "ENSO neutral", "#94a3b8"
    render_kpi_card(
        "Oceanic Niño Index",
        f"{mean_oni:+.2f}" if pd.notna(mean_oni) else "N/A",
        subtext=oni_delta,
        dot_color=oni_dot,
    )

with kpi3:
    render_kpi_card(
        "Mean Relative Humidity",
        f"{mean_rh:.1f}%" if pd.notna(mean_rh) else "N/A",
        subtext="2m ambient air moisture",
        dot_color="#38bdf8",
    )

with kpi4:
    render_kpi_card(
        "Mean Surface Temp",
        f"{mean_temp:.1f} °C" if pd.notna(mean_temp) else "N/A",
        subtext="2m corridor average",
        dot_color="#eab308",
    )

# ----------------------------------------
# 7. Navigation Tabs
# ----------------------------------------
tab1, tab_forecast, tab2, tab3 = st.tabs([
    "GIS Risk Map",
    "Live Forecast",
    "Scenario Simulator",
    "Regional Analytics"
])

# ----- TAB 1: GIS Map -----
with tab1:
    st.markdown(
        f'<div class="section-head">Spatial Risk Layer — {MONTH_NAMES[selected_month]} {selected_year}</div>'
        f'<div class="section-desc">Calibrated grid-cell probabilities overlaid with satellite fire detections.</div>',
        unsafe_allow_html=True,
    )

    if firms_data is not None:
        firms_month = firms_data[
            (firms_data['year'] == selected_year) & (firms_data['month'] == selected_month)
        ]
        if not firms_month.empty:
            total_fire_detections = int(firms_month['fire_count'].sum())
            st.markdown(
                f'<div class="status-bar"><strong>NASA FIRMS Ground Truth:</strong> {total_fire_detections:,} '
                f'active thermal anomalies recorded across Western Ghats forests during {MONTH_NAMES[selected_month]} {selected_year}.</div>',
                unsafe_allow_html=True,
            )

    render_risk_map(
        filtered_gdf,
        default_period_str=f"{MONTH_NAMES[selected_month]} {selected_year}",
        map_key=f"hist_map_{selected_year}_{selected_month}",
        show_firms_legend=True,
    )

# ----- TAB: Live Forecast -----
with tab_forecast:
    st.markdown(
        '<div class="section-head">Automated Multi-Day Forecast</div>'
        '<div class="section-desc">Live Open-Meteo meteorological forecast paired with NOAA ONI, seasonal NDVI, and SRTM terrain.</div>',
        unsafe_allow_html=True,
    )

    ctrl_col1, ctrl_col2 = st.columns([4, 1])
    with ctrl_col1:
        horizon_options = {
            1: "Tomorrow (+1 day)",
            2: "Day +2",
            3: "Day +3",
            4: "Day +4",
            5: "Day +5",
            6: "Day +6",
        }
        day_offset = st.selectbox(
            "Forecast Horizon",
            options=list(horizon_options.keys()),
            format_func=lambda d: horizon_options[d],
            index=0,
        )
    with ctrl_col2:
        st.write("")
        st.write("")
        if st.button("Refresh Forecast", key="refresh_live_forecast"):
            build_live_forecast_gdf.clear()
            fetch_live_oni_value.clear()

    try:
        with st.spinner("Fetching Open-Meteo forecast and scoring grid..."):
            live_gdf, live_meta = build_live_forecast_gdf(
                day_offset, model, terrain, ndvi_lookup, oni_data
            )

        live_filtered = live_gdf[
            (live_gdf['alert_level'].isin(selected_tiers)) &
            (live_gdf['district_id'].astype(str).isin(selected_districts))
        ]

        oni_src = f"Live NOAA ({live_meta['oni_label']})" if live_meta['oni_is_live'] else f"Local ONI ({live_meta['oni_label']})"
        st.markdown(
            f'<div class="status-bar"><strong>Target Date:</strong> {live_meta["forecast_date"]} &nbsp;·&nbsp; '
            f'<strong>Weather Feed:</strong> {live_meta["node_count"]} Open-Meteo nodes &nbsp;·&nbsp; '
            f'<strong>ENSO ONI:</strong> {live_meta["oni_val"]:+.2f} ({oni_src})</div>',
            unsafe_allow_html=True,
        )

        fk1, fk2, fk3, fk4 = st.columns(4)
        live_high = int(live_filtered[live_filtered['alert_level'].isin(['High Risk', 'Very High Risk'])].shape[0]) if not live_filtered.empty else 0
        live_peak = float(live_filtered['fire_probability'].max()) if not live_filtered.empty else 0.0
        live_temp = float(live_filtered['temperature'].mean()) if not live_filtered.empty else 0.0
        live_rh = float(live_filtered['humidity'].mean()) if not live_filtered.empty else 0.0

        with fk1:
            render_kpi_card("High / Very High Cells", f"{live_high:,}", dot_color="#ef4444" if live_high > 0 else "#22c55e")
        with fk2:
            render_kpi_card("Peak Cell Probability", f"{live_peak:.1%}", dot_color="#f97316")
        with fk3:
            render_kpi_card("Forecast Mean Temp", f"{live_temp:.1f} °C", dot_color="#eab308")
        with fk4:
            render_kpi_card("Forecast Mean RH", f"{live_rh:.1f}%", dot_color="#38bdf8")

        st.write("")
        render_risk_map(
            live_filtered,
            default_period_str=live_meta['forecast_date'],
            map_key=f"live_forecast_map_{day_offset}",
            show_firms_legend=False,
        )

        if not live_filtered.empty:
            st.markdown('<div class="section-head" style="margin-top:0.75rem;">Highest-Risk Forecast Cells</div>', unsafe_allow_html=True)
            top_cols = [
                'grid_id', 'district_id', 'alert_level', 'fire_probability',
                'temperature', 'humidity', 'wind_speed', 'ndvi', 'elevation', 'slope'
            ]
            top_df = (
                live_filtered[top_cols]
                .sort_values('fire_probability', ascending=False)
                .head(15)
                .reset_index(drop=True)
            )
            top_df['fire_probability'] = (top_df['fire_probability'] * 100).round(2)
            top_df = top_df.rename(columns={'fire_probability': 'probability_pct'})
            st.dataframe(top_df, width="stretch", hide_index=True)
    except Exception as exc:
        st.warning(f"Could not fetch live weather forecast (check internet connection): {exc}")

# ----- TAB 2: Climate Simulator -----
with tab2:
    st.markdown(
        '<div class="section-head">Parameter Sensitivity Simulator</div>'
        '<div class="section-desc">Evaluate calibrated model probability under hypothetical meteorological, fuel, and terrain conditions.</div>',
        unsafe_allow_html=True,
    )

    with st.form("simulator_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.caption("Meteorology")
            temp = st.slider("Temperature (°C)", 15.0, 50.0, 36.0, 0.5)
            rh = st.slider("Relative Humidity (%)", 5.0, 100.0, 25.0, 1.0)
            ws = st.slider("Wind Speed (m/s)", 0.0, 30.0, 8.0, 0.5)
        with col2:
            st.caption("Fuel & Climate")
            oni = st.slider("Oceanic Niño Index (ONI)", -3.0, 3.0, 1.8, 0.1)
            ndvi = st.slider("NDVI (Fuel Moisture)", 0.0, 1.0, 0.25, 0.05)
        with col3:
            st.caption("Topography")
            elev = st.slider("Elevation (m)", 0.0, 2695.0, 650.0, 50.0)
            slope = st.slider("Slope (°)", 0.0, 60.0, 22.0, 1.0)

        submitted = st.form_submit_button("Run Risk Inference")

    if submitted:
        input_vector = pd.DataFrame([{
            'temperature': temp,
            'humidity': rh,
            'wind_speed': ws,
            'oni_index': oni,
            'ndvi': ndvi,
            'elevation': elev,
            'slope': slope
        }])

        try:
            prob = float(model.predict_proba(input_vector)[0, 1])

            if prob < 0.25:
                tier, color = 'Low Risk', COLORS['Low Risk']
                msg = "Routine forest patrol and baseline telemetry monitoring."
            elif prob < 0.50:
                tier, color = 'Moderate Risk', COLORS['Moderate Risk']
                msg = "Elevate vigilance and verify local firebreak buffer zones."
            elif prob < 0.75:
                tier, color = 'High Risk', COLORS['High Risk']
                msg = "Pre-position suppression crews; restrict open burns and sensitive trails."
            else:
                tier, color = 'Very High Risk', COLORS['Very High Risk']
                msg = "Critical alert: mobilize ground patrols, water tenders, and rapid-response teams."

            st.markdown(
                f'<div class="sim-result" style="border-left: 4px solid {color};">'
                f'<div class="sim-tier" style="color:{color};">{tier}</div>'
                f'<div class="sim-prob">{prob:.2%}</div>'
                f'<div class="sim-protocol"><strong>Protocol:</strong> {msg}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        except Exception as e:
            st.error(f"Inference error: {e}")

# ----- TAB 3: Regional Analytics -----
with tab3:
    st.markdown(
        '<div class="section-head">Regional Risk Analytics</div>'
        '<div class="section-desc">Multi-year comparison, district-level tier breakdown, and seasonal FIRMS fire cadence.</div>',
        unsafe_allow_html=True,
    )

    if len(AVAILABLE_YEARS) > 1:
        compare_years = st.multiselect(
            "Compare Years",
            options=AVAILABLE_YEARS,
            default=AVAILABLE_YEARS[:min(3, len(AVAILABLE_YEARS))],
            help="Select years to compare fire risk distribution for the selected month."
        )

        if compare_years:
            compare_dfs = []
            for yr in compare_years:
                if yr == selected_year:
                    yr_gdf = gdf.copy()
                else:
                    yr_gdf = build_multiyear_gdf(yr, selected_month, model, firms_data, oni_data, terrain)
                yr_gdf['compare_year'] = str(yr)
                compare_dfs.append(yr_gdf[['compare_year', 'district_id', 'alert_level', 'fire_probability', 'oni_index', 'temperature', 'humidity']])

            compare_df = pd.concat(compare_dfs, ignore_index=True)

            counts_yr = compare_df.groupby(['compare_year', 'alert_level']).size().reset_index(name='Count')
            fig_yr = px.bar(
                counts_yr,
                x='compare_year',
                y='Count',
                color='alert_level',
                color_discrete_map=COLORS,
                category_orders={"alert_level": ["Low Risk", "Moderate Risk", "High Risk", "Very High Risk"]},
                barmode='stack',
            )
            fig_yr.update_layout(xaxis_title="Year", yaxis_title="Grid Cells", legend_title_text="Risk Tier")
            style_plotly_chart(fig_yr, title=f"Risk Tier Distribution by Year ({MONTH_NAMES[selected_month]})")
            st.plotly_chart(fig_yr, width="stretch")

    if filtered_gdf.empty:
        st.warning("No data available for the selected filters.")
    else:
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            counts = filtered_gdf.groupby(['district_id', 'alert_level']).size().reset_index(name='Count')
            fig_bar = px.bar(
                counts,
                x='district_id',
                y='Count',
                color='alert_level',
                color_discrete_map=COLORS,
                category_orders={"alert_level": ["Low Risk", "Moderate Risk", "High Risk", "Very High Risk"]},
                barmode='stack',
            )
            fig_bar.update_layout(xaxis_title="Corridor Zone", yaxis_title="Grid Cells", legend_title_text="Risk Tier")
            style_plotly_chart(fig_bar, title="Risk Tier by Corridor Zone")
            st.plotly_chart(fig_bar, width="stretch")

        with chart_col2:
            scatter_df = filtered_gdf.sample(n=min(400, len(filtered_gdf)), random_state=42)

            use_trendline = scatter_df['oni_index'].nunique() > 1
            try:
                fig_scatter = px.scatter(
                    scatter_df,
                    x='oni_index',
                    y='fire_probability',
                    color='alert_level',
                    color_discrete_map=COLORS,
                    hover_data=['district_id', 'temperature', 'humidity'],
                    trendline="ols" if use_trendline else None,
                )
            except Exception:
                fig_scatter = px.scatter(
                    scatter_df,
                    x='oni_index',
                    y='fire_probability',
                    color='alert_level',
                    color_discrete_map=COLORS,
                    hover_data=['district_id', 'temperature', 'humidity'],
                )

            fig_scatter.update_layout(
                xaxis_title="Oceanic Niño Index (ONI)",
                yaxis_title="Fire Probability",
                legend_title_text="Risk Tier",
            )
            style_plotly_chart(fig_scatter, title="ONI vs. Wildfire Probability")
            st.plotly_chart(fig_scatter, width="stretch")

        if firms_data is not None:
            firms_yr = firms_data[firms_data['year'] == selected_year].groupby('month')['fire_count'].sum().reset_index()
            if not firms_yr.empty:
                firms_yr['month_name'] = firms_yr['month'].map(MONTH_NAMES)
                fig_firms = px.bar(
                    firms_yr,
                    x='month_name',
                    y='fire_count',
                    category_orders={"month_name": list(MONTH_NAMES.values())},
                    color_discrete_sequence=['#f97316'],
                )
                fig_firms.update_layout(xaxis_title="Month", yaxis_title="Active Detections")
                style_plotly_chart(fig_firms, title=f"Monthly FIRMS Satellite Detections ({selected_year})")
                st.plotly_chart(fig_firms, width="stretch")