# 🔥 Western Ghats Wildfire Early-Warning System

A production-grade, El Niño-calibrated wildfire risk forecasting dashboard for India's Western Ghats forest corridor.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🌟 Overview

This project integrates satellite fire detections, climate indices, terrain data, and vegetation indices to train a calibrated Random Forest classifier for predicting wildfire risk across the Western Ghats — spanning Maharashtra, Goa, Karnataka, and Kerala.

The interactive GIS dashboard supports **multi-year exploration (2021–2026)** with real NASA FIRMS satellite data, live NOAA El Niño (ONI) integration, and a what-if scenario simulator.

---

## 🏗️ Architecture

```
Phase 1 — Data Harmonization
  integrate_firms_archive.py     → NASA FIRMS satellite fire detections (2021–2026)
  integrate_nasa_weather.py      → NASA POWER daily weather (T, RH, Wind)
  integrate_noaa_oni.py          → NOAA Oceanic Niño Index (monthly, 1950–2026)
  integrate_srtm_dem.py          → SRTM terrain: elevation & slope
  integrate_modis_ndvi.py        → MODIS vegetation index (NDVI)
  assemble_master_dataset.py     → Joins all features into master_training_dataset.csv

Phase 2 — ML Model Training
  data_pipeline.py               → Feature engineering & spatial grid generation
  model_training.py              → RandomForest + GroupKFold + calibration (reference)
  train_production_model.py      → Production training pipeline (land-filtered, exports GeoJSON)

Phase 3 — Interactive Dashboard
  app.py                         → Streamlit GIS dashboard with multi-year map support
```

---

## 🗺️ Dashboard Features

| Feature | Description |
|---|---|
| 📅 Year selector | Explore 2021–2026 using FIRMS satellite archive |
| 🗓️ Month selector | Navigate any month; defaults to March (peak fire season) |
| 🗺️ Interactive GIS map | Folium dark-mode map with risk-tiered circle markers |
| 🔥 FIRMS ground truth | White-bordered markers for confirmed satellite fire detections |
| 🧪 Scenario simulator | Live model inference via meteorological sliders |
| 📊 Regional analytics | Year-over-year comparison, district risk breakdown, ONI correlation |
| 🌊 ONI card | Real-time El Niño phase display per selected month |

---

## 🤖 ML Model

- **Algorithm:** Random Forest with Isotonic Probability Calibration (`CalibratedClassifierCV`)
- **Features:** temperature, humidity, wind_speed, ONI index, NDVI, elevation, slope
- **Class balancing:** `balanced_subsample` + 10:1 negative subsampling
- **Validation:** Temporal split (Jan–Aug train | Sep–Dec test) + Spatial GroupKFold CV
- **Land filtering:** `GHATS_LAND_POLYGON` removes Arabian Sea ocean grid cells

### Risk Tiers
| Tier | Probability |
|---|---|
| 🟢 Low Risk | < 25% |
| 🟡 Moderate Risk | 25–50% |
| 🟠 High Risk | 50–75% |
| 🔴 Very High Risk | > 75% |

---

## 📦 Data Sources

| Dataset | Source | Coverage |
|---|---|---|
| Fire detections | [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/) | 2021–2026 |
| Daily weather | [NASA POWER API](https://power.larc.nasa.gov/) | 2023 |
| El Niño index | [NOAA ONI](https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt) | 1950–2026 |
| Terrain | [SRTM DEM](https://www2.jpl.nasa.gov/srtm/) | Static |
| Vegetation | [MODIS NDVI](https://modis.gsfc.nasa.gov/data/dataprod/mod13.php) | 2023 |

> **Note:** Large raw data files (>250 MB) are excluded from this repo via `.gitignore`.  
> Download instructions are provided in [`data/README.md`](data/README.md).

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/wildfire-prediction.git
cd wildfire-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the dashboard
```bash
streamlit run app.py
```

The dashboard will start at `http://localhost:8501`.  
If model artifacts are absent, a heuristic fallback model is used automatically.

### 4. (Optional) Retrain the model
```bash
# Requires master_training_dataset.csv in data/
python train_production_model.py
```

---

## 📋 Requirements

See [`requirements.txt`](requirements.txt) for the full dependency list.

Key packages:
- `streamlit` — dashboard framework
- `folium` + `streamlit-folium` — interactive GIS maps
- `geopandas` + `shapely` — spatial operations
- `scikit-learn` — Random Forest, calibration, cross-validation
- `plotly` — analytics charts
- `joblib` — model serialization

---

## 🗂️ Repository Structure

```
wildfire-prediction/
├── app.py                        # 🖥️  Streamlit dashboard
├── train_production_model.py     # 🏋️  Production training pipeline
├── data_pipeline.py              # 🔧  Feature engineering
├── model_training.py             # 📐  Model training reference
├── assemble_master_dataset.py    # 🗃️  Dataset assembly
├── integrate_firms_archive.py    # 🛰️  FIRMS integration
├── integrate_nasa_weather.py     # 🌤️  NASA POWER integration
├── integrate_noaa_oni.py         # 🌊  NOAA ONI integration
├── integrate_srtm_dem.py         # ⛰️  Terrain integration
├── integrate_modis_ndvi.py       # 🌿  NDVI integration
├── requirements.txt
├── .gitignore
├── data/
│   ├── noaa_oni_monthly.csv      # ✅ Included (27 KB)
│   ├── ndvi_features.csv         # ✅ Included (8 MB)
│   ├── terrain_features.csv      # ✅ Included (1 MB)
│   ├── western_ghats_grid.geojson # ✅ Included (8 MB)
│   └── README.md                 # Download instructions for large files
└── outputs/                      # Generated after training
    ├── calibrated_rf_model.joblib
    └── test_predictions.geojson
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
