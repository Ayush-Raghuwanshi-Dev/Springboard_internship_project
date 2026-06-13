<div align="center">

# 🏠 RealtyAI — Smart Real Estate Insight Platform

**An AI-powered, full-stack real estate analytics platform that combines structured tabular data, satellite image analysis, and geospatial intelligence to deliver accurate property price predictions and smart investment insights.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.135-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2-FF6600?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFAA?style=for-the-badge)](https://docs.ultralytics.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

</div>

---

## 📌 Table of Contents

- [Problem Statement](#-problem-statement)
- [Solution Overview](#-solution-overview)
- [Key Features](#-key-features)
- [Technology Stack](#-technology-stack)
- [System Architecture](#-system-architecture)
- [Project Structure](#-project-structure)
- [API Reference](#-api-reference)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Backend Setup](#backend-setup)
  - [Frontend Setup](#frontend-setup)
  - [Run Everything at Once](#run-everything-at-once)
- [ML Models Deep Dive](#-ml-models-deep-dive)
- [Project Timeline & Milestones](#-project-timeline--milestones)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🚨 Problem Statement

> *The real estate market lacks a unified system for accurate property evaluation. Fragmented data, limited use of satellite insights, and challenges in remote assessment lead to unreliable price predictions.*

Current real estate valuation tools suffer from:

- **Data Silos** — Property details, satellite imagery, and amenity data exist in isolated systems with no unified view.
- **No Visual Intelligence** — Traditional pricing models ignore aerial/satellite imagery that reveals key property features (pools, solar panels, gardens, parking).
- **Poor Remote Assessment** — Evaluating properties in remote or undeveloped areas is nearly impossible without site visits.
- **Unreliable Forecasting** — Existing tools lack trend-forecasting capabilities backed by robust ML models.

---

## 💡 Solution Overview

**RealtyAI** solves these problems by creating a **single AI-powered platform** that combines multiple data sources and provides accurate, actionable insights through four core modules:

| # | Module | Description |
|---|--------|-------------|
| **1** | **Unified Platform** | Combines structured property data and satellite images in one system |
| **2** | **Accurate Price Prediction** | Uses ML models like XGBoost for reliable pricing from tabular features |
| **3** | **Satellite Analysis** | Detects property features and condition using AI models (YOLOv8 + OpenCV) |
| **4** | **Trend Forecasting & Dashboard** | Predicts future prices and shows insights through an interactive dashboard |

---

## ✨ Key Features

### 01 — Structured Data Price Prediction
Uses an **XGBoost Regressor** trained on the [Ames Housing dataset (OpenML)](https://www.openml.org/d/42165) to predict property sale prices based on structured tabular features such as:
- Living area square footage (`GrLivArea`)
- Number of rooms, bathrooms, and bedrooms
- Build year and remodel year
- Neighborhood, lot size, basement area, garage capacity, and more
- Derived features: `HouseAge`, `YearsSinceRemod`, `TotalSF`, `TotalBaths`

Missing fields are automatically filled with training-set median values, enabling partial-input predictions.

### 02 — Satellite Image Analysis
Uses a multi-stage computer vision pipeline:
1. **YOLOv8n (COCO pretrained)** — Detects boats and parking vehicles from aerial imagery
2. **OpenCV HSV Color Analysis** — Identifies swimming pools, water bodies, gardens, tennis courts, and solar panels via color heuristics
3. **Gradient Boosting Regressor** — Predicts property price from the 7 extracted feature-confidence scores

Supports upload of satellite images (JPEG, PNG, WEBP, TIFF) **or** coordinate-based tile fetching from **ESRI World Imagery**.

### 03 — Geospatial Mapping
Uses location intelligence to enrich property evaluation:
- **Nominatim (OpenStreetMap)** geocoding and reverse geocoding
- **Haversine distance** computation to nearby amenities
- **Fibonacci spiral sampling** for residential area discovery within a configurable radius
- **Leaflet.js** interactive map rendering in the frontend

### 04 — Nearby Amenities Detection
Automatically finds and ranks nearby places that influence property value:
- 🏥 Hospitals & Clinics
- 🏫 Schools & Universities
- 🏦 Banks & Pharmacies
- 🛒 Supermarkets
- 🌳 Parks
- ✈️ Airports
- 🍽️ Restaurants & Cafés
- 🚌 Bus Stations

### 05 — Trend Forecasting & Insights
- Combines structured, satellite, and geospatial data for holistic property valuation
- Exposes model performance metrics (R², MAE, RMSE, MAPE) via dedicated API endpoints
- Feature importance rankings help users understand which property attributes drive value most

---

## 🛠️ Technology Stack

### Frontend
| Technology | Version | Purpose |
|------------|---------|---------|
| React | 19.x | UI component framework |
| Vite | 8.x | Build tool and dev server |
| Tailwind CSS | 3.4.x | Utility-first styling |
| Leaflet.js | 1.9.x | Interactive geospatial maps |
| React-Leaflet | 5.0.x | React bindings for Leaflet |

### Backend
| Technology | Version | Purpose |
|------------|---------|---------|
| FastAPI | 0.135.x | High-performance async REST API |
| Uvicorn | 0.42.x | ASGI server |
| Pydantic | 2.12.x | Data validation and serialization |
| python-multipart | latest | File upload handling |

### Machine Learning
| Technology | Version | Purpose |
|------------|---------|---------|
| XGBoost | 3.2.x | Structured data price prediction |
| YOLOv8 (Ultralytics) | latest | Object detection in satellite images |
| scikit-learn | 1.8.x | Gradient Boosting, preprocessing, metrics |
| OpenCV | latest | HSV-based visual feature extraction |

### Data & Tools
| Technology | Purpose |
|------------|---------|
| Pandas 3.0.x | Data manipulation and feature engineering |
| NumPy 2.4.x | Numerical computation |
| Joblib 1.5.x | Model artifact serialization |
| Requests | HTTP client for external APIs (Nominatim, ESRI) |
| Git & GitHub | Version control |
| GitHub Actions | CI/CD pipelines |
| Docker & Docker Hub | Containerization and deployment |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        React Frontend                           │
│         (Vite + Tailwind CSS + Leaflet.js : localhost:5173)     │
└────────────────────────────┬────────────────────────────────────┘
                             │ HTTP REST (JSON / multipart)
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   FastAPI Backend (Uvicorn)                      │
│                      localhost:8000                              │
│                                                                 │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │  /api/v1/        │  │  /api/v1/        │  │  /api/v1/    │  │
│  │  predictions/    │  │  satellite/      │  │  location/   │  │
│  │  predict         │  │  predict         │  │  search      │  │
│  │  predict/batch   │  │  predict-by-     │  │  residential │  │
│  │  model-info      │  │  coords          │  │  amenities   │  │
│  │  health          │  │  model-info      │  │              │  │
│  └────────┬─────────┘  └────────┬─────────┘  └──────┬───────┘  │
└───────────┼────────────────────┼──────────────────── ┼──────────┘
            │                    │                      │
            ▼                    ▼                      ▼
  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
  │  XGBoost Model   │  │ YOLOv8n + OpenCV │  │  Nominatim OSM   │
  │  (Ames Housing)  │  │ + Gradient Boost │  │  ESRI World Img  │
  │  artifacts/      │  │  Satellite Model │  │  (External APIs) │
  └──────────────────┘  └──────────────────┘  └──────────────────┘
```

---

## 📁 Project Structure

```
B-13-RealtyAI-Smart-Real-Estate-Insight-Platform/
│
├── main.py                    # FastAPI application entry point + CORS middleware
├── run_project.py             # One-command launcher (starts backend + frontend)
├── house_price_pipeline.py    # Standalone training/evaluation pipeline script
├── download_samples.py        # Sample satellite image downloader
├── requirements.txt           # Python dependencies
├── yolov8n.pt                 # Pre-downloaded YOLOv8 nano weights
│
├── ml/                        # Machine Learning core
│   ├── __init__.py
│   ├── model.py               # ModelManager — XGBoost lifecycle (train/save/load/predict)
│   └── satellite_model.py     # SatelliteModelManager — YOLOv8 + GBR pipeline
│
├── routers/                   # FastAPI route handlers
│   ├── __init__.py
│   ├── prediction.py          # /api/v1/predictions/* (structured data prediction)
│   ├── satellite.py           # /api/v1/satellite/* (image-based prediction)
│   └── location.py            # /api/v1/location/* (geocoding + amenities)
│
├── schemas/                   # Pydantic request/response models
│   ├── __init__.py
│   ├── house.py               # HouseFeatures, PredictionResponse, BatchPrediction...
│   ├── satellite.py           # SatellitePredictionResponse, CoordPredictionRequest...
│   └── location.py            # LocationSearchResult, Amenity, ResidentialArea...
│
├── artifacts/                 # Auto-generated ML model artifacts (gitignored)
│   ├── model.json             # Trained XGBoost model
│   ├── scaler.pkl             # StandardScaler state
│   ├── features.pkl           # Feature names list
│   ├── defaults.pkl           # Training-set median defaults
│   └── metrics.pkl            # Evaluation metrics (R², MAE, RMSE, MAPE)
│
├── sample_images/             # Sample satellite images for testing
│
└── frontend/                  # React + Vite frontend application
    ├── index.html
    ├── vite.config.js
    ├── tailwind.config.js
    ├── postcss.config.js
    ├── package.json
    └── src/
        ├── main.jsx           # React entry point
        ├── App.jsx            # Root component + routing
        ├── App.css / index.css
        ├── components/        # Reusable UI components
        ├── hooks/             # Custom React hooks
        ├── services/          # API client functions
        └── utils/             # Utility/helper functions
```

---

## 📡 API Reference

> Interactive Swagger documentation is available at `http://localhost:8000/docs` after launching the backend.

### Root
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Service info and health links |

### Structured Predictions — `/api/v1/predictions`
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Predict sale price for a single property (partial features OK) |
| `POST` | `/predict/batch` | Batch-predict prices for up to 100 properties |
| `GET` | `/model-info` | Model metrics (R², MAE, RMSE, MAPE) + top feature importances |
| `GET` | `/health` | Model readiness check |

**Sample Request — `POST /api/v1/predictions/predict`:**
```json
{
  "GrLivArea": 1800,
  "OverallQual": 7,
  "YearBuilt": 2005,
  "TotalBsmtSF": 900,
  "GarageArea": 400,
  "Neighborhood": "NridgHt"
}
```

**Sample Response:**
```json
{
  "predicted_price": 245870.50
}
```

### Satellite Analysis — `/api/v1/satellite`
| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Upload satellite/aerial image → predict price + feature breakdown |
| `POST` | `/predict-by-coords` | Fetch ESRI tile by lat/lon/zoom → run full pipeline |
| `GET` | `/model-info` | Satellite pipeline details and detected feature weights |
| `GET` | `/health` | Model readiness check |

**Sample Request — `POST /api/v1/satellite/predict-by-coords`:**
```json
{
  "lat": 37.7749,
  "lon": -122.4194,
  "zoom": 18
}
```

**Sample Response:**
```json
{
  "predicted_price": 312000.00,
  "formula_price": 305000.00,
  "detected_features": {
    "pool": 0.85,
    "garden": 0.72,
    "parking": 0.90,
    "solar_panels": 0.0
  },
  "detections": [...],
  "image_b64": "..."
}
```

### Location & Geospatial — `/api/v1/location`
| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/search?q={query}` | Geocode a location name to coordinates |
| `GET` | `/residential?lat=&lon=&radius_km=` | Find residential areas near coordinates |
| `GET` | `/amenities?lat=&lon=&radius_m=` | Find nearby amenities (hospitals, schools, etc.) |

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **Node.js 18+** and npm
- Internet connection (for dataset download on first run and Nominatim API calls)

---

### Backend Setup

**1. Clone the repository:**
```bash
git clone https://github.com/your-org/B-13-RealtyAI-Smart-Real-Estate-Insight-Platform.git
cd B-13-RealtyAI-Smart-Real-Estate-Insight-Platform
```

**2. Create and activate a virtual environment:**
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python -m venv venv
source venv/bin/activate
```

**3. Install Python dependencies:**
```bash
pip install -r requirements.txt
```

**4. Start the backend server:**
```bash
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`.
Interactive Swagger UI: `http://localhost:8000/docs`

> **Note:** On first startup, if no artifacts exist, the backend will automatically download the Ames Housing dataset from OpenML and train the XGBoost model. This takes approximately **1–3 minutes** depending on your hardware. Subsequent starts load from cached artifacts instantly.

---

### Frontend Setup

**1. Navigate to the frontend directory:**
```bash
cd frontend
```

**2. Install Node dependencies:**
```bash
npm install
```

**3. Start the development server:**
```bash
npm run dev
```

The frontend will be available at `http://localhost:5173`.

---

### Run Everything at Once

A convenience launcher script is provided to start both services simultaneously:

```bash
# From the project root (with venv activated)
python run_project.py
```

This will:
1. Launch the FastAPI backend via Uvicorn with hot-reload
2. Launch the Vite/React frontend dev server
3. Gracefully shut down both on `Ctrl+C`

---

## 🤖 ML Models Deep Dive

### Module 1: XGBoost Structured Price Predictor

| Property | Value |
|----------|-------|
| **Dataset** | Ames Housing Dataset (OpenML `house_prices` v1) |
| **Algorithm** | XGBoost Regressor |
| **Features** | All numeric + one-hot encoded categorical columns + derived features |
| **Derived Features** | `HouseAge`, `YearsSinceRemod`, `TotalSF`, `TotalBaths` |
| **Preprocessing** | Median imputation + StandardScaler |
| **Train/Test Split** | 80% / 20% (random_state=42) |
| **Hyperparameters** | n_estimators=500, lr=0.05, max_depth=5, subsample=0.8 |
| **Evaluation Metrics** | R², MAE, RMSE, MAPE |
| **Artifact Persistence** | Saved to `/artifacts/` after first training run |

**Feature Importance (Top factors driving price):**
- Overall quality (`OverallQual`)
- Ground living area (`GrLivArea`)
- Total basement area (`TotalBsmtSF`)
- Garage area (`GarageArea`)
- Year built (`YearBuilt`)

---

### Module 2: Satellite Vision Pipeline

The satellite analysis pipeline runs three sequential stages:

```
Satellite Image
      │
      ▼
┌─────────────────────────────────────┐
│  Stage 1: YOLOv8n Object Detection  │
│  - Detects: boat (class 8)          │
│  - Detects: car/truck/bus (parking) │
│  - Outputs: confidence scores       │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 2: OpenCV HSV Color Analysis │
│  - Swimming Pools (bright blue)     │
│  - Water Bodies (blue/teal areas)   │
│  - Gardens (green HSV range)        │
│  - Tennis Courts (blue-green rect)  │
│  - Solar Panels (dark blue-grey)    │
│  - Outputs: binary presence flags   │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 3: GradientBoostingRegressor │
│  - Input: 7 feature scores          │
│  - Dataset: 5,000 synthetic samples │
│  - Output: Predicted property price │
└─────────────────────────────────────┘
```

**Detectable Property Features:**

| Feature | Detection Method | Price Impact |
|---------|-----------------|--------------|
| Boats (dock/marina) | YOLOv8 COCO class | High positive |
| Parking Space | YOLOv8 car/truck/bus | Moderate positive |
| Swimming Pool | OpenCV HSV (bright blue) | High positive |
| Water Bodies | OpenCV HSV (blue/teal) | Moderate positive |
| Garden / Lawn | OpenCV HSV (green) | Positive |
| Tennis Court | OpenCV (blue-green rectangle) | High positive |
| Solar Panels | OpenCV HSV (dark blue-grey array) | Positive |

---

### Module 3: Geospatial Intelligence

| Feature | Implementation |
|---------|---------------|
| **Geocoding** | Nominatim (OpenStreetMap) REST API |
| **Reverse Geocoding** | Nominatim with zoom-level control |
| **Distance Calculation** | Haversine formula (great-circle distance) |
| **Area Discovery** | Fibonacci spiral point sampling (n=12 points) |
| **Tile Fetching** | ESRI World Imagery ArcGIS tile server |
| **Rate Limiting** | 0.12s delay per Nominatim request (respects 1 req/s policy) |

---

## 📅 Project Timeline & Milestones

### Week 1–2: Data Preparation
- [x] Dataset acquisition & exploration (OpenML + ESRI World Imagery tiles)
- [x] Data cleaning & annotation, handling missing data & outliers
- [x] Feature exploration: location, price, age, image resolution
- [x] Map COCO classes for YOLOv8, define OpenCV HSV color bounds

### Week 3–4: Image Processing
- [x] Implement YOLOv8 object detection (boats, parking vehicles)
- [x] OpenCV HSV masking (pools, gardens, solar panels)
- [x] Generate synthetic satellite-based price dataset (5,000 samples)
- [x] Train Gradient Boosting Regressor for satellite-based price prediction

### Week 5–6: Prediction Models
- [x] Build & tune XGBoost Regressor on tabular housing features
- [x] Derived feature engineering (`HouseAge`, `TotalSF`, etc.)
- [x] Develop dual-prediction REST API using FastAPI + Uvicorn

### Week 7–8: Deployment & Dashboard
- [x] Dashboard creation (React + Tailwind + Leaflet)
- [x] Evaluate models using R², MAE, RMSE, MAPE metrics
- [x] Integrate React/Tailwind Dashboard with FastAPI backend
- [ ] Documentation and results write-up
- [ ] Live dashboard demo

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/your-feature-name`)
3. **Commit** your changes (`git commit -m 'feat: add some feature'`)
4. **Push** to the branch (`git push origin feature/your-feature-name`)
5. **Open** a Pull Request

### Code Style Guidelines
- **Python**: Follow PEP 8; use type hints for all function signatures
- **React/JS**: Use functional components and React hooks; no class components
- **Commits**: Use [Conventional Commits](https://www.conventionalcommits.org/) format (`feat:`, `fix:`, `docs:`, `refactor:`)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ as part of an Internship Project**

*RealtyAI — Bringing AI-Powered Intelligence to Real Estate*

</div>
