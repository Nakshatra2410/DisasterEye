# DisasterEye — Explainable AI-Powered Aerial Disaster Damage Assessment & Change Detection System

DisasterEye is an end-to-end computer vision, geospatial analysis, and full-stack web platform that compares **pre-disaster** and **post-disaster** satellite or aerial imagery to detect buildings, classify structural damage severity across four tiers, highlight uncertain predictions for human inspection, map footprints geographically when real coordinates exist, and export downloadable PDF assessment reports.

> **Important Scope & Ethical Boundary**  
> DisasterEye assesses **visible structural building damage** from overhead optical imagery only. It does **not** claim to detect trapped people, survivors, casualties, or human life status. Furthermore, softmax confidence scores, predictive entropy, and Grad-CAM heatmaps are **uncalibrated interpretability cues** to assist human reviewers—not guarantees of prediction correctness.

---

## 1. Problem Statement & What DisasterEye Solves

Following major natural disasters (floods, hurricanes, wildfires, earthquakes, tsunamis, volcanic eruptions), emergency response teams must rapidly survey thousands of square kilometers of affected urban areas. Manual visual inspection of satellite imagery is slow, error-prone, and bottlenecks resource allocation.

**DisasterEye solves this by:**
1. Taking an aligned **pre-disaster** and **post-disaster** image pair of the affected region.
2. Detecting individual building footprints and classifying each building into **No Damage**, **Minor Damage**, **Major Damage**, or **Destroyed** (while separating non-building background).
3. Quantifying affected building counts, damage percentages, and severity distributions.
4. Automatically flagging ambiguous or borderline predictions (`high_entropy`, `narrow_class_margin`, `small_footprint`) for **human manual inspection**.
5. Visualizing results through a synchronized before/after zoom-pan & swipe viewer, Grad-CAM spatial attribution overlays, Recharts analytics, Leaflet geospatial maps (using **only verified coordinates**, never fabricated lat/lon), and downloadable **ReportLab PDF** reports.

### Core Research Question
> *"Does multi-temporal feature comparison using shared-weight Siamese neural networks improve building damage classification compared with conventional single-image segmentation?"*

---

## 2. System Architecture

```mermaid
flowchart LR
    UI["React + Vite + Tailwind UI<br/>(8 Pages, Recharts, Leaflet)"] -->|Axios REST / Multipart| API["FastAPI + Pydantic Backend<br/>(/api/upload, /analyze, /results, /report)"]
    API -->|Non-blocking Threadpool / BackgroundTasks| ML["PyTorch Inference Engine<br/>(UNet & SiameseUNet)"]
    ML --> POST["Post-Processing & Explainability<br/>(Connected Components, Entropy, Grad-CAM)"]
    POST --> GEO["Geospatial Mapper<br/>(GeoTIFF CRS / xBD Geotransforms -> EPSG:4326)"]
    API --> DB["PostgreSQL 16 + PostGIS<br/>(5 Relational/Spatial Tables via SQLAlchemy)"]
    API --> DISK["Local Artifact Storage<br/>(Inputs, RGBA Overlays, Grad-CAMs, ReportLab PDFs)"]
```

### End-to-End Execution Flow
1. **Upload & Validation (`POST /api/upload`):** `StorageService` validates file extensions (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`), file size ($\le 25\text{ MB}$), image integrity via OpenCV, matching pre/post pixel dimensions (`422` on mismatch), and inspects GeoTIFF headers or `xview_geotransforms.json` for genuine georeferencing.
2. **Inference (`POST /api/analyze`):** `ModelManager` loads cached PyTorch checkpoints (`SiameseUNet` or `UNet`) on a worker thread (`run_in_threadpool` or `BackgroundTasks` async mode), returning 5-class logits and softmax probabilities.
3. **Damage Assessment & Explainability:** `assess_damage()` extracts building footprints, assigns severity labels, computes normalized Shannon entropy and top-2 probability margins to flag manual reviews, generates transparent RGBA/blended overlays, and runs `SegmentationGradCAM`.
4. **Persistence:** Image/mask/PDF paths and structured metrics (plus PostGIS `POLYGON(4326)` geometries when georeferenced) are persisted in PostgreSQL (`DatabaseAnalysisRepository`); raw binaries remain on disk, never as SQL blobs.
5. **Visualization & Reporting:** The React dashboard renders side-by-side comparisons, Recharts breakdowns, Leaflet maps (`EPSG:4326` or `L.CRS.Simple` image space), and streams compressed ReportLab PDFs (`GET /api/report/{id}`).

---

## 3. Dataset & Preprocessing Pipeline (`xBD / xView2`)

* **Primary Dataset:** **xBD (xView2 Building Damage Assessment)** ([https://xview2.org/](https://xview2.org/)), licensed under **CC BY-NC-SA 4.0** (non-commercial research/humanitarian use).
* **Coverage:** `19` disaster events in the full benchmark; downloaded Challenge `train` and `test` archives span `10` events (`guatemala-volcano`, `hurricane-florence`, `hurricane-harvey`, `hurricane-matthew`, `hurricane-michael`, `mexico-earthquake`, `midwest-flooding`, `palu-tsunami`, `santa-rosa-wildfire`, `socal-fire`) across `6` disaster types (`fire`, `flooding`, `wind`, `earthquake`, `tsunami`, `volcano`).
* **Annotations:** JSON files contain pixel-space WKT polygons (`features.xy`) and WGS 84 geographic WKT polygons (`features.lng_lat`), plus `xview_geotransforms.json` (`22,068` affine geotransform entries).

### Segmentation Class Mapping
| Class ID | Name | xBD JSON `subtype` | Overlay Color | Meaning |
| :---: | :--- | :--- | :--- | :--- |
| `0` | Background | *(non-building)* | Transparent / Dark | Roads, vegetation, water, terrain |
| `1` | No damage | `no-damage` | **Green** (`#22c55e`) | Intact structure |
| `2` | Minor damage | `minor-damage` | **Yellow** (`#facc15`) | Partial roof/wall damage; usable |
| `3` | Major damage | `major-damage` | **Orange** (`#f97316`) | Severe structural failure; unsafe |
| `4` | Destroyed | `destroyed` | **Red** (`#ef4444`) | Total collapse, burnout, or washout |
| `255` | Un-classified | `un-classified` | Ignored in loss | Ambiguous/obscured roofs (`ignore_index=255`) |

### Zero-Leakage Preprocessing & Tiling Results (`backend/ml/preprocessing/prepare_dataset.py`)
Parent `1024×1024` pairs are split **before** `512×512` tiling (preventing patches from the same image from leaking across splits), stratified by disaster event (`85%` train / `15%` validation, `seed=42`), while keeping the official `test` split strictly held out:

| Split | Parent Pairs (`1024×1024`) | `512×512` Tiles | Tiles w/ Classified Buildings | Tiles w/ Damage |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 2,379 | 9,516 | 5,816 | 3,316 |
| **Validation** | 420 | 1,680 | 1,033 | 579 |
| **Test (Held-Out)** | 933 | 3,732 | 2,207 | 1,185 |

* **Class Imbalance Mitigation:** Training pixels are `93.97%` background vs. `0.33%` destroyed. We compute smoothed square-root inverse-frequency class weights (`[1.0, 4.5715, 13.4213, 11.7421, 16.869]`) and apply a damage-aware `WeightedRandomSampler` (`4.0×` damaged tiles, `1.5×` intact-building tiles, `0.25×` empty tiles) plus paired Albumentations geometric transforms (`HorizontalFlip`, `VerticalFlip`, `RandomRotate90`) applied identically to `(pre_image, post_image, mask)`.

---

## 4. AI/ML Models & Current Training Status

### Model 1: Baseline U-Net (`backend/ml/architectures/unet.py`)
* **Input:** Post-disaster image `(B, 3, H, W)`.
* **Architecture:** 5-scale contracting `UNetEncoder` (`64 -> 128 -> 256 -> 512 -> 1024` channels) + bilinear `UpBlock` decoder with symmetric skip-connection concatenation.
* **Loss:** Combined `0.5 × Weighted Cross-Entropy + 0.5 × Multi-class Soft Dice` (`ignore_index=255`).
* **Training Status:** **Trained 25/25 epochs** (`512×512`, `batch_size=8`, `base_channels=64`, Google Colab Tesla T4 GPU).
  * Best Validation Metrics (Epoch 25): `val_loss = 0.4793`, **`foreground_mean_iou = 0.3196`**, **`foreground_macro_f1 = 0.4723`** (`model_checkpoints/unet_baseline/best_unet.pth`).

### Model 2: Siamese U-Net (`backend/ml/architectures/siamese_unet.py`)
* **Input:** Paired pre-disaster and post-disaster images `(B, 3, H, W)` each.
* **Architecture:** Genuine **single shared-weight `UNetEncoder`** extracting aligned multi-scale features for both timestamps, fused at all 5 scales via `FeatureFusionBlock` (`diff_cat`: `[f_pre, f_post, |f_post - f_pre|]` projected via `1×1 Conv + BN + ReLU`), followed by the `UpBlock` decoder.
* **Training Status:** Pipeline and architecture are complete and verified (`colab_train_siamese_unet.ipynb`). Full 25-epoch GPU training runs on Colab (place finished `best_siamese_unet.pth` in `model_checkpoints/siamese_unet/` to activate trained Siamese inference and run the final Phase 6 benchmark). Until then, `ModelManager` honestly reports Siamese status as `smoke_test` (or `unavailable` if removed).

---

## 5. Project Directory Structure & Storage Map

```text
DisasterEye/                          # Project root (c:\Users\priya\Downloads\DisasterEye)
├── .env / .env.example               # Dataset paths, DATABASE_URL, storage & checkpoint config
├── .gitignore                        # Excludes .venv, node_modules, datasets, .pth weights, PDFs
├── README.md                         # Complete system documentation
│
├── backend/
│   ├── alembic.ini                   # Alembic database migration config
│   ├── requirements.txt              # Python 3.12 dependencies (PyTorch, FastAPI, Geospatial, DB, PDF)
│   ├── app/
│   │   ├── main.py                   # FastAPI app factory & CORS configuration
│   │   ├── api/
│   │   │   ├── dependencies.py       # DI providers (ModelManager, StorageService, DB/File repo)
│   │   │   └── routes.py             # All REST endpoints (/api/*)
│   │   ├── core/config.py            # Pydantic Settings loader (.env)
│   │   ├── database/
│   │   │   ├── session.py            # SQLAlchemy engine, session_scope, PostGIS health check
│   │   │   └── migrations/           # Alembic env.py + 0001_initial_schema.py
│   │   ├── models/db_models.py       # ORM models + OptionalPostGISPolygon(4326)
│   │   ├── schemas/analysis.py       # Pydantic v2 request/response contracts
│   │   └── services/
│   │       ├── storage_service.py    # Upload validation, dimension checks, path-safe serving
│   │       ├── model_manager.py      # Thread-safe checkpoint loader & inference orchestrator
│   │       ├── db_repository.py      # PostgreSQL + PostGIS repository
│   │       ├── analysis_repository.py# Local JSON fallback repository
│   │       └── report_service.py     # ReportLab PDF generator (compressed thumbnails + charts)
│   │
│   ├── ml/
│   │   ├── architectures/            # unet.py, siamese_unet.py
│   │   ├── datasets/                 # xbd_dataset.py (single/siamese modes, Albumentations, sampler)
│   │   ├── preprocessing/            # constants.py, prepare_dataset.py
│   │   ├── training/                 # losses.py, trainer.py, train_unet.py, train_siamese_unet.py
│   │   ├── evaluation/               # metrics.py, evaluate_checkpoint.py, compare_models.py
│   │   ├── inference/                # predict_unet.py, predict_siamese_unet.py, damage_assessor.py, geospatial.py
│   │   └── visualization/            # visualize_xbd_samples.py, visualize_preprocessed.py, explainability.py
│   │
│   ├── scripts/                      # extract_xbd.py, inspect_xbd.py, run_phase7_demo.py
│   ├── storage/analyses/<id>/        # Runtime uploaded images, masks, overlays, Grad-CAMs, GeoJSONs
│   └── tests/                        # Pytest suite (test_phase2 .. test_phase12)
│
├── frontend/
│   ├── package.json                  # React 18, Vite, Tailwind CSS, React Router, Axios, Recharts, Leaflet
│   ├── vite.config.js                # Dev server (:5173) with /api proxy -> FastAPI (:8000)
│   └── src/
│       ├── App.jsx & main.jsx        # Router wiring all 8 pages
│       ├── context/AnalysisContext.jsx
│       ├── layouts/DashboardLayout.jsx
│       ├── services/api.js
│       ├── components/               # DamageLegend, StatusBadges, EmptyState
│       ├── utils/damageColors.js
│       └── pages/                    # Landing, Dashboard, NewAnalysis, Comparison, Results, Analytics, Map, Reports
│
├── model_checkpoints/
│   ├── unet_baseline/                # 25-epoch trained U-Net weights + history + loss curves
│   ├── siamese_unet/                 # Target folder for 25-epoch trained Siamese U-Net weights
│   ├── unet_smoke_test/              # 2-epoch local CPU verification weights
│   └── siamese_smoke_test/           # 2-epoch local CPU verification weights
│
├── reports/                          # Generated downloadable PDF reports (DisasterEye_Report_<id>.pdf)
└── documentation/                    # Inspection stats, preprocessing report, Colab notebooks, charts

# External Large Data Storage (kept on D:\ to preserve C:\ drive space)
D:\DisasterEye_Data\
├── raw/                              # Downloaded xBD .tar / .tgz archives
├── extracted/                        # train/, test/, geotransforms/xview_geotransforms.json
└── processed/                        # 14,928 512x512 PNG tiles + manifests/{train,val,test}_manifest.csv
```

---

## 6. Database Schema (`PostgreSQL 16 + PostGIS`)

Managed via Alembic (`backend/app/database/migrations/versions/0001_initial_schema.py`):
1. `analyses`: Analysis ID, lifecycle status, model type/status, `is_smoke_test`, dimensions, `georeferenced`, `inference_time_ms`, timestamps.
2. `uploaded_images`: Pre/post original filenames and **disk file paths** (no raw image blobs in SQL).
3. `building_predictions`: Building ID, severity label/class, area, bounding box, centroid, uncalibrated confidence/entropy/margin, `needs_manual_review`, `review_reason`, and PostGIS `geom` (`POLYGON`, SRID `4326`, populated only when verified georeferencing exists).
4. `damage_statistics`: Aggregated counts per severity class, affected percentage, manual-review count, mean entropy.
5. `reports`: Generated PDF file paths and timestamps.

---

## 7. REST API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend health, device, PostgreSQL/PostGIS status, and U-Net / Siamese model readiness |
| `POST` | `/api/upload` | Validate & store paired pre/post images (`400`/`422` on invalid format, corrupt file, or size mismatch) |
| `POST` | `/api/analyze` | Run inference (`run_in_threadpool` or `async_mode=true` returning `202 Accepted`), post-processing & Grad-CAM |
| `GET` | `/api/results/{id}` | Retrieve full building predictions, GeoJSON (if georeferenced), and artifact URLs |
| `GET` | `/api/statistics/{id}` | Retrieve severity counts, percentages, and uncertainty statistics |
| `GET` | `/api/report/{id}` | Generate and stream downloadable ReportLab PDF (`application/pdf`) |
| `GET` | `/api/analyses` | List recent stored analyses for Dashboard and Analytics history |
| `GET` | `/api/files/{id}/{filename}` | Path-traversal-safe static serving of masks, overlays, and Grad-CAMs |
| `GET` | `/api/evaluation-summary` | Return Phase 6 held-out test comparison metrics if generated |

---

## 8. Frontend Dashboard Pages

1. **Overview (`/`)** — Project objective, capabilities, workflow, live engine readiness, and scope disclaimer.
2. **Dashboard (`/dashboard`)** — Real stored KPIs, severity breakdown, and clickable recent assessments table.
3. **New Analysis (`/analyze`)** — Pre/post image uploaders, client-side dimension verification, model selector, Grad-CAM toggle.
4. **Before & After (`/comparison`)** — Synchronized scroll-zoom & drag-pan viewer, interactive swipe slider, and opacity-adjustable overlay layers.
5. **Damage Results (`/results`)** — Segmentation mask, colored overlay, Grad-CAM & entropy panels, color legend, and filterable building table.
6. **Analytics (`/analytics`)** — Recharts Bar, Donut, History Line, and Model Comparison charts.
7. **Geospatial Map (`/map`)** — Leaflet Esri Satellite / OpenStreetMap map rendering verified `EPSG:4326` GeoJSON polygons (or `L.CRS.Simple` pixel-space viewer when no coordinates exist).
8. **PDF Reports (`/reports`)** — Summary preview and one-click PDF download.

---

## 9. How to Setup & Run Locally (Windows PowerShell)

### Prerequisites
* **Python 3.12** (64-bit)
* **Node.js 22+** & **npm**
* **PostgreSQL 16** with **PostGIS** spatial extension installed

### 1. Backend Python Environment
```powershell
cd c:\Users\priya\Downloads\DisasterEye
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r backend\requirements.txt
```

### 2. Configure `.env` & Initialize PostgreSQL + PostGIS
Create the database in PostgreSQL (`psql -U postgres`), enable PostGIS, and set `DATABASE_URL` in `.env`:
```text
DATABASE_URL=postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/disastereye
```
Run Alembic migrations:
```powershell
.\.venv\Scripts\alembic.exe -c backend\alembic.ini upgrade head
```

### 3. Frontend Dependencies
```powershell
cd c:\Users\priya\Downloads\DisasterEye\frontend
npm install
```

### 4. Start the Application (Two Terminals)
* **Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
  ```powershell
  cd c:\Users\priya\Downloads\DisasterEye
  .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
  ```
* **Terminal 2 — React Vite Frontend (`http://127.0.0.1:5173`):**
  ```powershell
  cd c:\Users\priya\Downloads\DisasterEye\frontend
  npm run dev -- --host 127.0.0.1 --port 5173
  ```
Open **[http://127.0.0.1:5173](http://127.0.0.1:5173)** in your browser.

### 5. Running Tests & ML Scripts
* **Run the complete backend test suite:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest backend\tests\ -v
  ```
* **Run Phase 6 held-out test comparison (all `3,732` test tiles) once both trained checkpoints are ready:**
  ```powershell
  .\.venv\Scripts\python.exe -m backend.ml.evaluation.compare_models --batch-size 8
  ```
* **GPU Training Notebooks (Google Colab):** See `documentation/colab_train_unet.ipynb` and `documentation/colab_train_siamese_unet.ipynb`.

---

## 10. Verification Status

* **Automated Test Suite (`pytest`):** `26/26` unit and integration tests passing across dataset parsing, preprocessing/tiling, U-Net & Siamese U-Net architectures, losses, metrics, evaluation pipeline, post-processing & Grad-CAM, FastAPI endpoints, ReportLab PDFs, and Alembic/SQLAlchemy persistence.
* **Frontend Production Build (`npm run build`):** Built cleanly (`523` modules).
* **Live Full-Stack E2E Check:** Verified real `1024×1024` Hurricane Harvey inference with the 25-epoch Baseline U-Net (`16` detected buildings, `4` affected / `25%`), real `EPSG:4326` Leaflet rendering, PostgreSQL + PostGIS polygon storage, and ReportLab PDF download.
