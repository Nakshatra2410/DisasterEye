# DisasterEye

**An Explainable AI-Powered Aerial Disaster Damage Assessment and Change Detection System**

DisasterEye compares pre-disaster and post-disaster satellite/aerial imagery to segment buildings, classify visible structural damage across four severity levels, quantify building-level damage statistics, visualize spatial impact, highlight uncertain predictions for manual review, and generate downloadable PDF assessment reports.

> **Important Scope Note:** DisasterEye assesses visible structural building damage from aerial/satellite imagery. It does **not** detect trapped people, survivors, casualties, or human life status.

---

## Architecture Overview

- **AI/ML Pipeline (`backend/ml/`)**: PyTorch-based **U-Net** (single-image post-disaster baseline) and **Siamese U-Net** (shared-weight pre/post feature comparison) trained on the **xBD (xView2)** dataset.
- **Backend API (`backend/app/`)**: FastAPI + Pydantic + SQLAlchemy/PostgreSQL + ReportLab for validation, async/non-blocking inference orchestration, persistence, and PDF report generation.
- **Frontend (`frontend/`)**: React + Vite + Tailwind CSS + Recharts + Leaflet dark-slate geospatial intelligence dashboard.
- **Data & Evaluation (`dataset/`, `model_checkpoints/`, `reports/`, `documentation/`)**: Strictly separated event-aware splits, reproducible preprocessing, quantitative evaluation, and academic documentation.

## Development Phases

1. Phase 1: Research, Environment Inspection & Project Setup *(Current)*
2. Phase 2: Dataset Collection & Inspection (xBD / xView2)
3. Phase 3: Data Preprocessing & Tiling
4. Phase 4: Baseline U-Net Model
5. Phase 5: Siamese U-Net Change-Detection Model
6. Phase 6: Model Evaluation & Quantitative Comparison
7. Phase 7: Post-Processing, Damage Assessment & Explainability
8. Phase 8: FastAPI Backend
9. Phase 9: PostgreSQL / PostGIS Integration
10. Phase 10: React Frontend Dashboard
11. Phase 11: End-to-End Integration
12. Phase 12: Testing & Debugging
13. Phase 13: Deployment Preparation
14. Phase 14: Final Academic Documentation & Viva Preparation
