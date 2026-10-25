# CineMatch ML — Complete ML-Powered Movie Recommendation Engine

An end-to-end, production-grade Movie Recommendation Engine that learns from MovieLens metadata and user rating behavior using genuinely trained machine learning models:
- **PyTorch Explicit Matrix Factorization** (User & Item Latent Factor Embeddings with biases)
- **Content-Based TF-IDF Model** (Metadata soup over titles, genres, and community tags)
- **Calibrated Hybrid Recommender** (Normalized score blending with transparent decision explainability)
- **FastAPI Backend & SQLite Persistence** (Dynamic rating submission and onboarding)
- **React + TypeScript Modern Cinematic Frontend** (Responsive dark-mode UI with live model analytics)

> [!IMPORTANT]
> **Strict Machine Learning Mandate**:
> This engine does **not** use hardcoded recommendation lists, manual scores, genre-rule fallbacks, or fake ML. If model artifacts are missing or uninitialized, recommendation endpoints explicitly return an HTTP 503 error rather than silently returning static recommendations.

---

## Architecture Diagram

```mermaid
flowchart TD
    subgraph Data Pipeline
        RAW[GroupLens MovieLens Dataset\nml-latest-small: 100K ratings, 9.7K movies] --> PRE[Preprocessing & Feature Soup\nTitle, genres, user tags, year]
        PRE --> SPLIT[Stratified Per-User Temporal Split\n80% Train / 10% Val / 10% Test]
    end

    subgraph Model Training
        SPLIT -->|Metadata Soup| TFIDF[Model A: TF-IDF Vectorizer\n5000 n-gram features + Cosine Sim]
        SPLIT -->|Interactions| MF[Model B: PyTorch Latent Factor Net\n32-dim Embeddings + Biases + Adam]
        TFIDF --> ART_TFIDF[artifacts/content_model/]
        MF --> ART_MF[artifacts/collaborative_model/]
    end

    subgraph Inference & Hybrid Serving
        ART_TFIDF --> HYBRID[Hybrid Recommendation Engine\nCalibrated Min-Max Blending]
        ART_MF --> HYBRID
        USER_REQ[User / Taste Profile Request] --> HYBRID
        HYBRID --> EXCLUDE[Strict Exclusion of Rated Movies\nZero Leakage]
        EXCLUDE --> EXPLAIN[Top-N Ranking with Factor Breakdown\nPrediction, Weights, and Shared Themes]
    end

    subgraph Evaluation
        SPLIT -->|Test Split| EVAL[Empirical Evaluation Suite\nRMSE, MAE, HitRate@K, NDCG@K, Coverage]
        HYBRID --> EVAL
        EVAL --> METRICS[artifacts/evaluation/metrics.json]
    end
```

---

## Empirical Evaluation Results (Held-Out Test Split)

Metrics measured on the 10% temporal test split (10,093 ratings) of MovieLens `ml-latest-small`:

### Rating Prediction (Collaborative Filtering)
| Metric | Measured Value | Standard Benchmark |
|---|---|---|
| **RMSE (Root Mean Squared Error)** | **0.8803** | ~0.89 - 0.92 |
| **MAE (Mean Absolute Error)** | **0.6798** | ~0.69 - 0.72 |

### Top-N Ranking Benchmark (Hybrid vs. Popularity Baseline)
| Metric | Hybrid Recommender (Ours) | Popularity Baseline | Relative Uplift |
|---|---|---|---|
| **Hit Rate @ 10** | **14.67%** | 2.00% | **+633%** |
| **Hit Rate @ 20** | **25.33%** | 4.67% | **+442%** |
| **NDCG @ 10** | **0.0700** | 0.0062 | **+1,029%** |
| **NDCG @ 20** | **0.0964** | 0.0137 | **+603%** |
| **Catalog Coverage** | **7.94%** (774 unique titles) | 0.37% (36 titles) | **+2,045%** |

---

## Directory Structure

```
d:\movie_recomendation\
├── backend\
│   ├── app\
│   │   ├── api\               # FastAPI REST routers (movies, recommendations, users, models)
│   │   ├── models\            # SQLAlchemy models (User, Rating)
│   │   ├── schemas\           # Pydantic request/response schemas
│   │   ├── services\          # RecommenderService and CatalogService
│   │   ├── config.py          # Settings and environment variables
│   │   ├── database.py        # SQLite engine and session factory
│   │   └── main.py            # FastAPI application entrypoint
│   └── tests\                 # Comprehensive pytest suite (25 tests)
├── ml\
│   ├── ingestion.py           # MovieLens download, extraction, and schema validation
│   ├── preprocessing.py       # Metadata enrichment, tag soup, leak-free temporal splitting
│   ├── content_model.py       # TF-IDF feature extraction, cosine retrieval, centroid builder
│   ├── collaborative_model.py # PyTorch Matrix Factorization Net, Adam training, latent projection
│   ├── hybrid_model.py        # Calibrated score normalization, blending, explainability
│   ├── evaluation.py          # RMSE, MAE, Precision@K, Recall@K, NDCG@K, Coverage
│   └── train_pipeline.py      # Master end-to-end training orchestrator
├── frontend\
│   ├── src\
│   │   ├── api\client.ts      # Typed REST client
│   │   ├── components\        # Navbar, MovieCard, RecommendationCard, StarRating, Modal
│   │   ├── pages\             # Catalog, For You, Taste Mixer, Onboarding, History, Metrics
│   │   ├── types\             # TypeScript interfaces
│   │   ├── index.css          # Modern dark-mode cinematic design system
│   │   └── App.tsx            # Main application router and state
│   ├── index.html
│   └── package.json
├── artifacts\                 # Serialized model weights, ID maps, vocabulary, and metrics
│   ├── content_model\
│   ├── collaborative_model\
│   ├── hybrid_model\
│   ├── evaluation\
│   └── metadata\
├── data\                      # Raw MovieLens downloads and processed train/val/test splits
├── docs\                      # Architecture blueprint and quantitative evaluation report
├── scripts\                   # End-to-end smoke test script
└── requirements.txt
```

---

## Quickstart & Local Setup

### 1. Prerequisites
- Python 3.10+
- Node.js v18+ and npm

### 2. Python Environment Setup
```powershell
# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the ML Training Pipeline
Downloads MovieLens `ml-latest-small`, trains the models, and generates evaluation artifacts:
```bash
python ml/train_pipeline.py --epochs 20 --dim 32 --lr 0.005
```

### 4. Run the Automated Tests & Smoke Test
```bash
# Run complete test suite (25 tests)
python -m pytest backend/tests

# Run end-to-end smoke test
python scripts/e2e_smoke_test.py
```

### 5. Launch the Application

**Terminal 1 — Backend Server:**
```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8008 --reload
```

**Terminal 2 — Frontend Dev Server:**
```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5174
```

Open your browser at **`http://localhost:5174`**.

---

## Key Features

1. **Movie Discovery & Catalog**:
   - Search across 9,742 titles with instant debounce filtering.
   - Filter by genre and sort by popularity, rating, release year, or title.
   - Interactive movie details modal with community tags and TF-IDF similar movies.
2. **Personalized Recommendations**:
   - Switch between curated MovieLens users (User 1, 15, 414, 610) or custom onboarded profiles.
   - Configurable algorithm mode: **Hybrid**, **Collaborative Filtering**, or **Content-Based**.
   - Adjustable $\alpha$ blend slider (Collaborative vs. Content balance).
   - Strict exclusion of previously rated movies.
3. **Transparent Explainability**:
   - Each recommendation includes a **View Factors** breakdown detailing:
     - Predicted rating from PyTorch matrix factorization (e.g. 4.6 / 5.0).
     - Component weights (e.g. 65% Collaborative + 35% Content).
     - Specific highly rated movies from the user's history that share genres or tags.
4. **Interactive Taste Mixer**:
   - Pick and rate 3+ movies to instantly project a preference vector into the latent space without creating an account.
5. **New User Onboarding Wizard**:
   - 3-step onboarding flow collecting favorite genres and initial ratings.
   - Persists user ratings into SQLite and generates immediate personalized recommendations.
6. **Live Model Analytics Dashboard**:
   - Displays real RMSE, MAE, Hit Rate@K, NDCG@K, catalog coverage, and training loss curves over epochs.

---

## REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | System health check and model loading status |
| `GET` | `/api/v1/movies` | Paginated catalog search and genre filtering |
| `GET` | `/api/v1/movies/{id}` | Single movie metadata and rating metrics |
| `GET` | `/api/v1/movies/{id}/similar` | Content-based similar movies via TF-IDF cosine match |
| `GET` | `/api/v1/users` | List available demo users and custom profiles |
| `GET` | `/api/v1/recommendations/users/{id}` | Top-N personalized recommendations for user |
| `POST` | `/api/v1/recommendations/from-movies` | Hybrid recommendations from arbitrary movie ratings |
| `POST` | `/api/v1/users/onboarding` | Onboard new user with initial ratings |
| `POST` | `/api/v1/users/{id}/ratings` | Submit new movie rating (persisted in SQLite) |
| `GET` | `/api/v1/models/status` | Model readiness, version, and training history |
| `GET` | `/api/v1/models/evaluation` | Real measured test split metrics |
| `POST` | `/api/v1/admin/models/train` | Protected model retraining endpoint |

---

## Known Limitations & Cold-Start Considerations

- **Interaction Sparsity**: With a matrix density of 1.7%, long-tail movies with fewer than 5 ratings rely primarily on content-based signals.
- **Pure Cold-Start Users**: Users with zero ratings cannot be projected into collaborative latent factor space; the onboarding flow requires at least 3 ratings to solve the initial ridge projection.
- **Batch Retraining**: Dynamic ratings are collected into SQLite and integrated into the model during scheduled batch training runs.
