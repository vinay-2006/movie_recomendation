# Architecture Blueprint: ML-Powered Movie Recommendation Engine

## 1. System Overview & Core Tenets

CineMatch is an end-to-end Machine Learning Recommendation Engine built on the official MovieLens dataset (`ml-latest-small`). It adheres to strict production engineering guidelines:
- **No Mock or Static Fallbacks**: If model artifacts are unavailable, recommendations fail explicitly with an HTTP 503 error.
- **Genuine Mathematical Formulation**: Latent user and item embeddings are trained via PyTorch with backpropagation; content representations are extracted using TF-IDF over enriched metadata soups.
- **Leak-Free Temporal Evaluation**: Interactions are split per-user chronologically (80% train, 10% validation, 10% test), preventing future interaction leakage.

```mermaid
flowchart TD
    subgraph Data Pipeline
        ML_RAW[MovieLens Raw Ingestion\nmovies.csv, ratings.csv, tags.csv] --> PRE[Preprocessing & Enrichment\nClean title, year, tags soup]
        PRE --> SPLIT[Stratified Temporal Split\n80% Train / 10% Val / 10% Test]
    end

    subgraph Model Training
        SPLIT -->|Content Soups| TFIDF[Model A: TF-IDF Vectorizer\n5,000 features, unigrams+bigrams]
        SPLIT -->|Train Ratings| PYTORCH[Model B: PyTorch Latent Factor Net\n32-dim Embeddings + Biases + Adam]
        TFIDF --> ART_CONTENT[artifacts/content_model/]
        PYTORCH --> ART_COLLAB[artifacts/collaborative_model/]
    end

    subgraph Inference & Hybrid Engine
        ART_CONTENT --> HYBRID[Hybrid Engine\nScore Normalization & Blending]
        ART_COLLAB --> HYBRID
        USER_REQ[User Request / ID] --> HYBRID
        HYBRID --> FILTER[Filter Rated Items\nZero Exposure Leakage]
        FILTER --> RANK[Rank Top-N & Explainability\nRationale, Factors & Breakdown]
    end

    subgraph Evaluation
        SPLIT -->|Test Split| EVAL[Evaluation Suite\nRMSE, MAE, Precision@K, Recall@K, NDCG@K, Coverage]
        HYBRID --> EVAL
        EVAL --> METRICS[artifacts/evaluation/metrics.json]
    end
```

---

## 2. Machine Learning Architecture

### Model A: Content-Based Filtering
- **Feature Extraction**: Scikit-Learn `TfidfVectorizer` configured with `ngram_range=(1, 2)`, `min_df=2`, `sublinear_tf=True`, and `max_features=5000`.
- **Metadata Soup**: Constructed per movie by combining:
  $$\text{Soup}_i = \text{Title}_i \oplus (\text{Genres}_i \times 2) \oplus \text{Tags}_i \oplus \text{Year}_i$$
- **Similarity Retrieval**:
  $$\text{CosineSimilarity}(\mathbf{u}, \mathbf{v}_i) = \frac{\mathbf{u} \cdot \mathbf{v}_i}{\|\mathbf{u}\|_2 \|\mathbf{v}_i\|_2}$$
- **User Profile Centroid**: For a user with rated movies, the profile vector is built by weighting item vectors by centered ratings:
  $$\mathbf{p}_u = \sum_{i \in \mathcal{R}_u} (r_{u, i} - r_{\text{neutral}}) \mathbf{v}_i$$

### Model B: PyTorch Explicit Matrix Factorization
- **Network Architecture**:
  $$\hat{r}_{u, i} = \mu + b_u + b_i + \mathbf{p}_u^T \mathbf{q}_i$$
  - $\mu \in \mathbb{R}$: Dataset global rating mean.
  - $b_u \in \mathbb{R}$: User bias.
  - $b_i \in \mathbb{R}$: Movie bias.
  - $\mathbf{p}_u \in \mathbb{R}^d$: User latent factor embedding ($d=32$).
  - $\mathbf{q}_i \in \mathbb{R}^d$: Movie latent factor embedding ($d=32$).
- **Loss Function & Optimization**:
  $$\mathcal{L} = \frac{1}{|\mathcal{D}|} \sum_{(u, i) \in \mathcal{D}} (r_{u, i} - \hat{r}_{u, i})^2 + \lambda (\|\mathbf{p}_u\|_2^2 + \|\mathbf{q}_i\|_2^2 + b_u^2 + b_i^2)$$
  Trained with Adam optimizer ($\text{lr}=0.005$, $\lambda=10^{-4}$) with validation early stopping.

### New-User Latent Factor Projection
For a newly onboarded user with $k$ ratings, their latent vector is solved via Ridge Regression on known movie embeddings without needing full model retraining:
$$\mathbf{p}_{\text{new}} = (\mathbf{Q}_r^T \mathbf{Q}_r + \lambda \mathbf{I})^{-1} \mathbf{Q}_r^T (\mathbf{r} - \mu - \mathbf{b}_r)$$

### Model C: Calibrated Hybrid Blending
- **Score Normalization**:
  $$S_{\text{collab}} = \frac{\hat{r}_{u, i} - 0.5}{4.5} \in [0, 1]$$
  $$S_{\text{content}} = \max(0.0, \cos(\mathbf{p}_u, \mathbf{v}_i)) \in [0, 1]$$
- **Hybrid Score**:
  $$S_{\text{hybrid}} = \alpha \cdot S_{\text{collab}} + (1 - \alpha) \cdot S_{\text{content}} \quad (\alpha=0.65)$$

---

## 3. Database Schema

The SQLite database (`app.db`) stores user profiles and dynamic ratings separately from immutable MovieLens source data:
- **`users` table**: `id` (PK), `username`, `created_at`.
- **`ratings` table**: `id` (PK), `user_id` (FK), `movie_id`, `rating` (0.5 to 5.0), `timestamp`.
  - Unique constraint on `(user_id, movie_id)`.
