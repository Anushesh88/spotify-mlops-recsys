# Spotify MLOps Recommendation System

**An end-to-end Two-Stage Recommender System filtering 1.15 million tracks in <120ms using PyTorch, FAISS, and XGBoost.**

---

## 1. System Architecture

The recommendation pipeline implements a classic **Two-Stage Recommendation Architecture** used by large-scale platforms (e.g., YouTube, Pinterest) to reconcile accuracy and retrieval speed:

1. **Stage 1: Candidate Retrieval (Filtering)**
   - Translates high-cardinality track catalogs into a dense vector space using a **Two-Tower Neural Network** in PyTorch.
   - User playlists and tracks are mapped to co-embeddings, and track embeddings are indexed into a **FAISS Vector Index** (Inner Product).
   - Fast nearest-neighbor search reduces the candidate pool from **1.15 million tracks** down to **100 candidate tracks** in **<5ms**.

2. **Stage 2: Precision Ranking (Scoring)**
   - Feeds the 100 candidate tracks along with full user/playlist contextual features into a pre-trained **XGBoost Classifier (Ranker)**.
   - Evaluates complex interaction features (e.g., genre matching, average playlist danceability vs. track danceability, loudness, and popularity).
   - Predicts the exact click/interaction probability for each track, sorting the candidates to return the top $K$ recommendations.

### Data Flow & Serving Architecture

```mermaid
graph TD
    %% Data Pipelines
    subgraph "Data Pipeline (Offline)"
        csv[spotify_data.csv] -->|01_parse_data.py| interim_feat[data/interim/track_features.parquet]
        interim_feat -->|02_generate_interactions.py| sim_inter[data/interim/playlists.parquet & interactions.parquet]
        sim_inter -->|03_prepare_retrieval_data.py| norm_data[data/processed/retrieval_train.parquet & test.parquet]
    end

    %% Training Pipelines
    subgraph "Model Training"
        norm_data -->|04_train_two_tower.py| tt[Two-Tower PyTorch Model]
        tt -->|Export Embeddings| faiss_db[("FAISS Index")]
        tt -->|Save Weights| tt_weights[two_tower.pth]
        
        norm_data -->|06_train_ranker.py| xgb_model[XGBoost Ranker]
    end

    %% Online Serving API
    subgraph "Real-Time Serving API (FastAPI)"
        api[FastAPI: /recommend/playlist_idx] -->|Load User/Playlist Features| user_f[Playlist Features]
        user_f -->|Embed via User Tower| user_emb[User Vector]
        user_emb -->|Vector Search| faiss_db
        faiss_db -->|Top 100 Candidates| candidate_pool[100 Track IDs]
        candidate_pool -->|Merge Tabular Features| feature_store[Merged Feature Vector]
        feature_store -->|XGBoost Inference| xgb_model
        xgb_model -->|Precision Probability Scores| final_recs[Top K Sorted Recommendations]
    end

    classDef database fill:#1DB954,stroke:#191414,stroke-width:2px,color:#fff;
    classDef model fill:#2d3748,stroke:#4a5568,stroke-width:1px,color:#fff;
    class faiss_db database;
    class tt,xgb_model model;
```

---

## 2. Tech Stack

- **Deep Learning (Stage 1):** PyTorch (Embedding layers, Dot-product matching, BCE loss).
- **Vector Search (Stage 1):** FAISS (`IndexFlatIP` - Inner Product index for sub-millisecond retrieval).
- **Tabular Ranking (Stage 2):** XGBoost (`XGBClassifier` optimized with AUC metric and class balancing).
- **Data Validation & Quality Assurance:** **Pandera** — enforces strict runtime schema checks (data contracts) on simulated interactions and features to prevent silent failures and model degradation in production.
- **Data Processing:** Pandas, NumPy, Scikit-learn (StandardScaler, train_test_split).
- **High-Performance Parquet Storage:** PyArrow (compact, fast binary storage format).
- **API Serving:** FastAPI, Uvicorn (async server for low-latency endpoints).

---

## 3. Directory Structure

```
spotify-mlops-recsys/
├── data/                    # (Excluded from Git)
│   ├── raw/                 # Raw downloaded CSVs
│   ├── interim/             # Cleaned Parquet files
│   └── processed/           # Train/Test splits and Normalized Features
├── models/                  # (Excluded from Git - Saved weights & indices)
│   ├── track_faiss.index    # FAISS candidate retrieval index
│   ├── two_tower.pth        # PyTorch Two-Tower weights
│   └── xgboost_ranker.json  # XGBoost ranking model
├── pipelines/               # MLOps Pipelines (ETL, Validation & Training)
│   ├── 01_parse_data.py
│   ├── 02_generate_interactions.py
│   ├── 03_prepare_retrieval_data.py
│   ├── 04_train_two_tower.py
│   ├── 05_test_retrieval.py
│   └── 06_train_ranker.py
├── api/                     # High-Performance Serving
│   └── 07_serve_api.py
├── requirements.txt         # Package dependencies
├── .gitignore               # Excludes models, data, & environments
└── README.md                # System Design Document
```

---

## 4. How to Run

### Prerequisite: Setup Virtual Environment
Clone the repository and install the dependencies:
```bash
# Clone the repository
git clone https://github.com/yourusername/spotify-mlops-recsys.git
cd spotify-mlops-recsys

# Create and activate virtual environment
python -m venv venv
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 1: Place Raw Data
Ensure your raw data file is placed in `data/raw/spotify_data.csv`.

### Step 2: Run the Pipeline Scripts Sequentially

1. **Parse Raw Track Features:**
   Cleans and extracts core track attributes, saving them as lightweight Parquet files.
   ```bash
   python pipelines/01_parse_data.py
   ```

2. **Generate Interactions & Enforce Schemas:**
   Simulates realistic genre-themed user playlists and user-item interactions. Enforces schema constraints and data contracts using **Pandera**.
   ```bash
   python pipelines/02_generate_interactions.py
   ```

3. **Normalize and Prepare Datasets:**
   Applies feature scaling (`StandardScaler`) to numeric features and generates negative samples (ratio 4:1) for training the Two-Tower retrieval model.
   ```bash
   python pipelines/03_prepare_retrieval_data.py
   ```

4. **Train Two-Tower Model & Build FAISS Vector Index:**
   Trains the neural network to output user and track embeddings. Builds the FAISS index from track embeddings for $O(1)$ similarity search.
   ```bash
   python pipelines/04_train_two_tower.py
   ```

5. **Train XGBoost Ranker (Precision Model):**
   Merges tabular audio features with playlist interaction labels and trains the XGBoost binary classifier.
   ```bash
   python pipelines/06_train_ranker.py
   ```

### Step 3: Run the Serving API
Start the FastAPI server:
```bash
python api/07_serve_api.py
```
By default, the server runs on `http://127.0.0.1:8000`.

### Step 4: Request Recommendations
Query recommendations for a specific playlist ID (e.g., playlist index `42`) with standard HTTP GET requests:
```bash
curl http://127.0.0.1:8000/recommend/42?top_k=10
```

Example JSON response:
```json
{
  "status": "success",
  "playlist_idx": 42,
  "playlist_theme": "rock",
  "pipeline_latency_ms": 11.23,
  "results": [
    {
      "track_name": "Back In Black",
      "artist": "AC/DC",
      "genre": "rock",
      "confidence_score": "94.2%"
    },
    ...
  ]
}
```
