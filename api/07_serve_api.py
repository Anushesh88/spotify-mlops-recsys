from fastapi import FastAPI, HTTPException
import torch
import torch.nn as nn
import faiss
import pandas as pd
import xgboost as xgb
import time
import uvicorn
import os

# 1. Define the architecture so PyTorch can map the saved weights
class TwoTowerModel(nn.Module):
    def __init__(self, num_playlists, num_tracks, embed_dim=64):
        super().__init__()
        self.playlist_embedding = nn.Embedding(num_playlists, embed_dim)
        self.track_embedding = nn.Embedding(num_tracks, embed_dim)

app = FastAPI(title="Spotify Two-Stage Recommender API")

# Global dictionaries to hold our in-memory data and models
models = {}
data = {}

@app.on_event("startup")
def load_artifacts():
    print("Loading Feature Store data into memory...")
    # Load tabular features
    data['tracks'] = pd.read_parquet("data/processed/tracks_normalized.parquet")
    data['playlists'] = pd.read_parquet("data/interim/playlists.parquet")
    
    print("Loading Models (FAISS, PyTorch, XGBoost)...")
    # Load Stage 1: Retrieval
    models['faiss'] = faiss.read_index("models/track_faiss.index")
    
    num_tracks = len(data['tracks'])
    num_playlists = len(data['playlists'])
    t_model = TwoTowerModel(num_playlists, num_tracks)
    t_model.load_state_dict(torch.load("models/two_tower.pth", weights_only=True))
    t_model.eval()
    models['retriever'] = t_model
    
    # Load Stage 2: Ranker
    ranker = xgb.XGBClassifier()
    ranker.load_model("models/xgboost_ranker.json")
    models['ranker'] = ranker
    
    print("[INFO] API is live and ready to serve traffic!")

@app.get("/recommend/{playlist_idx}")
def get_recommendations(playlist_idx: int, top_k: int = 10):
    start_time = time.perf_counter()
    
    if playlist_idx < 0 or playlist_idx >= len(data['playlists']):
        raise HTTPException(status_code=404, detail="Playlist index out of bounds")

    # ==========================================
    # STAGE 1: Candidate Retrieval (Fast)
    # ==========================================
    with torch.no_grad():
        p_tensor = torch.tensor([playlist_idx], dtype=torch.long)
        user_vector = models['retriever'].playlist_embedding(p_tensor).numpy()
    
    # Ask FAISS for the top 100 broadest matches
    distances, indices = models['faiss'].search(user_vector, 100)
    candidate_indices = indices[0]
    
    # ==========================================
    # STAGE 2: Precision Ranking (Smart)
    # ==========================================
    # 1. Fetch exact item features for the 100 candidates
    candidates_df = data['tracks'].iloc[candidate_indices].copy()
    
    # 2. Fetch exact user features and append them to the matrix
    user_features = data['playlists'].iloc[playlist_idx]
    candidates_df['mean_danceability'] = user_features['mean_danceability']
    candidates_df['mean_energy'] = user_features['mean_energy']
    candidates_df['num_tracks'] = user_features['num_tracks']
    
    # 3. Predict the exact probability of a "click" using XGBoost
    feature_cols = ['danceability', 'energy', 'tempo', 'popularity', 'mean_danceability', 'mean_energy', 'num_tracks']
    X_candidates = candidates_df[feature_cols]
    
    click_probabilities = models['ranker'].predict_proba(X_candidates)[:, 1]
    candidates_df['match_probability'] = click_probabilities
    
    # 4. Sort by the XGBoost probability and take the Top K
    final_recs = candidates_df.sort_values(by='match_probability', ascending=False).head(top_k)
    
    end_time = time.perf_counter()
    
    # ==========================================
    # FORMAT JSON RESPONSE
    # ==========================================
    recommendations = []
    for _, row in final_recs.iterrows():
        recommendations.append({
            "track_name": row['track_name'],
            "artist": row['artist_name'],
            "genre": row['genre'],
            "confidence_score": f"{row['match_probability'] * 100:.1f}%"
        })
        
    return {
        "status": "success",
        "playlist_idx": playlist_idx,
        "playlist_theme": user_features['genre_theme'],
        "pipeline_latency_ms": round((end_time - start_time) * 1000, 2),
        "results": recommendations
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)