import torch
import torch.nn as nn
import faiss
import pandas as pd
import time

# Re-define the architecture so we can load the trained weights
class TwoTowerModel(nn.Module):
    def __init__(self, num_playlists, num_tracks, embed_dim=64):
        super().__init__()
        self.playlist_embedding = nn.Embedding(num_playlists, embed_dim)
        self.track_embedding = nn.Embedding(num_tracks, embed_dim)

def test_inference(test_playlist_idx=42, top_k=10):
    print("Loading track metadata...")
    df_tracks = pd.read_parquet("data/processed/tracks_normalized.parquet")
    num_tracks = len(df_tracks)
    num_playlists = 1000 
    
    print("Loading Model and FAISS Index...")
    model = TwoTowerModel(num_playlists, num_tracks, embed_dim=64)
    model.load_state_dict(torch.load("models/two_tower.pth", weights_only=True))
    model.eval()
    
    index = faiss.read_index("models/track_faiss.index")
    
    # --- The Real-Time Inference Simulation ---
    start_time = time.perf_counter()
    
    with torch.no_grad():
        # 1. Forward pass just the user through the User Tower
        playlist_tensor = torch.tensor([test_playlist_idx], dtype=torch.long)
        user_vector = model.playlist_embedding(playlist_tensor).numpy()
        
        # 2. Query the FAISS Vector Database for Nearest Neighbors
        distances, indices = index.search(user_vector, top_k)
        
    end_time = time.perf_counter()
    
    print(f"\n--- Top {top_k} Candidates for Playlist #{test_playlist_idx} ---")
    print(f"Retrieval Time: {(end_time - start_time) * 1000:.2f} ms\n")
    
    for i, idx in enumerate(indices[0]):
        track = df_tracks.iloc[idx]
        print(f"{i+1}. {track['track_name']} by {track['artist_name']} (Similarity: {distances[0][i]:.2f})")

if __name__ == "__main__":
    test_inference()