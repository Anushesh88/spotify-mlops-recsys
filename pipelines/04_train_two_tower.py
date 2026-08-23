import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import faiss
import os

class RecSysDataset(Dataset):
    def __init__(self, df_path):
        self.df = pd.read_parquet(df_path)
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return torch.tensor(row['playlist_idx'], dtype=torch.long), \
               torch.tensor(row['track_idx'], dtype=torch.long), \
               torch.tensor(row['label'], dtype=torch.float32)

class TwoTowerModel(nn.Module):
    def __init__(self, num_playlists, num_tracks, embed_dim=64):
        super().__init__()
        self.playlist_embedding = nn.Embedding(num_playlists, embed_dim)
        self.track_embedding = nn.Embedding(num_tracks, embed_dim)
        
    def forward(self, playlist_idx, track_idx):
        p_emb = self.playlist_embedding(playlist_idx)
        t_emb = self.track_embedding(track_idx)
        # Dot product prediction
        return (p_emb * t_emb).sum(dim=1) 

def train_and_index():
    print("Loading datasets...")
    train_dataset = RecSysDataset("data/processed/retrieval_train.parquet")
    train_loader = DataLoader(train_dataset, batch_size=1024, shuffle=True)
    
    # Calculate vocabulary sizes dynamically 
    df_tracks = pd.read_parquet("data/processed/tracks_normalized.parquet")
    df_interactions = pd.read_parquet("data/interim/interactions.parquet")
    num_tracks = len(df_tracks)
    num_playlists = df_interactions['playlist_id'].nunique()
    
    model = TwoTowerModel(num_playlists, num_tracks, embed_dim=64)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    
    print("Training Stage 1 Model...")
    model.train()
    for epoch in range(3): # Prototyping loop
        total_loss = 0
        for p_idx, t_idx, labels in train_loader:
            optimizer.zero_grad()
            predictions = model(p_idx, t_idx)
            loss = criterion(predictions, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f}")
        
    # --- MLOps: Build FAISS Index ---
    print("\nExtracting track embeddings to FAISS Vector Index...")
    model.eval()
    with torch.no_grad():
        all_tracks = torch.arange(num_tracks)
        track_embeddings = model.track_embedding(all_tracks).numpy()
    
    index = faiss.IndexFlatIP(64) # Inner Product (Dot Product)
    index.add(track_embeddings)
    
    os.makedirs("models", exist_ok=True)
    faiss.write_index(index, "models/track_faiss.index")
    torch.save(model.state_dict(), "models/two_tower.pth")
    print("[SUCCESS] Model & FAISS Index saved to models/ directory.")

if __name__ == "__main__":
    train_and_index()